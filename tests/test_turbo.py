"""Session boundaries exercised with isolated fixture workers and no model downloads."""
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

from h3_apple import TurboSession, generate, host, media, process, x2_assets


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    images = [tmp_path / "red.png", tmp_path / "blue.png"]
    for path, color in zip(images, ("red", "blue")):
        Image.new("RGB", (32, 32), color).save(path)
    model = tmp_path / "weights"
    model.write_bytes(b"v1")
    (tmp_path / "bundle.json").write_text("{}")
    (tmp_path / "decoder").write_bytes(b"x2")
    monkeypatch.setattr(host, "snapshot", lambda: dict(memory_bytes=128 * 1024**3))
    monkeypatch.setattr(media, "check_runtime", lambda: {})
    monkeypatch.setattr(x2_assets, "manifest", lambda: {"files": [{"path": "decoder"}]})
    plans, children = [], []

    def prepare(*args, **kwargs):
        plans.append(args)
        return dict(identity="fixture", directory=str(tmp_path),
                    files=[dict(path="weights")], x2=dict(checkpoint=str(tmp_path / "decoder")))

    monkeypatch.setattr(process, "_prepare_assets", prepare)
    child = tmp_path / "standin.py"
    child.write_text("""
import json, sys, pathlib, time
for index, line in enumerate(sys.stdin):
    spec = json.loads(line)
    path = pathlib.Path(spec['workspace'])
    prompt = spec['request']['prompt']
    print(json.dumps({'phase': 'starting'}), flush=True)
    if prompt == "fail":
        print(json.dumps({'kind': 'error', 'error': 'fixture failure'}), flush=True)
        sys.exit(1)
    if prompt == "timeout":
        time.sleep(60)
    image = pathlib.Path(spec['ref2va']['image_paths'][0])
    assert image.parent == path
    (path / 'output.mp4').write_bytes(image.read_bytes() + prompt.encode())
    result = {}
    if 'turbo' in spec:
        result['turbo'] = {'warm': index > 0, 'single': spec['turbo'] == 'single'}
    print(json.dumps({'kind': 'result', 'result': result}), flush=True)
    if prompt == 'late exit':
        sys.exit(7)
""")
    original = subprocess.Popen

    def launch(args, **kwargs):
        if args == [sys.executable, "-m", "h3_apple.worker"]:
            proc = original([sys.executable, str(child)], **kwargs)
            children.append(proc)
            return proc
        return original(args, **kwargs)

    monkeypatch.setattr(process.subprocess, "Popen", launch)
    return images, plans, children


def test_fresh_inputs_with_one_worker(tmp_path, fixture):
    images, plans, children = fixture
    with TurboSession() as session:
        for i, image in enumerate(images):
            output = tmp_path / f"{i}.mp4"
            result = session.generate(str(i), reference_images=[image], output=output, seed=i)
            data = json.loads(result.metadata_path.read_text())
            assert data["worker_pid"] == children[0].pid
            assert data["turbo"]["warm"] is bool(i)
            assert not data["turbo"]["single"]
            assert result.video_path.read_bytes() == image.read_bytes() + str(i).encode()
            assert data["request"]["seed"] == i
        assert len(plans) == len(children) == 1
    assert children[0].poll() == 0
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.generate("closed", reference_images=images, output=tmp_path / "closed.mp4")


@pytest.mark.parametrize("filename", ["weights", "decoder", "bundle.json"])
def test_reject_changed_models(tmp_path, fixture, filename):
    images, _, children = fixture
    with TurboSession() as session:
        session.generate("one", reference_images=images, output=tmp_path / "1.mp4")
        (tmp_path / filename).write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="files changed"):
            session.generate("two", reference_images=images, output=tmp_path / "2.mp4")
        assert children[0].poll() is not None
        assert not (tmp_path / "2.mp4").exists()


@pytest.mark.parametrize("prompt,exception", [("fail", RuntimeError), ("timeout", TimeoutError),
                                                ("callback", KeyboardInterrupt)])
def test_error_retires_worker_and_allows_fresh_start(tmp_path, fixture, prompt, exception):
    images, plans, children = fixture

    def progress(_):
        if prompt == "callback":
            raise KeyboardInterrupt

    with TurboSession() as session:
        session.generate("first", reference_images=images, output=tmp_path / "first.mp4")
        with pytest.raises(exception):
            session.generate(prompt, reference_images=images, output=tmp_path / "fail.mp4",
                             timeout=0.5, on_progress=progress)
        assert children[0].poll() is not None
        assert not (tmp_path / "fail.mp4").exists()
        record = json.loads((tmp_path / "fail.run.json").read_text())
        assert record["status"] == ("cancelled" if prompt == "callback" else "failed")
        assert (Path(record["workspace"]) / "worker.log").exists()
        session.generate("again", reference_images=images, output=tmp_path / "again.mp4")
        assert len(plans) == len(children) == 2


def test_idle_expiry_and_reentrant_protection(tmp_path, fixture):
    images, plans, children = fixture
    with TurboSession() as session:
        session._idle_seconds = 0.1

        def while_busy(_):
            with pytest.raises(RuntimeError, match="busy"):
                session.generate("nested", reference_images=images, output=tmp_path / "nested.mp4")
            with pytest.raises(RuntimeError, match="busy"):
                session.close()

        session.generate("one", reference_images=images, output=tmp_path / "1.mp4", on_progress=while_busy)
        children[0].wait(timeout=5)
        with session._lock:
            assert session._worker is None
        session.generate("two", reference_images=images, output=tmp_path / "2.mp4")
        assert len(plans) == len(children) == 2


def test_reject_invalid_and_existing_paths_before_preparation(tmp_path, fixture, monkeypatch):
    images, plans, children = fixture
    with TurboSession() as session:
        for invalid in (dict(mode="SOL"), dict(quality="medium"), dict(quality="ultrafast")):
            with pytest.raises(ValueError, match="Turbo"):
                session.generate("invalid", reference_images=images, output=tmp_path / "x.mp4", **invalid)
        target = tmp_path / "exists.mp4"
        target.write_bytes(b"mine")
        with pytest.raises(FileExistsError):
            session.generate("valid", reference_images=images, output=target)
        assert target.read_bytes() == b"mine"
        monkeypatch.setattr(host, "snapshot", lambda: dict(memory_bytes=64 * 1024**3))
        with pytest.raises(RuntimeError, match="128 GiB"):
            session.generate("valid", reference_images=images, output=tmp_path / "x.mp4")
    assert not plans and not children


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "fast"])
def test_auto_fast_api_and_cli(tmp_path, fixture, explicit):
    from h3_apple.cli import main
    images, plans, children = fixture
    api_options = {"quality": "fast"} if explicit else {}
    cli_options = ["--quality", "fast"] if explicit else []
    api = generate("one", reference_images=images, output=tmp_path / "one.mp4", **api_options)
    output = tmp_path / "two.mp4"
    assert main(["generate", *cli_options, "--image", str(images[1]), "--prompt", "two",
                 "--no-progress", "--output", str(output)]) == 0
    assert len(plans) == len(children) == 2
    assert all(child.poll() == 0 for child in children)
    for path in (api.metadata_path, output.with_suffix(".run.json")):
        record = json.loads(path.read_text())
        assert record["turbo"] == {"warm": False, "single": True}
        assert record["request"]["quality"] == ("fast" if explicit else None)
        assert record["request"]["num_steps"] == 4


@pytest.mark.parametrize("gib", [0, 64, 96])
def test_auto_fast_keeps_standard_worker_on_smaller_macs(tmp_path, fixture, monkeypatch, gib):
    images, plans, children = fixture
    monkeypatch.setattr(host, "snapshot", lambda: {"memory_bytes": gib * 1024**3})
    result = generate("one", reference_images=images, output=tmp_path / "standard.mp4")
    assert "turbo" not in json.loads(result.metadata_path.read_text())
    assert len(plans) == len(children) == 1 and children[0].poll() == 0


@pytest.mark.parametrize("options", [
    {"quality": "medium"}, {"quality": "high"},
    {"resolution": "576p", "x2": True},
    {"attention": "dense", "resolution": "768p", "x2": False},
    {"mode": "SOL"}, {"quality": "fast", "mode": "SOL"},
])
def test_other_settings_skip_turbo_probe(tmp_path, fixture, monkeypatch, options):
    images, plans, children = fixture
    monkeypatch.setattr(host, "snapshot", lambda: pytest.fail("unexpected Turbo probe"))
    result = generate("test", reference_images=images, output=tmp_path / "ordinary.mp4", **options)
    assert "turbo" not in json.loads(result.metadata_path.read_text())
    assert len(plans) == len(children) == 1 and children[0].poll() == 0


def test_every_fast_frame_count_and_orientation_is_eligible(fixture, monkeypatch):
    from h3_apple import resolve, turbo
    images, _, _ = fixture
    for ratio in ("16:9", "9:16"):
        for frames in range(120, 361):
            request = resolve("test", reference_images=images, duration=frames/24, aspect_ratio=ratio)
            assert request.num_frames == frames
            assert request.model_num_frames >= frames
            assert turbo._automatic(request)


@pytest.mark.parametrize("duration", [5 + 1/24, 6, 7, 8.5, 10, 14.5, 15])
def test_fast_duration_reaches_worker_unchanged(tmp_path, fixture, duration):
    from h3_apple.cli import main
    images, _, _ = fixture
    out = tmp_path / "long.mp4"
    assert main(["generate", "--image", str(images[0]), "--prompt", "test",
                 "--duration", str(duration), "--no-progress", "--output", str(out)]) == 0
    data = json.loads(out.with_suffix(".run.json").read_text())
    assert data["turbo"] == {"warm": False, "single": True}
    assert data["request"]["num_frames"] == round(duration * 24)
    assert data["request"]["duration"] == duration


def test_session_mixes_lengths_and_orientations(tmp_path, fixture):
    images, plans, children = fixture
    with TurboSession() as session:
        for i, (duration, ratio) in enumerate([(15, "9:16"), (8.5, "16:9"), (5, "9:16")]):
            result = session.generate("test", reference_images=images, duration=duration,
                                      aspect_ratio=ratio, output=tmp_path / f"{i}.mp4")
            record = json.loads(result.metadata_path.read_text())
            assert record["turbo"] == {"warm": bool(i), "single": False}
            assert record["request"]["duration"] == duration
            assert (record["request"]["width"] == 1088) == (ratio == "9:16")
    assert len(plans) == len(children) == 1


def test_one_shot_checks_worker_exit_before_publication(tmp_path, fixture):
    images, _, _ = fixture
    output = tmp_path / "bad.mp4"
    with pytest.raises(RuntimeError, match="worker exited 7"):
        generate("late exit", reference_images=images, output=output)
    assert not output.exists()


def test_ultrafast_never_silently_falls_back(tmp_path, fixture, monkeypatch):
    images, plans, children = fixture
    monkeypatch.setattr(host, "snapshot", lambda: {"memory_bytes": 96 * 1024**3})
    path = tmp_path / "draft.mp4"
    with pytest.raises(RuntimeError, match="128 GiB"):
        generate("Scene", reference_images=images, quality="ultrafast", output=path)
    assert not plans and not children and not path.with_suffix(".run.json").exists()


def test_prepare_ultrafast_reuses_fast_bundle_and_rejects_sol(monkeypatch, capsys):
    from h3_apple import cli, vsa_preparation
    calls = []
    monkeypatch.setattr(vsa_preparation, "plan",
                        lambda **kwargs: calls.append(kwargs) or dict(status="ready", download_bytes=0,
                                                                    additional_disk_bytes=0))
    assert cli.main(["prepare", "--quality", "ultrafast", "--plan"]) == 0
    assert len(calls) == 1 and not calls[0].get("pika")
    assert cli.main(["prepare", "--quality", "ultrafast", "--mode", "SOL", "--plan"]) == 1
    assert len(calls) == 1
    assert "requires the VSA runtime" in capsys.readouterr().err


def test_turbo_failures_do_not_retry_or_publish(tmp_path, fixture):
    images, plans, children = fixture
    path = tmp_path / "failed.mp4"
    with pytest.raises(RuntimeError, match="fixture failure"):
        generate("fail", reference_images=images, output=path)
    assert len(plans) == len(children) == 1 and children[0].poll() is not None
    assert not path.exists()
    assert json.loads(path.with_suffix(".run.json").read_text())["status"] == "failed"


def test_ready_generator_still_verifies_decoder_once_under_lock(tmp_path, monkeypatch):
    from h3_apple import resolve, vsa_preparation
    from h3_apple.io import digest
    image = tmp_path / "image.png"
    Image.new("RGB", (32, 32), "red").save(image)
    request = resolve("Scene", reference_images=[image])
    model = tmp_path / "decoder.safetensors"
    model.write_bytes(b"original")
    item = dict(path=model.name, bytes=model.stat().st_size, sha256=digest(model))
    monkeypatch.setattr(x2_assets, "manifest", lambda: dict(files=[item], recipe="test", revision="a" * 40))
    monkeypatch.setenv("H3_DEVICE_LOCK", str(tmp_path / "lock"))
    monkeypatch.setattr(vsa_preparation, "plan", lambda *a, **kw: dict(status="ready", download_bytes=0))
    monkeypatch.setattr(process, "ensure_ready", lambda *a, **kw: {"identity": "fixture"})
    checks = []
    def check(path):
        checks.append(path)
        return digest(path)
    monkeypatch.setattr(x2_assets, "digest", check)
    assets = process._prepare_assets(request, None, tmp_path, None, False, turbo=True)
    assert assets["x2"]["checkpoint"] == str(model.resolve())
    assert checks == [model.resolve()]
    model.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum mismatch"):
        process._prepare_assets(request, None, tmp_path, None, False, turbo=True)


def test_turbo_checks_combined_download_before_setup(tmp_path, monkeypatch):
    from h3_apple import DownloadApprovalRequired, vsa_preparation
    image = tmp_path / "image.png"
    Image.new("RGB", (32, 32), "red").save(image)
    monkeypatch.setattr(host, "snapshot", lambda: {"memory_bytes": 128 * 1024**3})
    monkeypatch.setattr(vsa_preparation, "plan", lambda *a, **kw:
                        dict(status="missing", download_bytes=19_000_000_000, additional_disk_bytes=30_000_000_000))
    monkeypatch.setattr(x2_assets, "plan", lambda *a, **kw:
                        dict(download_bytes=5_250_000_000, additional_disk_bytes=5_250_000_000))
    monkeypatch.setattr(process, "ensure_ready", lambda *a, **kw: pytest.fail("started setup"))
    with pytest.raises(DownloadApprovalRequired) as exc:
        generate("Scene", reference_images=[image], output=tmp_path / "x.mp4")
    assert exc.value.download_bytes == 24_250_000_000
    assert not (tmp_path / "x.run.json").exists()
