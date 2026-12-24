"""One-shot Turbo X2 file checks without a device, model download or video."""
import json
import threading

import pytest
from PIL import Image

from h3_apple import host, process, resolve, vsa_preparation, x2_assets
from h3_apple.io import digest


@pytest.fixture
def local(tmp_path, monkeypatch):
    paths = ["weights.safetensors", "NOTICE", "LICENSE"]
    items = []
    for name in paths:
        path = tmp_path / name
        path.write_bytes((name + " original").encode())
        items.append(dict(path=name, bytes=path.stat().st_size, sha256=digest(path)))
    data = dict(recipe="fixture", revision="a" * 40, files=items)
    monkeypatch.setattr(x2_assets, "manifest", lambda: data)
    monkeypatch.setattr(x2_assets, "download", lambda *a: pytest.fail("unexpected download"))
    monkeypatch.setenv("H3_DEVICE_LOCK", str(tmp_path / "device-lock"))
    return tmp_path, items


def configure_local(root, monkeypatch):
    monkeypatch.setattr(host, "snapshot", lambda: dict(memory_bytes=128 * 1024**3))
    monkeypatch.setattr(vsa_preparation, "plan", lambda *a, **kw: dict(status="ready", download_bytes=0))
    monkeypatch.setattr(process, "ensure_ready", lambda *a, **kw:
                        dict(identity="fixture", directory=str(root), files=[dict(path="model")]))
    (root / "bundle.json").write_text("{}")
    (root / "model").write_bytes(b"model")
    img = root / "ref.png"
    Image.new("RGB", (32, 32), "teal").save(img)
    return resolve("A clear day.", reference_images=[img])


def test_all_files_verified_in_worker_and_no_early_ready(local, monkeypatch):
    root, files = local
    request = configure_local(root, monkeypatch)
    seen = []
    main = threading.get_ident()

    def check(path):
        seen.append((path.name, threading.get_ident()))
        return digest(path)

    monkeypatch.setattr(x2_assets, "digest", check)
    assets = process._prepare_assets(request, None, root, None, False, turbo=True, single=True)
    pending = assets["x2"]
    assert not seen and pending["status"] == "pending"
    assert pending["download_bytes"] == 0
    with x2_assets.device_lock():
        with x2_assets.verification(pending, single=True) as future:
            ready = future.result()
    assert ready == x2_assets.ready_record(pending)
    assert "state" not in ready and ready["status"] == "ready"
    assert pending["status"] == "pending"
    assert [name for name, _ in seen] == [v["path"] for v in files]
    assert all(identity != main for _, identity in seen)
    assert ready == x2_assets.prepare(root)


@pytest.mark.parametrize("item", [None, {"status": "ready"}])
def test_prepared_or_non_x2_has_no_extra_digest(item, monkeypatch):
    monkeypatch.setattr(x2_assets, "digest", lambda *a: pytest.fail("extra digest"))
    with x2_assets.verification(item, single=True) as future:
        assert future is None


def test_no_pending_for_resident_session(local):
    root, _ = local
    pending = x2_assets.local_candidate(root)
    with pytest.raises(ValueError, match="fresh"):
        with x2_assets.verification(pending, single=False):
            pytest.fail("allowed deferred verification in a resident worker")


@pytest.mark.parametrize("name", ["weights.safetensors", "LICENSE", "NOTICE"])
@pytest.mark.parametrize("mode", ["short", "absent", "link"])
def test_only_complete_regular_files_can_overlap(local, name, mode):
    root, _ = local
    file = root / name
    if mode == "short":
        file.write_bytes(b"x")
    elif mode == "absent":
        file.unlink()
    else:
        other = file.rename(root / "other")
        file.symlink_to(other)
    assert x2_assets.local_candidate(root) is None


@pytest.mark.parametrize("name", ["weights.safetensors", "LICENSE", "NOTICE"])
def test_same_length_corruption_fails_full_checksum(local, name):
    root, _ = local
    file = root / name
    file.write_bytes(b"?" * file.stat().st_size)
    candidate = x2_assets.local_candidate(root)
    assert candidate is not None
    with pytest.raises(ValueError, match="checksum mismatch"):
        with x2_assets.verification(candidate, single=True):
            pass  # Even if the caller does no work, leaving must await the digest.


@pytest.mark.parametrize("when", ["before", "during", "after"])
def test_detect_replacement_even_when_contents_match(local, monkeypatch, when):
    root, _ = local
    pending = x2_assets.local_candidate(root)
    current = root / "weights.safetensors"

    def replace():
        alternate = root / "replacement"
        alternate.write_bytes(current.read_bytes())
        alternate.replace(current)

    def check(path):
        value = digest(path)
        if path == current:
            replace()
        return value

    if when == "before":
        replace()
    if when == "during":
        monkeypatch.setattr(x2_assets, "digest", check)
    with pytest.raises(ValueError, match="changed"):
        with x2_assets.verification(pending, single=True) as future:
            future.result()
        if when == "after":
            replace()
        x2_assets.confirm_snapshot(pending)


@pytest.mark.parametrize("reply", ["missing", "different", "correct"])
def test_confirmation_required_before_publishing_output(local, monkeypatch, reply):
    root, _ = local
    request = configure_local(root, monkeypatch)

    class FakeWorker:
        def __init__(self, request, log, *, persistent=False):
            from types import SimpleNamespace
            assert not persistent
            self.process = SimpleNamespace(returncode=0)

        def close(self, *, graceful=False):
            pass

        def exchange(self, spec, run, metadata, log, started, timeout, on_progress):
            from pathlib import Path

            item = spec["assets"]["x2"]
            assert spec["turbo"] == "single" and item["status"] == "pending"
            (Path(spec["workspace"]) / "output.mp4").write_bytes(b"mock")
            if reply == "missing":
                return {}
            with x2_assets.verification(item, single=True) as future:
                receipt = future.result()
            if reply == "different":
                receipt["sha256"] = "0" * 64
            return {"x2_model": receipt}

    monkeypatch.setattr(process, "_Worker", FakeWorker)
    output = root / "film.mp4"
    if reply == "correct":
        process.run_generation(request, output=output, x2_model_dir=root)
    else:
        with pytest.raises(RuntimeError, match="confirm X2"):
            process.run_generation(request, output=output, x2_model_dir=root)
    meta = json.loads(output.with_suffix(".run.json").read_text())
    assert output.exists() == (reply == "correct")
    assert meta["status"] == ("complete" if reply == "correct" else "failed")
    assert meta["x2_model"]["status"] == ("ready" if reply == "correct" else "pending")
    assert "state" not in meta["x2_model"]


def test_partial_package_uses_normal_preparation(local, monkeypatch):
    root, _ = local
    request = configure_local(root, monkeypatch)
    (root / "NOTICE").unlink()
    called = []

    def prepare(model_dir, *, on_progress):
        called.append(model_dir)
        return {"status": "ready"}

    monkeypatch.setattr(x2_assets, "prepare", prepare)
    data = process._prepare_assets(request, None, root, None, False, turbo=True, single=True)
    assert called == [root] and data["x2"] == {"status": "ready"}
