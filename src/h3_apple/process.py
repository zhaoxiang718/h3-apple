"""Own output reservations and the complete lifetime of an isolated worker."""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from .api import GenerationResult
from .preparation import ensure_ready
from .io import automatic_output, digest, write_json


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        if sys.platform != "darwin":
            raise
        # XNU killpg1 can return EPERM for a group containing only zombies.
        # Confirm that no live member remains; never ignore a real denial.
        state = subprocess.run(["/bin/ps", "-g", str(pid), "-o", "stat="],
                               capture_output=True, text=True, timeout=2)
        if (state.returncode not in (0, 1) or state.stderr.strip()
                or any(not item.startswith("Z") for item in state.stdout.split())):
            raise


def _stop(process):
    if process.poll() is None:
        _signal_group(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    # A worker can exit before a native child that handles or ignores SIGTERM.
    # Reap the whole group even after the group leader has already exited.
    _signal_group(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def _prepare_assets(request, model_dir, x2_model_dir, on_progress, allow_large_download, *,
                    turbo=False, single=False):
    if request.x2:
        # Check the combined first-run download before either package downloads.
        from .api import DownloadApprovalRequired
        if request.mode == "VSA":
            from .vsa_preparation import plan as generation_plan
        else:
            from .preparation import plan as generation_plan
            from .runtime.backend import check_dependencies
            check_dependencies()
        from .x2_assets import plan as x2_plan, prepare as prepare_x2
        from .preparation import LIMIT
        base_plan = generation_plan(model_dir, progress=on_progress)
        # Only a ready generator can skip the combined download plan.
        # The worker verifies a complete local X2 set under its device lock.
        local = turbo and base_plan.get("status") == "ready" and base_plan["download_bytes"] == 0
        if not local:
            extra_plan = x2_plan(x2_model_dir)
            combined = {key: base_plan[key] + extra_plan[key]
                        for key in ("download_bytes", "additional_disk_bytes")}
            if combined["download_bytes"] > LIMIT and not allow_large_download:
                raise DownloadApprovalRequired(combined)
    assets = ensure_ready(model_dir, allow_large_download=allow_large_download,
                          progress=on_progress, request=request.to_dict())
    if request.x2:
        from .x2_assets import local_candidate
        decoder = local_candidate(x2_model_dir) if local and single else None
        if decoder is None:
            decoder = prepare_x2(x2_model_dir, on_progress=on_progress)
        assets = dict(assets, x2=decoder)
    return assets


class _Worker:
    """One isolated process with a single reader and at most one request in flight."""

    def __init__(self, request, log, *, persistent=False):
        environment = dict(os.environ, HF_HUB_OFFLINE="1")
        if request.mode == "VSA" or request.x2:
            environment.update(MLX_ENABLE_TF32="0", FASTVIDEO_MLX_DQ_GEMM="1",
                               MLX_METAL_GPU_ARCH="", TRANSFORMERS_OFFLINE="1",
                               TOKENIZERS_PARALLELISM="false")
        environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
        command = [sys.executable, "-m", "h3_apple.worker"]
        self.persistent = persistent
        self.events = queue.Queue()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=log, text=True, env=environment,
                                        start_new_session=True)
        self.reader = threading.Thread(target=self._read_stdout, daemon=True)
        try:
            self.reader.start()
        except BaseException:
            _stop(self.process)
            raise

    def _read_stdout(self):
        try:
            for line in self.process.stdout:
                self.events.put(line)
        finally:
            self.events.put(None)

    def exchange(self, spec, run, metadata, log, started, timeout, on_progress):
        process = self.process
        process.stdin.write(json.dumps(spec) + "\n")
        if self.persistent:
            process.stdin.flush()
        else:
            process.stdin.close()
        run.update(status="running", worker_pid=process.pid)
        write_json(metadata, run)
        result = None
        while True:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError(f"Generation exceeded {timeout} seconds.")
            try:
                line = self.events.get(timeout=min(0.2, remaining))
            except queue.Empty:
                continue
            if line is None:
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                log.write(line)
                log.flush()
                continue
            if isinstance(event, dict) and event.get("kind") == "result":
                result = event["result"]
                if self.persistent:
                    return result
            elif isinstance(event, dict) and event.get("kind") == "error":
                run["worker_error"] = event["error"]
            elif isinstance(event, dict) and on_progress is not None:
                on_progress(event)
        process.wait(timeout=max(0.1, timeout - (time.monotonic() - started)))
        return result

    def close(self, *, graceful=False):
        if graceful and self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                pass
        _stop(self.process)
        self.reader.join(timeout=1)
        self.process.stdout.close()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass


def run_generation(request, *, output=None, model_dir=None, on_progress=None,
                   diagnostics=False, timeout=7200, allow_large_download=False, x2_model_dir=None,
                   _session=None):
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number of seconds.")
    if type(diagnostics) is not bool:
        raise ValueError("diagnostics must be a boolean.")
    if x2_model_dir is not None and not request.x2:
        raise ValueError("x2_model_dir requires x2=True.")
    if output is None:
        video = automatic_output()
        metadata = video.parent / "run.json"
    else:
        video = Path(output).expanduser().absolute()
        if video.suffix.lower() != ".mp4":
            raise ValueError("output must be an .mp4 path.")
        metadata = video.with_suffix(".run.json")
    if os.path.lexists(video):
        raise FileExistsError(f"Output already exists: {video}")
    if os.path.lexists(metadata):
        raise FileExistsError(f"Run record already exists: {metadata}")
    if _session is None:
        from .turbo import _automatic
        accelerated = _automatic(request)
        assets = _prepare_assets(request, model_dir, x2_model_dir, on_progress, allow_large_download,
                                 turbo=accelerated, single=accelerated)
    else:
        accelerated = True
        assets = _session._prepare(request, on_progress)
    video.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    run = dict(status="starting", request=request.to_dict(), seed=request.seed,
               started_utc=datetime.now(timezone.utc).isoformat(),
               model_identity=assets["identity"], video_path=str(video),
               diagnostics_enabled=diagnostics)
    if request.x2:
        run["x2_model"] = {k: v for k, v in assets["x2"].items() if k != "state"}
    with metadata.open("x") as stream:
        json.dump(run, stream, ensure_ascii=False)
        stream.write("\n")
    workspace = Path(tempfile.mkdtemp(prefix=".h3-", dir=video.parent))
    run["workspace"] = str(workspace)
    worker = None
    worker_result = None
    try:
        with (workspace / "worker.log").open("a") as log:
            spec = dict(request=request.to_dict(), assets=assets, workspace=str(workspace),
                        diagnostics=diagnostics)
            if request.reference_images:
                # Snapshot the small user inputs so one run has immutable references.
                references = []
                run["reference_inputs"] = []
                for index, source in enumerate(request.reference_images):
                    target = workspace / f"reference-{index + 1}{Path(source).suffix}"
                    shutil.copyfile(source, target)
                    references.append(str(target))
                    run["reference_inputs"].append(dict(index=index + 1, source=source,
                                                        sha256=digest(target), size=target.stat().st_size))
                spec["ref2va"] = dict(image_paths=references,
                                      pixel_budget=request.model_width * request.model_height)
            if accelerated:
                spec["turbo"] = "single" if _session is None else "session"
            if _session is None:
                worker = _Worker(request, log)
            else:
                worker = _session._acquire(request, log)
            process = worker.process
            worker_result = worker.exchange(spec, run, metadata, log, started, timeout, on_progress)
        if worker_result is None or (_session is None and process.returncode != 0):
            reason = run.get("worker_error", f"worker exited {process.returncode}")
            raise RuntimeError(f"{reason}. Log: {workspace / 'worker.log'}")
        if request.x2 and assets["x2"].get("status") == "pending":
            from .x2_assets import confirm_snapshot, ready_record
            if worker_result.get("x2_model") != ready_record(assets["x2"]):
                raise RuntimeError("Worker did not confirm X2 verification.")
            confirm_snapshot(assets["x2"])
        # Atomic, no-clobber publication of this worker's validated output.
        os.link(workspace / "output.mp4", video)
        elapsed = time.monotonic() - started
        run.update(worker_result, status="complete", elapsed_seconds=elapsed)
        if diagnostics:
            run["diagnostics_path"] = str(workspace / "diagnostics")
        else:
            run.pop("workspace", None)
        write_json(metadata, run)
        if not diagnostics:
            shutil.rmtree(workspace)
        return GenerationResult(video.resolve(), metadata.resolve(), elapsed, request.seed)
    except BaseException as error:
        run.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                   error=str(error) or type(error).__name__, elapsed_seconds=time.monotonic() - started)
        write_json(metadata, run)
        raise
    finally:
        if worker is not None and _session is None:
            worker.close()
