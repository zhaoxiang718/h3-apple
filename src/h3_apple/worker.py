"""Private process entry point. Each request has its own watchdog and validated output."""

import json
import logging
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import traceback

from .host import check_machine, device_lock, snapshot
from .io import digest, source_identity
from .media import validate


class ResourceStop(BaseException):
    pass


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def _generate(spec, resident):
    done = threading.Event()
    resource_error = []
    samples = []
    workspace = Path(spec["workspace"])
    monitor = None
    previous = signal.getsignal(signal.SIGUSR1)
    try:
        initial = snapshot()
        check_machine(initial, spec["request"])
        if resident is not None:
            from .turbo import _MIN_MEMORY, _validate
            _validate(spec["request"], single=resident["single"])
            if initial["memory_bytes"] < _MIN_MEMORY:
                raise RuntimeError("Turbo requires at least 128 GiB unified memory.")
            if initial["thermal"]["state"] in ("serious", "critical"):
                raise ResourceStop("macOS reports serious or critical thermal pressure.")
            if initial["swap_bytes"] - resident.setdefault("initial_swap", initial["swap_bytes"]) > 2 * 1024**3:
                raise ResourceStop("Session swap usage grew by more than 2 GiB.")
        if shutil.disk_usage(workspace).free < 20 * 1024**3:
            raise OSError("Generation requires at least 20 GiB free disk space.")

        def stop(_signum, _frame):
            raise ResourceStop(resource_error[-1] if resource_error else "Resource limit exceeded.")

        swap_at_start = initial["swap_bytes"] if resident is None else resident["initial_swap"]

        def watch():
            while not done.wait(5):
                try:
                    current = snapshot()
                    samples.append(current)
                    if current["swap_bytes"] - swap_at_start > 2 * 1024**3:
                        raise ResourceStop("Swap usage grew by more than 2 GiB.")
                    if current["thermal"]["state"] in ("serious", "critical"):
                        raise ResourceStop("macOS reports serious or critical thermal pressure.")
                    if shutil.disk_usage(workspace).free < 20 * 1024**3:
                        raise ResourceStop("Free disk space fell below 20 GiB.")
                except BaseException as error:
                    resource_error.append(str(error))
                    os.kill(os.getpid(), signal.SIGUSR1)
                    return

        signal.signal(signal.SIGUSR1, stop)
        monitor = threading.Thread(target=watch, daemon=True)
        monitor.start()
        emit({"phase": "loading", "message": "Checking the runtime and preparing generation"})
        if spec["request"].get("mode", "SOL") == "VSA":
            from .runtime.backend import backend_identity
            backend = backend_identity()
            import torch
            torch.set_num_threads(8)
            torch.set_grad_enabled(False)
            from .runtime.engine import run
            references = dict(spec["ref2va"], native_root=spec["assets"]["ref2va_native"],
                              attention=spec["request"].get("attention") or "vsa")
            result = run(spec["request"], spec["assets"], workspace / "output.mp4", emit,
                         diagnostics_dir=workspace / "diagnostics" if spec["diagnostics"] else None,
                         ref2va=references, resident=resident)
        else:
            from .engine import run
            result = run(spec["request"], spec["assets"], workspace, emit,
                         references=spec["ref2va"], diagnostics=spec["diagnostics"])
            backend = result.pop("backend")
        emit({"phase": "validating"})
        media = validate(workspace / "output.mp4", spec["request"])
        result.update(backend=backend, initial_host=initial, final_host=snapshot(),
                      resource_samples=samples, media=media,
                      video_sha256=digest(workspace / "output.mp4"),
                      package_source_sha256=source_identity())
        return result
    finally:
        done.set()
        if monitor is not None and monitor.ident is not None:
            monitor.join()
        signal.signal(signal.SIGUSR1, previous)


def main():
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        spec = json.loads(sys.stdin.readline())
        mode = spec.get("turbo")
        resident = {"single": mode == "single"} if mode in ("single", "session") else None
        with device_lock():
            identity = spec["assets"]
            while True:
                if resident is not None:
                    if spec.get("turbo") != mode or spec["assets"] != identity:
                        raise RuntimeError("Turbo models or worker mode changed during a session.")
                    if "completed" in resident:
                        # The previous workspace may have already been removed.
                        with (Path(spec["workspace"]) / "worker.log").open("a") as log:
                            os.dup2(log.fileno(), sys.stderr.fileno())
                result = _generate(spec, resident)
                if resident is not None:
                    result["turbo"] = {"warm": "completed" in resident, "single": resident["single"]}
                    resident["completed"] = True
                emit({"kind": "result", "result": result})
                if resident is None or resident["single"]:
                    break
                del spec, result
                line = sys.stdin.readline()
                if not line:
                    break
                spec = json.loads(line)
                del line
        return 0
    except BaseException as error:
        traceback.print_exc(file=sys.stderr)
        emit({"kind": "error", "error": str(error) or type(error).__name__})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
