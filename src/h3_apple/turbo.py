"""Automatic Fast acceleration and optional reuse of a serialized Metal worker."""

import os
from pathlib import Path
import threading

from .api import ULTRAFAST_RECIPE, resolve
from . import process


_MIN_MEMORY = 128 * 1024**3


def _supported(request):
    recipe = (ULTRAFAST_RECIPE if request.get("quality") == "ultrafast"
              else "ref2va-w8a8-vsa-int8qk-v1")
    return (request["mode"] == "VSA" and request["attention"] == "vsa"
            and request["resolution"] == "544p" and 5 <= request["duration"] <= 15
            and request["num_steps"] == 4 and request["x2"] and not request["upscale"]
            and request["recipe"] == recipe)


def _automatic(request):
    """Choose before model setup. Normal machine and asset checks still apply."""
    from .host import snapshot
    eligible = _supported(request.to_dict()) and snapshot().get("memory_bytes", 0) >= _MIN_MEMORY
    if request.quality == "ultrafast" and not eligible:
        raise RuntimeError("UltraFast requires 128 GiB of unified memory. Use Fast on smaller Macs.")
    return eligible


def _validate(request, *, single=False):
    if not _supported(request) or (not single and request.get("quality") == "ultrafast"):
        raise ValueError("TurboSession supports Fast VSA requests with X2 from 5 to 15 seconds.")


def _stamp(assets):
    """Detect replacement or mutation of an already verified local model."""
    from .x2_assets import manifest
    base = Path(assets["directory"])
    extra = Path(assets["x2"]["checkpoint"]).parent

    def identity(path):
        info = path.stat()
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    return (identity(base / "bundle.json"),
            tuple(identity(base / item["path"]) for item in assets["files"]),
            tuple(identity(extra / item["path"]) for item in manifest()["files"]))


class TurboSession:
    """Reuse model weights across consecutive 5–15 second Fast renders.

    Use as a context manager. The worker owns the device until close or 90
    seconds of inactivity. A failed request retires the worker. No prompt,
    reference features, latents or outputs are reused between requests.
    """

    _idle_seconds = 90

    def __init__(self, *, model_dir=None, x2_model_dir=None, allow_large_download=False):
        if type(allow_large_download) is not bool:
            raise ValueError("allow_large_download must be a boolean.")
        self._models = model_dir, x2_model_dir, allow_large_download
        self._lock = threading.Lock()
        self._worker = self._timer = self._assets = self._stamp = None
        self._closed = False
        self._owner = os.getpid()

    def _check_owner(self):
        if self._owner != os.getpid():
            raise RuntimeError("Create a new TurboSession in the child process.")

    def _prepare(self, request, on_progress):
        from .host import snapshot
        from .media import check_runtime
        if snapshot().get("memory_bytes", 0) < _MIN_MEMORY:
            raise RuntimeError("Turbo requires at least 128 GiB unified memory.")
        if self._worker is not None and self._worker.process.poll() is not None:
            self._retire()
        if self._assets is None:
            model, x2, allow = self._models
            self._assets = process._prepare_assets(request, model, x2, on_progress, allow,
                                                   turbo=True)
            self._stamp = _stamp(self._assets)
        else:
            check_runtime()
            if _stamp(self._assets) != self._stamp:
                raise RuntimeError("Turbo model files changed. Start a new session.")
        return self._assets

    def _acquire(self, request, log):
        if self._worker is None:
            self._worker = process._Worker(request, log, persistent=True)
        return self._worker

    def _retire(self, *, graceful=False):
        worker, self._worker = self._worker, None
        self._assets = self._stamp = None
        if worker is not None:
            worker.close(graceful=graceful)

    def _cancel_timer(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _expire(self):
        with self._lock:
            if self._timer is threading.current_thread():
                self._timer = None
                self._retire(graceful=True)

    def generate(self, prompt=None, *, prompt_file=None, reference_images=None,
                 quality="fast", mode="VSA", duration=5, seed=None, aspect_ratio="16:9",
                 output=None, on_progress=None, diagnostics=False, timeout=7200):
        """Render a fresh MP4 using the same inputs and validation as generate()."""
        request = resolve(prompt, prompt_file=prompt_file, reference_images=reference_images,
                          quality=quality, mode=mode, duration=duration, seed=seed,
                          aspect_ratio=aspect_ratio)
        self._check_owner()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("TurboSession is busy. Use it one request at a time.")
        try:
            if self._closed:
                raise RuntimeError("TurboSession is closed.")
            self._cancel_timer()
            _validate(request.to_dict())
            result = process.run_generation(
                request, output=output, on_progress=on_progress, diagnostics=diagnostics,
                timeout=timeout, _session=self)
            self._timer = threading.Timer(self._idle_seconds, self._expire)
            self._timer.daemon = True
            self._timer.start()
            return result
        except BaseException:
            self._retire()
            raise
        finally:
            self._lock.release()

    def close(self):
        """Release the worker and device lock. Safe to call more than once."""
        self._check_owner()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("TurboSession is busy.")
        try:
            self._cancel_timer()
            self._closed = True
            self._retire(graceful=True)
        finally:
            self._lock.release()

    def __enter__(self):
        self._check_owner()
        if self._closed:
            raise RuntimeError("TurboSession is closed.")
        return self

    def __exit__(self, *exc):
        self.close()
