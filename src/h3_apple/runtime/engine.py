"""VSA generation: original LightX2V, W8A8 projections and INT8 QK."""

from importlib.resources import files
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from h3_apple._vendor.fastvideo_mlx import minimax_h3_pipeline as upstream
from h3_apple._vendor.fastvideo_mlx.minimax_h3_video_vae import mlx_h3_video_vae_from_dir
from .observer import Observer
from .vae import OptimizedVideoVAE


class Pipeline(upstream.MiniMaxH3MLXPipeline):
    def decode_video(self, video_rows, *, height, width, num_frames, tiled=True):
        if getattr(self, "x2_checkpoint", None) is None:
            return super().decode_video(video_rows, height=height, width=width,
                                        num_frames=num_frames, tiled=tiled)
        from .x2_vae import decode_latents
        geometry = self.resolve_geometry(height, width, num_frames, enforce_duration=False)
        latents = upstream.unpatchify_video_tokens(video_rows, geometry["latent_frame_count"],
            geometry["latent_height"], geometry["latent_width"], self._dit_in_channels, self._dit_patch_size)
        return decode_latents(latents, self.x2_checkpoint, height=height, width=width,
                              num_frames=num_frames, observer=self.observer, tiled=tiled,
                              resident=getattr(self, "resident", None))

    def _load_video_vae(self):
        base = mlx_h3_video_vae_from_dir(self.model_root / "vae", include_encoder=False,
                                        storage_dtype="fp32")
        asset = files("h3_apple").joinpath("data/vae-calibration.npz")
        with asset.open("rb") as stream, np.load(stream) as data:
            calibration = {key: data[key].copy() for key in data.files}
        return OptimizedVideoVAE(base, calibration, self.observer)


def delivery_frames(frames, request):
    """Trim time and alignment padding; X2 pixels are never resized."""
    scale = 2 if request.get("x2", False) else 1
    height, width = request["model_height"] * scale, request["model_width"] * scale
    if frames.shape != (request["model_num_frames"], height, width, 3):
        raise ValueError("Unexpected decoded video geometry.")
    left = (width - request["width"]) // 2
    top = (height - request["height"]) // 2
    if min(left, top) < 0:
        raise ValueError("Delivery cannot exceed the decoded canvas.")
    return frames[:request["num_frames"], top:top + request["height"], left:left + request["width"]]


def run(request, assets, output_path, emit, diagnostics_dir=None, *, ref2va=None, resident=None):
    observer = Observer(emit, diagnostics_dir, request["num_steps"])
    timings = {}
    peaks = {}
    mx.set_memory_limit(80 * 1024**3)
    mx.set_cache_limit(4 * 1024**3)
    mx.set_wired_limit(min(48 * 1024**3, mx.device_info()["max_recommended_working_set_size"]))
    pipeline = Pipeline(model_root=assets["components"], mlx_dit_checkpoint=assets["checkpoint"],
                        vae_dtype="fp32", metal_wired_limit_gib=80,
                        prompt_cache_dir=None, observer=observer)
    pipeline.x2_checkpoint = assets["x2"]["checkpoint"] if request.get("x2", False) else None
    pipeline.resident = resident
    ultrafast = request.get("quality") == "ultrafast"
    if ultrafast:
        if resident is None or not resident.get("single"):
            raise ValueError("UltraFast requires a fresh worker.")
        resident["ultrafast"] = True

    def phase(name, function):
        # Input encoding is independent of X2. Resolve checksum errors
        # before starting a denoising pass or touching decoder weights.
        if name == "denoise" and verification is not None:
            verification.result()
        emit({"phase": name})
        mx.reset_peak_memory()
        start = time.monotonic()
        value = function()
        timings[name] = time.monotonic() - start
        peaks[name] = mx.get_peak_memory() / 1024**3
        return value

    geometry = dict(height=request["model_height"], width=request["model_width"],
                    num_frames=request["model_num_frames"])
    from .ref2va_pipeline import condition_and_denoise
    from .. import x2_assets
    decoder = assets.get("x2") if request.get("x2") else None
    single = resident is not None and resident.get("single", False)
    with x2_assets.verification(decoder, single=single) as verification:
        video, audio, reference_metadata, stats = condition_and_denoise(
            request, ref2va, assets["checkpoint"], observer, phase, resident=resident)
    if not np.isfinite(video).all() or not np.isfinite(audio).all():
        raise ValueError("Nonfinite final latents.")
    observer.capture("latents", lambda: {"video": video, "audio": audio})
    if verification is not None:
        x2_assets.confirm_snapshot(decoder)
    if ultrafast:
        import hashlib
        reference_metadata["ultrafast"].update(
            video_latent_sha256=hashlib.sha256(video.tobytes()).hexdigest(),
            audio_latent_sha256=hashlib.sha256(audio.tobytes()).hexdigest())
    frames = phase("video_decode", lambda: pipeline.decode_video(video, **geometry))
    if ultrafast:
        reference_metadata["ultrafast"]["decoder"] = resident.pop("decoder_stats")
    if verification is not None:
        x2_assets.confirm_snapshot(decoder)
    waveform = phase("audio_decode", lambda: pipeline.decode_audio(
        audio, num_frames=request["model_num_frames"]))
    if not np.isfinite(waveform).all() or waveform.shape[0] != 2:
        raise ValueError("Audio must be finite and stereo.")
    observer.capture("audio", lambda: {"waveform": waveform})
    frames = delivery_frames(frames, request)
    samples = (request["num_frames"] * request["audio_sample_rate"] + request["fps"] - 1) // request["fps"]
    if waveform.shape[-1] < samples:
        raise ValueError("Generated audio does not cover the delivery duration.")
    waveform = waveform[:, :samples]
    audio_rms = float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2)))
    if resident is not None:
        from .turbo_metrics import video_std as rgb_std
        video_std = rgb_std(frames)
    else:
        video_std = float(frames.std())
    if audio_rms <= 1e-6 or video_std <= 0:
        raise ValueError("Generated audio is silent or video is constant.")
    phase("mux", lambda: pipeline.mux(frames, waveform, Path(output_path)))
    result = dict(timings_seconds=timings, peak_memory_gib=peaks, actual_nfe=observer.nfe,
                video_tiles=observer.tiles, vsa=stats,
                sparse_implementation="direct_nax" if ref2va["attention"] == "vsa" else None,
                attention_implementation="mlx_bf16_sdpa" if ref2va["attention"] == "dense" else "vsa_int8qk",
                diagnostic_export_seconds=observer.export_seconds,
                diagnostics_enabled=diagnostics_dir is not None,
                audio_rms=audio_rms, video_std=video_std, ref2va=reference_metadata)
    if ultrafast:
        result.update(actual_nfe=2, solver_updates=observer.nfe)
    if verification is not None:
        result["x2_model"] = verification.result()
    return result
