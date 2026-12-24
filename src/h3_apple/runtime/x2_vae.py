"""Optional H3 X2 latent decoder, sharing the H3 core.

Checkpoint: speach1sdef178/MiniMax-H3-X2-Detail-VAE, af8c92d267c6849fec5032c35a65d5766737b338.
The weight license and author NOTICE apply. No Comfy/CUDA implementation is bundled.
"""
from dataclasses import replace
import gc
from pathlib import Path

import mlx.core as mx
import numpy as np

from .._vendor.fastvideo_mlx import minimax_h3_video_vae as core
from ..vsa_conversion import video_key_plan, transform_native
from .vae import make_compiled_block
from .quantization import linear_fp16


def pixel_shuffle(packed):
    """RGB-major (R00,R01,R10,R11,...) NCTHW -> doubled N3THW."""
    if packed.ndim != 5 or packed.shape[1] != 12:
        raise ValueError('X2 requires twelve packed RGB channels')
    b, _, t, h, w = packed.shape
    return mx.contiguous(packed.reshape(b, 3, 2, 2, t, h, w).transpose(0, 1, 4, 5, 2, 6, 3)).reshape(b, 3, t, h * 2, w * 2)


def decode_latents(latents, checkpoint, *, height, width, num_frames, observer=None, tiled=True,
                   resident=None):
    """Shared VSA/SOL entry: normalized NCTHW latents, exactly one unwhitening."""
    from .._vendor.fastvideo_mlx.minimax_h3 import video_latent_num_frames
    expected = (1, 24, video_latent_num_frames(num_frames), height // 16, width // 16)
    if (height <= 0 or width <= 0 or height % 32 or width % 32
            or latents.shape != expected or not np.isfinite(latents).all()):
        raise ValueError("Invalid normalized X2 latent geometry or values.")
    vae = resident.get("x2_vae") if resident is not None else None
    if vae is None:
        vae = load_x2(checkpoint, observer=observer, compact=resident is not None)
        if resident is not None:
            resident["x2_vae"] = vae
    else:
        vae.observer = observer
    z = vae.denormalize_latents(mx.array(latents))
    try:
        if resident is not None and resident.get("ultrafast"):
            from .ultrafast_x2 import decode_shared
            decoded, resident["decoder_stats"] = decode_shared(vae, z)
        else:
            decoded = vae.decode(z, tiled=tiled, tile_sample_min_height=min(height, 256),
                                 tile_sample_min_width=min(width, 256))
    finally:
        vae.observer = None
    if resident is not None and (observer is None or observer.directory is None):
        frames = vae.rgb_frames(decoded)
    else:
        preclamp = vae.denormalize_pixels(decoded)
        if not bool(mx.all(mx.isfinite(preclamp)).item()):
            raise ValueError("Video decoder produced nonfinite pixels.")
        if observer is not None:
            observer.capture("video-preclamp", lambda: {"pixels": np.asarray(preclamp)})
        pixels = np.clip(np.asarray(preclamp), 0.0, 1.0)
        frames = (pixels[0].transpose(1, 2, 3, 0) * 255.0).astype(np.uint8)
    del vae, decoded, z
    gc.collect(); mx.clear_cache()
    if frames.shape != (num_frames, height * 2, width * 2, 3):
        raise ValueError("Unexpected X2 output geometry.")
    return frames


class X2VideoVAE(core.MLXMiniMaxH3VideoVAE):
    """Floating decoder: FP16 projections/SDPA with FP32 residuals and norms."""
    def __init__(self, weights, config, *, observer=None):
        super().__init__(weights, config, has_encoder=False)
        self.observer = observer
        self.traces = []
        self.compiled_block = make_compiled_block(core, self.traces, integer=None)
        self.block_calls = 0

    def _decoder_linear(self, x, weight, bias=None):
        return linear_fp16(x, weight, bias)

    def _decoder_block(self, *args, **kwargs):
        self.block_calls += 1
        return self.compiled_block(*args, **kwargs)

    def _decode_clip(self, z):
        before = self.block_calls
        output = super()._decode_clip(z)
        mx.eval(output)
        if self.block_calls - before != 36 or not bool(mx.all(mx.isfinite(output)).item()):
            raise ValueError('Incomplete or nonfinite X2 decoder tile')
        if self.observer is not None:
            self.observer.tile()
        return output

    @staticmethod
    def _packed_pixels(sample):
        mean = mx.array(np.repeat(np.asarray(core.PIXEL_MEAN, np.float32), 4).reshape(1, 12, 1, 1, 1))
        std = mx.array(np.repeat(np.asarray(core.PIXEL_STD, np.float32), 4).reshape(1, 12, 1, 1, 1))
        return sample.astype(mx.float32) * std + mean

    def denormalize_pixels(self, sample):
        return pixel_shuffle(self._packed_pixels(sample))

    def rgb_frames(self, sample):
        """Clip and truncate before rearranging RGB into the final host layout."""
        if sample.ndim != 5 or sample.shape[:2] != (1, 12):
            raise ValueError("Expected a single X2 video with twelve packed channels.")
        _, _, frames, height, width = sample.shape
        if sample.size > 2**31 - 1:
            # MLX 0.32 can address a short temporal view with signed 32-bit
            # offsets even when the last color planes exceed that range.
            # Slice on the host and send compact windows back to Metal.
            source = np.asarray(sample)
            result = np.empty((frames, height * 2, width * 2, 3), dtype=np.uint8)
            for start in range(0, frames, 17):
                block = np.ascontiguousarray(source[:, :, start:start + 17])
                result[start:start + 17] = self._rgb_block(mx.array(block))
            return result
        return self._rgb_block(sample)

    def _rgb_block(self, sample):
        _, _, frames, height, width = sample.shape
        pixels = self._packed_pixels(sample)
        if not bool(mx.all(mx.isfinite(pixels)).item()):
            raise ValueError("Video decoder produced nonfinite pixels.")
        rgb = (mx.clip(pixels, 0.0, 1.0) * 255.0).astype(mx.uint8)
        unpacked = rgb.reshape(3, 2, 2, frames, height, width).transpose(3, 4, 1, 5, 2, 0)
        return np.asarray(mx.contiguous(unpacked).reshape(frames, height * 2, width * 2, 3))


def load_x2(path, *, observer=None, compact=False):
    path = Path(path)
    source = mx.load(str(path))
    if source['decoder.proj_out.weight'].shape != (12288, 2048):
        raise ValueError('Expected the pinned twelve-channel X2 output head')
    weights, mapped = {}, []
    for key, tensor in source.items():
        # Encoder and B32 source-image enhancement are separate operations.
        if key.startswith(('detail_b32.', 'encoder.', 'quant_conv.')):
            continue
        plan = video_key_plan(key)
        for target, transform in plan:
            value = transform_native(tensor, transform, heads=32, head_dim=64, xp=mx).astype(mx.float32)
            if value.ndim == 5: value = mx.contiguous(value.transpose(0, 2, 3, 4, 1))
            # linear_fp16 already casts these projections on every tile.
            # Apply that same conversion once and keep the FP32 biases,
            # residuals, convolution and all norm parameters unchanged.
            if compact and value.ndim == 2 and target.endswith(".weight") and value.shape[-1] in (24, 2048, 8192):
                value = value.astype(mx.float16)
            if target in weights: raise ValueError('Duplicate X2 parameter: '+target)
            mx.eval(value)
            weights[target] = value
            mapped.append((key, target, transform))
    config = replace(core.MiniMaxH3VideoVAEConfigView(), out_channels=12,
        latents_mean=tuple(np.asarray(source['latents_mean']).tolist()),
        latents_std=tuple(np.asarray(source['latents_std']).tolist()))
    del source
    gc.collect(); mx.clear_cache()
    model = X2VideoVAE(weights, config, observer=observer)
    if compact:
        model.decoder_sync_every = 6
    model.mapping = mapped
    if len(model._decoder_blocks()) != 36 or any(len(block) != 16 for block in model._decoder_blocks()):
        raise ValueError('Incomplete X2 decoder block mapping')
    return model
