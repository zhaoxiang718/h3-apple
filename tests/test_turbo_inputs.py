"""CPU fixture weights and small MLX tensors for Turbo's input path."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.hardware


def make_index(root):
    from h3_apple._vendor.fastvideo_mlx.minimax_h3_conditioner import _ShardIndex

    rng = np.random.default_rng(4511)
    files = {}
    for shard in range(4):
        name = f"s{shard}.safetensors"
        values = {}
        for key, shape in (("k", (96, 64)), ("b", (96,)), ("proj", (32, 128))):
            identifier = f"{key}{shard}"
            files[identifier] = name
            values[identifier] = mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)
        files[f"full{shard}"] = name
        values[f"full{shard}"] = mx.arange(19, dtype=mx.float32)
        mx.save_safetensors(str(root / name), values)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
    return _ShardIndex(root)


def test_streamed_order_expansion_and_release(tmp_path):
    index = make_index(tmp_path)
    expected = {k: index.get_mlx(k) for k in index.key_to_shard}
    row = index.get_row("k1", 4)
    assert not index._mlx_shards
    index.defer_cast = True
    for number in (0, 1, 0, 2, 3, 2, 0, 3, 0):
        for prefix in ("k", "b", "proj", "full"):
            key = f"{prefix}{number}"
            x = index.get_mlx(key)
            assert x.dtype == mx.float32 and x.shape == expected[key].shape
            assert bool(mx.array_equal(x.view(mx.uint32), expected[key].view(mx.uint32)))
            assert len(index._mlx_shards) <= 2
            assert key not in index._mlx_shards[index.key_to_shard[key]] or prefix == "full"
    np.testing.assert_array_equal(index.get_row("k1", 4), row)
    index.release_shards()
    assert not index._mlx_shards
    # Repeated use must be independent of prior activations.
    assert bool(mx.array_equal(index.get_mlx("proj2"), expected["proj2"]))
    index.close()
    assert not index._mlx_shards


@pytest.mark.parametrize("changes", [
    {"shape": [0, 64]}, {"shape": [-1, 3]}, {"shape": [32, 2, 96]},
    {"shape": [64, 96]}, {"data_offsets": [-1, 1104]}, {"data_offsets": [0, 32]},
    {"data_offsets": [2**35, 2**35 + 96 * 64 * 2]},
])
def test_streamed_header_rejection(tmp_path, changes):
    index = make_index(tmp_path)
    index.defer_cast = True
    key = "k0"
    path = index.key_to_shard[key]
    index._header_cache[path][0][key].update(changes)
    with pytest.raises(ValueError):
        index.get_mlx(key)


@pytest.mark.parametrize("failure", ["not-dict", "missing", "wrong-shape", "wrong-dtype"])
def test_reject_bad_mlx_objects(tmp_path, monkeypatch, failure):
    index = make_index(tmp_path)
    index.defer_cast = True
    bad = {
        "not-dict": object(),
        "missing": {},
        "wrong-shape": {"k0": mx.ones((64, 96), mx.bfloat16)},
        "wrong-dtype": {"k0": mx.ones((96, 64), mx.float16)},
    }[failure]
    monkeypatch.setattr(mx, "load", lambda *a, **kw: bad)
    with pytest.raises(ValueError):
        index.get_mlx("k0")


@pytest.mark.parametrize("channels,outputs,h,w,stride,padding", [
    (3, 16, 32, 32, (1, 1, 1), 1),
    (3, 128, 64, 96, (1, 1, 1), 1),
    (32, 48, 48, 64, (1, 1, 1), 1),
    (128, 128, 16, 32, (1, 1, 1), 1),
    (128, 128, 33, 33, (1, 2, 2), 0),
    (256, 256, 33, 17, (2, 2, 2), 0),
    (256, 256, 17, 33, (2, 2, 2), 0),
    (512, 512, 8, 16, (1, 1, 1), 1),
])
def test_single_frame_kernel_matches_causal_padding(channels, outputs, h, w, stride, padding):
    from h3_apple._vendor.fastvideo_mlx.minimax_h3_video_vae import _causal_conv3d
    from h3_apple.runtime.ref2va_conditioning import _encoder_kernel

    gen = np.random.default_rng(191 + channels + h)
    x = mx.array(gen.standard_normal((1, channels, 1, h, w), dtype=np.float32))
    weight = gen.standard_normal((outputs, channels, 3, 3, 3), dtype=np.float32)
    bias = mx.array(gen.standard_normal(outputs, dtype=np.float32))
    name = "encoder.conv_in.weight"
    full = _encoder_kernel(name, weight, keyframe_only=False)
    compact = _encoder_kernel(name, weight, keyframe_only=True)
    assert full.shape == (outputs, 3, 3, 3, channels)
    assert compact.shape == (outputs, 1, 3, 3, channels)
    np.testing.assert_array_equal(compact, full[:, -1:])
    common = {"stride": stride, "spatial_padding": padding}
    y = _causal_conv3d(x, mx.array(full), bias, temporal_padding=2, **common)
    z = _causal_conv3d(x, mx.array(compact), bias, temporal_padding=0, **common)
    assert y.shape == z.shape and y.dtype == z.dtype == mx.float32
    assert bool(mx.array_equal(y.view(mx.uint32), z.view(mx.uint32)))


@pytest.mark.parametrize("name", ["quant_conv.weight", "encoder.down_blocks.0.resnets.1.conv_shortcut.weight"])
def test_skip_temporal_shortening_for_unpadded_layers(name):
    from h3_apple.runtime.ref2va_conditioning import _encoder_kernel

    x = np.arange(32 * 16, dtype=np.float32).reshape(32, 16, 1, 1, 1)
    np.testing.assert_array_equal(_encoder_kernel(name, x, keyframe_only=False),
                                  _encoder_kernel(name, x, keyframe_only=True))
    with pytest.raises(ValueError, match="temporal depth"):
        _encoder_kernel(name, np.repeat(x, 3, axis=2), keyframe_only=True)
    with pytest.raises(ValueError, match="temporal depth"):
        _encoder_kernel("encoder.conv_in.weight", x, keyframe_only=True)


def test_compact_encoder_never_consumes_video():
    from h3_apple._vendor.fastvideo_mlx.minimax_h3_video_vae import MLXMiniMaxH3VideoVAE

    vae = object.__new__(MLXMiniMaxH3VideoVAE)
    vae.has_encoder = vae.keyframe_only = True
    clip = mx.zeros((1, 3, 2, 32, 32))
    with pytest.raises(ValueError, match="compact encoder"):
        vae.encode(clip)
    with pytest.raises(ValueError, match="one frame"):
        vae._encode_clip(clip)
    with pytest.raises(ValueError, match="exactly one"):
        vae.encode_keyframe(clip)
