"""Test the Turbo pointwise kernels against the original MLX graphs."""

import os

import pytest

np = pytest.importorskip("numpy")
mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.hardware


def tensors(seed):
    rng = np.random.default_rng(seed)
    def array(*shape, dtype=mx.bfloat16):
        return mx.array(rng.normal(size=shape).astype(np.float32)).astype(dtype)
    return array


@pytest.mark.parametrize("rows,heads", [(65, 2), (131, 7), (251, 56)])
def test_rotary_matches_two_separate_products(rows, heads):
    from h3_apple._vendor.fastvideo_mlx.minimax_h3 import apply_h3_rotary
    from h3_apple.runtime import turbo_kernels as turbo
    rand = tensors(17 + rows)
    x = rand(rows, heads, 128)
    c, s = [rand(rows, 96, dtype=mx.float32) for _ in range(2)]
    weight = rand(128)
    norm = mx.fast.rms_norm(x, weight, 1e-6)
    out = turbo.normalize_rotary(x, weight, 1e-6, c, s)
    assert bool(mx.array_equal(out, apply_h3_rotary(norm, c, s)))
    assert bool(mx.array_equal(out[..., 96:], norm[..., 96:]))
    with pytest.raises(ValueError, match="rotary"):
        turbo.normalize_rotary(x, weight, 1e-6, c[:, :48], s)


def assert_packed(reference, packed):
    from h3_apple.runtime.affine_native import NativeAffineW8A8
    from h3_apple.runtime.turbo_kernels import PackedRows

    regular = NativeAffineW8A8(output_float32=False).pack(reference)
    assert isinstance(packed, PackedRows)
    for x, y in zip(regular, packed, strict=True):
        assert (x.shape, x.dtype) == (y.shape, y.dtype)
        if x.dtype == mx.bfloat16:
            x, y = x.view(mx.uint16), y.view(mx.uint16)
        assert bool(mx.array_equal(x, y))


@pytest.mark.parametrize("rows,width", [(1, 5376), (7, 5376), (69, 5376), (179, 5376)])
def test_modulation_and_residual_do_not_contract_bf16_rounding(rows, width):
    from h3_apple._vendor.fastvideo_mlx.minimax_h3 import _modulate
    from h3_apple.runtime import turbo_kernels as turbo
    rand = tensors(109 + width)
    x, residual = [rand(rows, width) for _ in range(2)]
    scale, shift, gate = mx.split(rand(27, 3 * width), 3, axis=-1)
    indices = mx.array(np.random.default_rng(43).integers(0, 27, rows, dtype=np.int32))
    weight = rand(width)
    norm = mx.fast.rms_norm(x, weight, 1e-6)
    expected = _modulate(norm, (1.0 + scale)[indices], shift[indices])
    actual, packed = turbo.normalize_and_pack(x, weight, 1e-6, scale, shift, indices)
    assert bool(mx.array_equal(actual, expected))
    assert_packed(expected, packed)
    assert bool(mx.array_equal(turbo.add_residual(x, gate, residual, indices),
                               residual + gate[indices] * x))
    updated, second = turbo.normalize_and_pack(
        x, weight, 1e-6, scale, shift, indices, residual=residual, gate=gate)
    mixed = residual + gate[indices] * x
    assert bool(mx.array_equal(updated, mixed))
    normalized = mx.fast.rms_norm(mixed, weight, 1e-6)
    assert_packed(_modulate(normalized, (1.0 + scale)[indices], shift[indices]), second)
    with pytest.raises(ValueError, match="Both"):
        turbo.normalize_and_pack(x, weight, 1e-6, scale, shift, indices, residual=residual)
    with pytest.raises(ValueError, match="residual"):
        turbo.normalize_and_pack(x, weight, 1e-6, scale, shift, indices, gate=gate[:-1], residual=residual)
    with pytest.raises(ValueError, match="modulation"):
        turbo.add_residual(x, gate, residual, indices[:-1])


@pytest.mark.parametrize("rows", [1, 9, 129])
def test_norm_packer_handles_zero_groups_halfway_rounding_and_last_vectors(rows):
    from h3_apple.runtime import turbo_kernels as turbo
    raw = np.zeros(5376, dtype=np.float32)
    raw[64:72] = [-127., -1.5, -.5, .5, 1.5, 2.5, 126., 127.]
    raw[-4:] = [127., -127., -126., -125.]
    x = mx.zeros((rows, 5376), dtype=mx.bfloat16)
    bias = mx.array(np.stack([raw, -raw])).astype(mx.bfloat16)
    scale = mx.zeros_like(bias)
    idx = mx.arange(rows, dtype=mx.int32) % 2
    value, packed = turbo.normalize_and_pack(x, bias[0], 1e-6, scale, bias, idx)
    assert bool(mx.array_equal(value, bias[idx]))
    assert_packed(bias[idx], packed)
    assert bool(mx.all(packed.codes[:, :64] == 128))
    assert bool(mx.all(packed.scales[:, 0] == 0))
    assert bool(mx.all(packed.sums[:, 0] == 0))


@pytest.mark.parametrize("segments,shape,heads", [
    ((39, 23, 4), (5, 7, 9), 3), ((64, 65), (4, 4, 4), 3),
    ((1,), (1, 1, 2), 1), ((1, 2, 65), (7, 3, 6), 4), ((31, 73), (3, 4, 2), 56),
])
def test_gather_and_coarse_combination_match_reference_with_padding(segments, shape, heads):
    from h3_apple._vendor.fastvideo_mlx import minimax_h3_vsa as vsa
    from h3_apple.runtime import turbo_kernels as turbo
    rand = tensors(47)
    geo = vsa.build_h3_tile_geometry(segments, shape, 64)
    x = rand(geo.total_seq_length, heads, 128)
    gate = rand(geo.total_seq_length, heads, 128)
    tiled = vsa._tile_hidden(x, geo)
    scores = rand(heads, geo.num_tiles, geo.num_tiles, dtype=mx.float32)
    pooled = vsa._pool_tiles(tiled, geo.variable_block_sizes, 64)
    for major in (False, True):
        result, means = turbo.gather_pool(x, geo, head_major=major)
        assert bool(mx.array_equal(result, tiled))
        assert bool(mx.array_equal(means, pooled))
    coarse = mx.softmax(scores, axis=-1) @ pooled
    prefix = rand(geo.prefix_length, heads, 128)
    video = rand(geo.num_video_tiles * 64, heads, 128)
    prefix_pad = mx.concatenate([prefix, mx.zeros((1, heads, 128), dtype=prefix.dtype)])[geo.prefix_gather_index]
    fine = mx.concatenate([prefix_pad, video], axis=0)
    addition = vsa._gate_compress_output(scores, tiled, vsa._tile_hidden(gate, geo), geo)
    expected = vsa._untile_hidden((fine.astype(mx.float32) + addition).astype(mx.bfloat16), geo)
    # The sparse kernel leaves prefix padding. Fill it with unrelated
    # values to detect accidental reads in place of the dense result.
    padding = rand(geo.num_prefix_tiles * 64, heads, 128)
    raw = mx.concatenate([padding, video], axis=0)
    for storage in (raw, mx.contiguous(raw.transpose(1, 0, 2)).transpose(1, 0, 2)):
        packed = turbo.combine_and_pack(coarse, gate, geo, prefix, storage)
        assert_packed(expected.reshape(geo.total_seq_length, -1), packed)
    with pytest.raises(ValueError, match="output"):
        turbo.combine_and_pack(coarse, gate, geo, prefix[:-1], raw)
    with pytest.raises(ValueError, match="output"):
        turbo.combine_and_pack(coarse, gate, geo, prefix, video)
    with pytest.raises(ValueError, match="output"):
        turbo.combine_and_pack(coarse.astype(mx.bfloat16), gate, geo, prefix, raw)


@pytest.mark.parametrize("m,k,n", [
    (31, 64, 64), (2, 256, 64), (67, 512, 128), (571, 768, 600),
    # Exercise narrow rows, unaligned scalar tails and incomplete scale strips.
    (1, 256, 1), (5, 512, 3), (65, 768, 7), (64, 1024, 63), (19, 1280, 65),
    (63, 1536, 68), (68, 1792, 72), (513, 2048, 579), (509, 2304, 580),
    (539, 5376, 576), (557, 7168, 1024), (689, 14336, 576),
])
def test_vector_staging_partial_strips_and_tile_edges(m, k, n):
    from h3_apple._vendor.fastvideo_mlx.fastwan import QuantizedMatrix, MLXQuantizationSpec
    from h3_apple.runtime.affine_native import NativeAffineW8A8
    rand = tensors(31 + m)
    x = rand(m, k)
    codes, scales, biases = mx.quantize(rand(n, k), group_size=64, bits=8)
    weight = QuantizedMatrix(codes, scales, biases, MLXQuantizationSpec("affine", 8, 64), mx.bfloat16)
    regular = NativeAffineW8A8(output_float32=False)
    turbo = NativeAffineW8A8(output_float32=False, turbo=True)
    prepared = regular.prepare(weight)
    packed = regular.pack(x)
    expected = regular.native(packed, prepared)
    actual = turbo.native(packed, prepared)
    assert bool(mx.array_equal(actual, expected))
    own = turbo.prepare(weight)
    assert ("sums" in own) == (k % 256 != 0)
    for name in ("codes", "scales", "biases", "high", "low"):
        assert bool(mx.array_equal(own[name], prepared[name]))
    assert bool(mx.array_equal(turbo.native(packed, own), expected))


def test_bf16_silu_table_and_packed_activations_cover_every_finite_gate():
    from h3_apple.runtime.affine_native import _silu_table, NativeAffineW8A8
    from h3_apple.runtime.swiglu import bounded_swiglu
    # Evaluate all finite BF16 bit patterns in reverse order independently.
    bits = np.arange(65536, dtype=np.uint16)[::-1].copy()
    bits[(bits & 0x7f80) == 0x7f80] = 0
    index = mx.array(bits, dtype=mx.uint16)
    gate = index.view(mx.bfloat16)
    expected = gate * mx.sigmoid(gate)
    assert bool(mx.array_equal(_silu_table()[index.astype(mx.int32)].view(mx.uint16),
                               expected.view(mx.uint16)))
    gate = gate.reshape(256, 256)
    hidden = mx.concatenate([mx.full(gate.shape, .25, dtype=mx.bfloat16), gate], axis=-1)
    projection = NativeAffineW8A8(output_float32=False, turbo=True)
    regular = projection.pack(bounded_swiglu(hidden))
    actual = projection.pack_swiglu(hidden)
    assert all(bool(mx.array_equal(a, b)) for a, b in zip(regular, actual, strict=True))
    with pytest.raises(ValueError, match="SwiGLU"):
        projection.pack_swiglu(hidden[:, :-1])


@pytest.mark.parametrize("rows,k", [(1, 64), (127, 512), (97, 14336)])
def test_swiglu_pack_strides_and_signed_values(rows, k):
    from h3_apple.runtime.affine_native import NativeAffineW8A8
    from h3_apple.runtime.swiglu import bounded_swiglu
    hidden = tensors(107 + rows)(rows, k * 4)[:, ::2]
    projection = NativeAffineW8A8(output_float32=False, turbo=True)
    reference = projection.pack(bounded_swiglu(hidden))
    actual = projection.pack_swiglu(hidden)
    for a, b in zip(reference, actual, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert bool(mx.array_equal(a, b))


@pytest.mark.parametrize("length", [1, 7, 32, 257, 1797])
def test_x2_rotation_keeps_separate_products_and_serial_norm(length):
    from h3_apple._vendor.fastvideo_mlx import minimax_h3_video_vae as core
    from h3_apple.runtime.turbo_x2 import rotated_head

    def reference(raw, bias, c, s):
        x = (raw.astype(mx.float32) + bias).reshape(-1, 1, 32, 64)
        x = core._rms_norm_no_affine(x, 1e-5)
        q, _ = core._apply_rotary(x, x, c, s)
        return core._ct(q.astype(mx.float16), 1, 2, 0, 3)

    rand = tensors(78 + length)
    raw = rand(length, 1, 4096, dtype=mx.float16)[:, :, ::2]
    bias = rand(2048, dtype=mx.float32)
    c, s = [rand(length, 1, 1, 48, dtype=mx.float32) for _ in range(2)]
    expected = mx.compile(reference)(raw, bias, c, s)
    actual = rotated_head(raw, bias, c, s)
    assert actual.dtype == expected.dtype == mx.float16
    assert bool(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)))
    if length == 7:
        zeros = rotated_head(mx.zeros_like(raw), mx.zeros_like(bias), c, s)
        assert bool(mx.all(zeros == 0))
        with pytest.raises(ValueError, match="X2"):
            rotated_head(raw, bias, c, s[..., :-4])
        with pytest.raises(ValueError, match="X2"):
            rotated_head(raw.astype(mx.float32), bias, c, s)


@pytest.mark.parametrize("rows,hidden,expansion", [(37, 32, 96), (120, 256, 512), (1797, 2048, 8192)])
def test_x2_split_before_bias_is_exact(rows, hidden, expansion):
    from h3_apple.runtime.quantization import linear_fp16
    from h3_apple.runtime.vae import _compact_ff_input

    def joined(x, w, b):
        value, gate = mx.split(linear_fp16(x, w, b), 2, axis=-1)
        return (value * (gate * mx.sigmoid(gate))).astype(mx.float16)

    def split(x, w, b):
        value, gate = _compact_ff_input(x, w, b)
        return (value * (gate * mx.sigmoid(gate))).astype(mx.float16)

    rand = tensors(273 + rows)
    x = rand(rows, 1, hidden, dtype=mx.float32)
    w = rand(2 * expansion, hidden, dtype=mx.float16) * mx.array(.02, mx.float16)
    b = rand(2 * expansion, dtype=mx.float32)
    assert bool(mx.array_equal(mx.compile(joined)(x, w, b), mx.compile(split)(x, w, b)))


@pytest.mark.parametrize("width", [.002, .02, .4])
def test_x2_fused_ff_preserves_fp16_then_bias(width):
    from h3_apple.runtime.turbo_x2 import project_swiglu
    from h3_apple.runtime.vae import _compact_ff_input

    def reference(x, w, b):
        v, g = _compact_ff_input(x, w, b)
        return (v * (g * mx.sigmoid(g))).astype(mx.float16)

    rand = tensors(200 + int(width * 1000))
    x = rand(1797, 1, 2048, dtype=mx.float32)
    w = rand(16384, 2048, dtype=mx.float16) * mx.array(width, dtype=mx.float16)
    b = rand(16384, dtype=mx.float32)
    expected = mx.compile(reference)(x, w, b)
    actual = mx.compile(project_swiglu)(x, w, b)
    assert actual.shape == (1797, 1, 8192) and actual.dtype == mx.float16
    assert bool(mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)))
    if width == .02:
        with pytest.raises(ValueError, match="X2"):
            project_swiglu(x[:-1], w, b)
        with pytest.raises(ValueError, match="X2"):
            project_swiglu(x, w[:, :-1], b)
        with pytest.raises(ValueError, match="X2"):
            project_swiglu(x, w, b.astype(mx.float16))


@pytest.mark.parametrize("seed", [189, 2026])
def test_x2_attention_projection_rounding_and_layout(seed):
    from h3_apple.runtime.turbo_x2 import project_attention

    def reference(x, w, b, r, s):
        raw = (x @ w.T).astype(mx.float32) + b
        value = raw.astype(mx.float16).reshape(1797, 1, 32, 64)
        return mx.contiguous(value.transpose(1, 2, 0, 3)), r + raw * s

    def fused(x, w, b, r, s):
        return project_attention(x, w, b), project_attention(x, w, b, residual=r, scale=s)

    rand = tensors(seed)
    x = rand(1797, 1, 2048, dtype=mx.float16)
    w = rand(2048, 2048, dtype=mx.float16) * mx.array(.02, dtype=mx.float16)
    b = rand(2048, dtype=mx.float32)
    r = rand(*x.shape, dtype=mx.float32)
    s = rand(2048, dtype=mx.float32)
    expected = mx.compile(reference)(x, w, b, r, s)
    actual = mx.compile(fused)(x, w, b, r, s)
    for ref, out, bits in zip(expected, actual, (mx.uint16, mx.uint32), strict=True):
        assert (ref.shape, ref.dtype) == (out.shape, out.dtype)
        assert bool(mx.array_equal(ref.view(bits), out.view(bits)))
    with pytest.raises(ValueError, match="X2"):
        project_attention(x[:-1], w, b)
    with pytest.raises(ValueError, match="X2"):
        project_attention(x, w, b, residual=r)
    with pytest.raises(ValueError, match="X2"):
        project_attention(x, w, b, residual=r, scale=s[:-1])


@pytest.mark.parametrize("height,width", [(11, 17), (20, 9)])
def test_delivery_bytes_match_host_conversion_and_reject_nonfinite(height, width):
    from h3_apple.runtime.x2_vae import X2VideoVAE
    decoder = object.__new__(X2VideoVAE)
    rows = tensors(41)(1, 12, 7, height, width, dtype=mx.float32)
    host = np.asarray(decoder.denormalize_pixels(rows))
    expected = (np.clip(host, 0.0, 1.0)[0].transpose(1, 2, 3, 0) * 255.0).astype(np.uint8)
    actual = decoder.rgb_frames(rows)
    np.testing.assert_array_equal(actual, expected)
    assert actual.flags.c_contiguous
    with pytest.raises(ValueError, match="nonfinite"):
        decoder.rgb_frames(rows * float("nan"))


@pytest.mark.skipif(os.environ.get("H3_TEST_LARGE_ARRAYS") != "1",
                    reason="opt in to the 15-second X2 color and frame-order check")
def test_long_x2_windows_preserve_all_color_phases_and_the_partial_tail():
    from h3_apple.runtime.x2_vae import X2VideoVAE
    decoder = object.__new__(X2VideoVAE)
    # Distinct phases and times expose both a wrapped channel address and
    # an off-by-one at the 17-frame boundaries, including the final 5 frames.
    channels = np.linspace(-0.75, 0.75, 12, dtype=np.float32)[:, None]
    times = np.arange(362, dtype=np.float32)[None, :] % 47 / 80
    pattern = mx.array((channels + times)[None, :, :, None, None])
    reference = np.asarray(decoder.denormalize_pixels(pattern))
    expected = (np.clip(reference, 0, 1)[0].transpose(1, 2, 3, 0) * 255).astype(np.uint8)
    sample = mx.broadcast_to(pattern, (1, 12, 362, 544, 960))
    assert sample.size > 2**31 - 1
    frames = decoder.rgb_frames(sample)
    assert frames.shape == (362, 1088, 1920, 3)
    for y, x in [(0, 0), (520, 1012), (1086, 1918)]:
        np.testing.assert_array_equal(frames[:, y:y + 2, x:x + 2], expected)
