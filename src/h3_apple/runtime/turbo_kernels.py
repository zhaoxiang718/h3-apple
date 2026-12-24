"""Metal kernels for the four-step H3 Fast checkpoint.

Keep the reference BF16 rounding points. The row indices come from the
validated Ref2VA layout, AdaLN schedule and tile geometry. All kernels use
the original row order and contiguous, aligned group64 vectors.
"""

from functools import cache
from typing import NamedTuple

import mlx.core as mx


# Match MLX 0.32 RMSNorm's four consecutive inputs per lane and round
# the normalized value to BF16 before multiplying by the norm weight.
HEAD = r"""
const uint i = thread_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint row = (i / 32) / H;
const float4 x = float4(((const device bfloat4*)X)[i]);
float squared = 0;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) squared += x[j] * x[j];
const float inv = metal::precise::rsqrt(simd_sum(squared) * (1.0f / 128.0f) + Eps[0]);
const bfloat4 weight = ((const device bfloat4*)W)[lane];
const bfloat4 norm = bfloat4(x * inv) * weight;
// The first 24 lanes hold two halves of 48 channels each. Every lane
// participates in the shuffle, including the eight passthrough lanes.
const ushort mate = lane < 12 ? lane + 12 : (lane < 24 ? lane - 12 : lane);
const float4 v = float4(norm);
float4 other;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) other[j] = simd_shuffle(v[j], mate);
if (lane < 24) {
    const uint k = row * 24 + lane;
    const float4 a = v * ((const device float4*)Cos)[k];
    const float4 b = (lane < 12 ? -other : other) * ((const device float4*)Sin)[k];
    ((device bfloat4*)Y)[i] = bfloat4(a + b);
} else {
    ((device bfloat4*)Y)[i] = norm;
}
"""

ROW = r"""
#pragma clang fp contract(off)
threadgroup float partial[32];
const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint u = thread_index_in_threadgroup;
const uint start = row * 1344;
const uint off = I[row] * 1344;
// Exactly 1,024 threads handle the 1,344 four-element vectors. Changing
// the thread count changes the reduction order and downstream VSA routing.
float4 values[2];
float squared = 0;
#pragma clang loop unroll(full)
for (uint j = 0; j < 2; ++j) {
    const uint c = u + j * 1024;
    if (c < 1344) {
        const bfloat4 x = ((const device bfloat4*)X)[start + c];
#ifdef H3_PRE_FFN
        const bfloat4 gate = ((const device bfloat4*)Gate)[off + c];
        const bfloat4 previous = ((const device bfloat4*)Residual)[start + c];
        const bfloat4 product = x * gate;
        const bfloat4 combined = previous + product;
        ((device bfloat4*)Y)[start + c] = combined;
        const float4 v = float4(combined);
#else
        const float4 v = float4(x);
#endif
        values[j] = v;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) squared += v[k] * v[k];
    }
}
const float lane_sum = simd_sum(squared);
if (lane == 0) partial[sg] = lane_sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float total = simd_sum(partial[lane]);
const float inv = metal::precise::rsqrt(total / 5376.0f + Eps[0]);
#pragma clang loop unroll(full)
for (uint j = 0; j < 2; ++j) {
    const uint c = u + j * 1024;
    if (c < 1344) {
        const bfloat4 norm = bfloat4(values[j] * inv) * ((const device bfloat4*)W)[c];
        const bfloat4 scaled = norm * ((const device bfloat4*)S)[off + c];
        const bfloat4 result = scaled + ((const device bfloat4*)B)[off + c];
#ifndef H3_PRE_FFN
        // The unquantized compression gate still needs the BF16 input.
        ((device bfloat4*)Y)[start + c] = result;
#endif
        // Four channels per lane, sixteen lanes per group. The last
        // 320 vectors of this row cover exactly ten complete SIMD groups.
        const float4 v = float4(result);
        const float4 mag = abs(v);
        float peak = max(max(mag.x, mag.y), max(mag.z, mag.w));
        #pragma clang loop unroll(full)
        for (ushort k = 8; k > 0; k >>= 1) peak = max(peak, simd_shuffle_xor(peak, k));
        const float invq = peak > 0 ? 127.0f / peak : 0.0f;
        const int4 q = clamp(int4(rint(v * invq)), int4(-127), int4(127));
        ((device uchar4*)Codes)[start + c] = uchar4(q + 128);
        int sum = (q.x + q.y) + (q.z + q.w);
        #pragma clang loop unroll(full)
        for (ushort k = 8; k > 0; k >>= 1) sum += simd_shuffle_xor(sum, k);
        if ((lane & 15) == 0) {
            const uint i = (start + c) / 16;
            const bfloat scale = bfloat(peak * (1.0f / 127.0f));
            Scales[i] = scale;
            Sums[i] = short(sum);
            Offset[i] = bfloat(float(scale) * float(sum));
        }
    }
}
"""

RESIDUAL = r"""
const uint i = thread_position_in_grid.x;
const uint row = i / (K / 4);
const uint offset = uint(I[row]) * (K / 4) + (i % (K / 4));
const bfloat4 x = ((const device bfloat4*)X)[i];
const bfloat4 scale = ((const device bfloat4*)Scale)[offset];
const bfloat4 residual = ((const device bfloat4*)Residual)[i];
const bfloat4 product = x * scale;
((device bfloat4*)Y)[i] = product + residual;
"""

# Match the order of MLX 0.32's strided 64-row reduction. Sum rows
# 0+32, 1+33, ... before a SIMD reduction. The extra column avoids bank
# conflicts when the second half of the kernel reads a transposed tile.
GATHER = r"""
threadgroup float partial[32 * 33];
const uint group = threadgroup_position_in_grid.x;
const uint column = (group % 4) * 32;
const uint tile = group / (H * 4);
const uint head = (group / 4) % H;
const uint local_row = thread_index_in_threadgroup / 8;
const uint ch = (thread_index_in_threadgroup % 8) * 4;
const uint token = tile * 64 + local_row;
const uint x0 = uint(Index[token]), x1 = uint(Index[token + 32]);
const uint plane = H * 128;
const uint d = head * 128 + column + ch;
const bfloat4 a = x0 < M ? *((const device bfloat4*)(X + x0 * plane + d)) : bfloat4(0);
const bfloat4 b = x1 < M ? *((const device bfloat4*)(X + x1 * plane + d)) : bfloat4(0);
const uint offset = HEADMAJOR ? ((head * N + token) * 128 + column + ch) : token * plane + d;
const uint stride = HEADMAJOR ? 128 : plane;
*((device bfloat4*)(Tiled + offset)) = a;
*((device bfloat4*)(Tiled + offset + 32 * stride)) = b;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) partial[(ch + j) * 33 + local_row] = float(a[j]) + float(b[j]);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint lane = thread_index_in_simdgroup;
const uint start = simdgroup_index_in_threadgroup * 4;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) {
    const float total = simd_sum(partial[(start + j) * 33 + lane]);
    if (lane == 0) Sums[tile * plane + head * 128 + column + start + j] = total;
}
"""

# Read sparse output directly in its native head-major order. Combine each
# pair with the dense prefix or video output, round to BF16 and immediately
# pack for the output projection. One SIMD group covers a full group of 64.
MERGE = r"""
const uint i = thread_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint row = i / (H * 64);
const uint head = (i / 64) % H;
const uint pos = uint(I[row]);
const uint tile = pos / 64;
const float2 coarse = ((const device float2*)Coarse)[(head * T + tile) * 64 + i % 64];
const float2 gate = float2(((const device bfloat2*)Gate)[i]);
const float2 fine = row < P ?
    float2(((const device bfloat2*)Prefix)[(head * P + row) * 64 + i % 64]) :
    float2(((const device bfloat2*)Video)[(head * T * 64 + pos) * 64 + i % 64]);
const float2 product = coarse * gate;
const float2 v = float2(bfloat2(fine + product));
const float peak = simd_max(max(abs(v.x), abs(v.y)));
const float inv = peak > 0 ? 127.0f / peak : 0.0f;
const int2 q = clamp(int2(rint(v * inv)), int2(-127), int2(127));
((device uchar2*)Codes)[i] = uchar2(q + 128);
const int sum = simd_sum(q.x + q.y);
if (lane == 0) {
    const bfloat scale = bfloat(peak * (1.0f / 127.0f));
    Scales[i / 32] = scale;
    Sums[i / 32] = short(sum);
    Offset[i / 32] = bfloat(float(scale) * float(sum));
}
"""


class PackedRows(NamedTuple):
    """Group64 operands in the same order as NativeAffineW8A8.pack."""

    codes: mx.array
    scales: mx.array
    sums: mx.array
    offset: mx.array


@cache
def _packer(name):
    if name == "merge":
        inputs, outputs, source = "Coarse Gate Prefix Video I", [], MERGE
    else:
        inputs, outputs, source = "X W Eps I S B", ["Y"], ROW
        if name == "pre_ffn":
            inputs += " Gate Residual"
            source = "#define H3_PRE_FFN 1\n" + source
    return mx.fast.metal_kernel(
        name="h3_turbo_pack_" + name, input_names=inputs.split(),
        output_names=outputs + ["Codes", "Scales", "Sums", "Offset"],
        source=source, compile_options={"math_mode": "safe"})


def _encoded(rows, width, *, keep=False):
    shapes = [(rows, width)] + [(rows, width // 64)] * 3
    types = [mx.uint8, mx.bfloat16, mx.int16, mx.bfloat16]
    if keep:
        shapes.insert(0, (rows, width))
        types.insert(0, mx.bfloat16)
    return dict(output_shapes=shapes, output_dtypes=types)


@cache
def _kernel(name, arguments, body):
    return mx.fast.metal_kernel(
        name="h3_turbo_" + name, source=body, input_names=arguments.split(),
        output_names=["Y"], compile_options={"math_mode": "safe"})


def _run(name, names, source, inputs, shape, template):
    count = 1
    for size in shape:
        count *= size
    if count % 4 or count <= 0 or count >= 2**31:
        raise ValueError("Turbo requires a bounded, vector-aligned output.")
    return _kernel(name, names, source)(
        inputs=inputs, template=template, grid=(count // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[shape], output_dtypes=[mx.bfloat16])[0]


@cache
def _eps(value):
    return mx.array([value], mx.float32)


def normalize_rotary(x, weight, eps, cos, sin):
    """One SIMD group normalizes a head and rotates its first 96 channels."""
    rows, heads, dim = x.shape
    if (dim != 128 or weight.shape != (128,) or cos.shape != (rows, 96)
            or sin.shape != cos.shape or not x.dtype == weight.dtype == mx.bfloat16
            or not cos.dtype == sin.dtype == mx.float32):
        raise ValueError("Unexpected Turbo rotary geometry or precision.")
    return _run("rotary", "X W Eps Cos Sin", HEAD, [x, weight, _eps(eps), cos, sin],
                x.shape, [("H", heads)])


def _check_rows(x, scale, indices):
    rows, width = x.shape
    if (width % 4 or scale.ndim != 2 or scale.shape[1] != width
            or not x.dtype == scale.dtype == mx.bfloat16
            or indices.shape != (rows,) or indices.dtype != mx.int32):
        raise ValueError("Unexpected Turbo modulation geometry or precision.")


def normalize_and_pack(x, weight, eps, scale, shift, indices, *, residual=None, gate=None):
    """Return the BF16 gate input or updated residual, plus packed projections."""
    _check_rows(x, scale, indices)
    if (x.shape[1] != 5376 or weight.shape != (5376,) or shift.shape != scale.shape
            or not weight.dtype == shift.dtype == mx.bfloat16 or x.size >= 2**31):
        raise ValueError("Unexpected Turbo normalization geometry or precision.")
    inputs = [x, weight, _eps(eps), indices, 1.0 + scale, shift]
    if (residual is None) != (gate is None):
        raise ValueError("Both residual and gate are required before the feed-forward layer.")
    if residual is not None:
        if (gate.shape != scale.shape or residual.shape != x.shape
                or not gate.dtype == residual.dtype == mx.bfloat16):
            raise ValueError("Unexpected Turbo residual geometry or precision.")
        inputs += [gate, residual]
    op = _packer("pre_ffn" if residual is not None else "pre_qkv")
    value, *packed = op(
        inputs=inputs, grid=(x.shape[0] * 1024, 1, 1), threadgroup=(1024, 1, 1),
        **_encoded(*x.shape, keep=True))
    return value, PackedRows(*packed)


def add_residual(x, gate, residual, indices):
    _check_rows(x, gate, indices)
    if residual.shape != x.shape or residual.dtype != mx.bfloat16:
        raise ValueError("Unexpected Turbo residual geometry or precision.")
    return _run("residual", "X Scale Residual I", RESIDUAL, [x, gate, residual, indices],
                x.shape, [("K", x.shape[1])])


@cache
def _gather_kernel():
    return mx.fast.metal_kernel(
        name="h3_turbo_gather_pool", input_names=["X", "Index"], output_names=["Tiled", "Sums"],
        source=GATHER, compile_options={"math_mode": "safe"})


def gather_pool(x, geometry, *, head_major=False):
    """Gather, pad and pool in FP32. Emit V in the sparse kernel's layout."""
    rows, heads, dim = x.shape
    padded = geometry.padded_length
    if (x.dtype != mx.bfloat16 or dim != 128 or rows != geometry.total_seq_length
            or geometry.tile_elems != 64 or padded * heads * dim >= 2**31
            or geometry.tile_gather_index.shape != (padded,)
            or geometry.tile_gather_index.dtype != mx.int32):
        raise ValueError("Unexpected Turbo tile geometry or precision.")
    shape = (heads, padded, dim) if head_major else (padded, heads, dim)
    result, sums = _gather_kernel()(
        inputs=[x, geometry.tile_gather_index],
        template=[("H", heads), ("M", rows), ("N", padded), ("HEADMAJOR", head_major)],
        grid=(geometry.num_tiles * heads * 4 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[shape, (geometry.num_tiles, heads, dim)],
        output_dtypes=[mx.bfloat16, mx.float32])
    pooled = sums / mx.array(geometry.variable_block_sizes, dtype=mx.float32)[:, None, None]
    if head_major:
        result = result.transpose(1, 0, 2)
    return result, pooled.transpose(1, 0, 2)


def combine_and_pack(coarse, gate, geometry, prefix, video):
    """Merge the fine and gated coarse terms into group64 output operands."""
    rows, heads, dim = gate.shape
    if (geometry.tile_elems != 64 or dim != 128 or rows != geometry.total_seq_length
            or prefix.shape != (geometry.prefix_length, heads, dim)
            or video.shape != (geometry.padded_length, heads, dim)
            or min(rows, heads, geometry.prefix_length) < 1 or video.size >= 2**31
            or coarse.shape != (heads, geometry.num_tiles, dim)
            or not prefix.dtype == video.dtype == gate.dtype == mx.bfloat16
            or coarse.dtype != mx.float32 or geometry.untile_index.dtype != mx.int32
            or geometry.untile_index.shape != (rows,)):
        raise ValueError("Unexpected Turbo attention output geometry or precision.")
    result = _packer("merge")(
        inputs=[coarse, gate, prefix.transpose(1, 0, 2), video.transpose(1, 0, 2), geometry.untile_index],
        template=[("H", heads), ("T", geometry.num_tiles), ("P", geometry.prefix_length)],
        grid=(gate.size // 2, 1, 1), threadgroup=(256, 1, 1),
        **_encoded(rows, heads * dim))
    return PackedRows(*result)


class TurboOps:
    """A per-request adapter for the Fast transformer's Metal operations."""

    normalize_rotary = staticmethod(normalize_rotary)
    add_residual = staticmethod(add_residual)
    gather_pool = staticmethod(gather_pool)

    def __init__(self, dispatch):
        self.dispatch = dispatch

    def normalize_and_pack(self, *args, **kwargs):
        result = normalize_and_pack(*args, **kwargs)
        self.dispatch.projection.pack_calls += 1
        return result

    def combine(self, coarse, gate, geometry, prefix, video):
        result = combine_and_pack(coarse, gate, geometry, prefix, video)
        self.dispatch.projection.pack_calls += 1
        return result

    def _project(self, packed, weight):
        return self.dispatch.projection.project_packed(packed, self.dispatch.prepared[id(weight)])

    def project_qkv(self, weights, packed):
        # Consume one activation pack for all three projections. Nothing
        # remains cached between layers or requests.
        q = self._project(packed, weights["attn.to_q.weight"])
        k = self._project(packed, weights["attn.to_k.weight"])
        v = self._project(packed, weights["attn.to_v.weight"])
        self.dispatch.reuses += 2
        return q, k, v

    def project_attention(self, weights, packed):
        if not isinstance(packed, PackedRows):
            raise ValueError("Turbo requires packed sparse attention output.")
        return self._project(packed, weights["attn.to_out.0.weight"])

    def feed_forward(self, weights, packed):
        hidden = self._project(packed, weights["ff.net.0.proj.weight"])
        swiglu = self.dispatch.projection.pack_swiglu(hidden)
        return self._project(swiglu, weights["ff.net.2.weight"])
