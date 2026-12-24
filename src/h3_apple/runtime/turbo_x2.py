"""Fused attention inputs and feed-forward projection for Fast X2 decoding.

Keep the original FP16 projection and SDPA. Accumulate the 64 FP32 squares
in the same order as MLX 0.32.0 and preserve both products of the rotation.
"""

from functools import cache

import mlx.core as mx


_HEAD = r"""
#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
const uint head = i % 32;
const uint row = i / 32;
const device half4* x = ((const device half4*)X) + i * 16;
const device float4* bias = ((const device float4*)Bias) + head * 16;
const device float4* c = ((const device float4*)Cos) + row * 12;
const device float4* s = ((const device float4*)Sin) + row * 12;
device half4* dst = ((device half4*)Y) + (head * S + row) * 16;

float4 values[16];
float total = 0;
#pragma clang loop unroll(full)
for (ushort k = 0; k < 16; ++k) {
    const float4 v = float4(x[k]) + bias[k];
    values[k] = v;
    const float4 squared = v * v;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) total += squared[j];
}
const float denom = metal::precise::sqrt(total * (1.0f / 64.0f) + 1e-5f);
#pragma clang loop unroll(full)
for (ushort k = 0; k < 16; ++k) values[k] /= denom;

// Rotate the first 48 coordinates as two 24-channel halves.
#pragma clang loop unroll(full)
for (ushort k = 0; k < 6; ++k) {
    const float4 a = values[k], b = values[k + 6];
    dst[k] = half4(a * c[k] + (-b) * s[k]);
    dst[k + 6] = half4(b * c[k + 6] + a * s[k + 6]);
}
#pragma clang loop unroll(full)
for (ushort k = 12; k < 16; ++k) dst[k] = half4(values[k]);
"""


@cache
def _head_kernel():
    return mx.fast.metal_kernel(
        name="h3_turbo_x2_head", input_names=["X", "Bias", "Cos", "Sin"],
        output_names=["Y"], source=_HEAD, compile_options={"math_mode": "safe"})


def rotated_head(x, bias, cos, sin):
    """Convert S × 1 × 2048 projection rows to one 32-head attention batch."""
    length = x.shape[0]
    if (not 0 < length < 2**20 or x.shape != (length, 1, 2048)
            or x.dtype != mx.float16 or bias.shape != (2048,)
            or cos.shape != (length, 1, 1, 48) or sin.shape != cos.shape
            or not bias.dtype == cos.dtype == sin.dtype == mx.float32):
        raise ValueError("Unexpected Turbo X2 head geometry or precision.")
    return _head_kernel()(
        inputs=[x, bias, cos, sin], template=[("S", length)],
        grid=(length * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 32, length, 64)], output_dtypes=[mx.float16])[0]


def attention_inputs(block, normed, cos, sin):
    """Apply each FP32 bias after its FP16 projection."""
    x = normed.astype(mx.float16)
    q, k = [
        rotated_head(x @ block[f"attn.to_{name}.weight"].T, block[f"attn.to_{name}.bias"], cos, sin)
        for name in ("q", "k")
    ]
    if x.shape[0] == 1797:
        return q, k, project_attention(x, block["attn.to_v.weight"], block["attn.to_v.bias"])
    v = (x @ block["attn.to_v.weight"].T).astype(mx.float32) + block["attn.to_v.bias"]
    v = v.reshape(x.shape[0], 1, 32, 64).astype(mx.float16)
    return q, k, mx.contiguous(v.transpose(1, 2, 0, 3))


# The original projection is rounded to FP16 before its FP32 bias. Compute
# the two halves side by side so the full 1797 x 16384 temporary is never
# materialized. The sigmoid follows MLX 0.32.0 unary_ops.h (Apple, MIT,
# see metal/p085_MLX_LICENSE.txt).
_MPP_HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""

_SWIGLU = r"""
using namespace mpp::tensor_ops;
constexpr int rows = ROWS, width = 2048, hidden = 8192;
constexpr auto desc = matmul2d_descriptor(
    64, 128, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<4>> op;
using Matrix = tensor<device half, dextents<int, 2>, tensor_inline>;
Matrix x(const_cast<device half*>(X), dextents<int, 2>(width, rows));
Matrix w(const_cast<device half*>(Weight), dextents<int, 2>(width, 2 * hidden));
const int first_row = threadgroup_position_in_grid.y * 64;
const int first_col = threadgroup_position_in_grid.x * 128;
auto input = x.slice(0, first_row);
auto a = w.slice(0, first_col);
auto b = w.slice(0, hidden + first_col);
auto value = op.template get_destination_cooperative_tensor<decltype(input), decltype(a), float>();
auto gate = op.template get_destination_cooperative_tensor<decltype(input), decltype(b), float>();
op.run(input, a, value);
op.run(input, b, gate);
#pragma clang loop unroll(full)
for (ushort i = 0; i < value.get_capacity(); ++i) {
    const auto coord = value.get_multidimensional_index(i);
    const uint row = first_row + coord[1];
    const uint col = first_col + coord[0];
    if (row < rows && value.is_valid_element(i)) {
        const float v = float(half(value[i])) + Bias[col];
        const float g = float(half(gate[i])) + Bias[hidden + col];
        const float neg = 1.0f / (1.0f + metal::fast::exp(metal::abs(g)));
        const float sigmoid = metal::select(1.0f - neg, neg, g < 0.0f);
        Y[row * hidden + col] = half(v * (g * sigmoid));
    }
}
"""


@cache
def _swiglu_kernel():
    return mx.fast.metal_kernel(
        name="h3_turbo_x2_swiglu", input_names=["X", "Weight", "Bias"],
        output_names=["Y"], source=_SWIGLU, header=_MPP_HEADER, compile_options={"math_mode": "safe"})


def project_swiglu(x, weight, bias):
    """Fuse the first feed-forward projection and activation of a full X2 tile."""
    if (x.shape != (1797, 1, 2048) or weight.shape != (16384, 2048) or bias.shape != (16384,)
            or x.dtype != mx.float32 or weight.dtype != mx.float16 or bias.dtype != mx.float32):
        raise ValueError("Unexpected Turbo X2 feed-forward shape or precision.")
    return project_swiglu_rows(x.reshape(1797, 2048).astype(mx.float16), weight, bias).reshape(1797, 1, 8192)


def project_swiglu_rows(x, weight, bias):
    """Project one X2 tile or UltraFast's shared rows without a double-width buffer."""
    rows = x.shape[0]
    if (not 0 < rows < 2**18 or x.shape != (rows, 2048) or weight.shape != (16384, 2048)
            or bias.shape != (16384,) or x.dtype != mx.float16 or weight.dtype != mx.float16
            or bias.dtype != mx.float32):
        raise ValueError("Unexpected X2 projection row count or precision.")
    return _swiglu_kernel()(
        inputs=[x, weight, bias], template=[("ROWS", rows)],
        grid=(64 * 128, (rows + 63) // 64, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, 8192)], output_dtypes=[mx.float16])[0]


# Both 2048-wide attention projections have the same matrix geometry.
# A group writes four adjacent channels if the cooperative layout allows
# it. The scalar path handles any other legal element ordering.
_ATTENTION_PROJECTION = r"""
#pragma clang fp contract(off)
using namespace mpp::tensor_ops;
constexpr int rows = 1797, width = 2048;
constexpr auto desc = matmul2d_descriptor(
    64, 64, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<4>> op;
using Matrix = tensor<device half, dextents<int, 2>, tensor_inline>;
Matrix x(const_cast<device half*>(X), dextents<int, 2>(width, rows));
Matrix w(const_cast<device half*>(Weight), dextents<int, 2>(width, width));
const int first_row = threadgroup_position_in_grid.y * 64;
const int first_col = threadgroup_position_in_grid.x * 64;
auto input = x.slice(0, first_row);
auto weights = w.slice(0, first_col);
auto tile = op.template get_destination_cooperative_tensor<decltype(input), decltype(weights), float>();
op.run(input, weights, tile);
#pragma clang loop unroll(full)
for (ushort i = 0; i < tile.get_capacity(); i += 4) {
    const auto id = tile.get_multidimensional_index(i);
    const uint row = first_row + id[1], col = first_col + id[0];
    bool packed = (col & 3) == 0 && i + 3 < tile.get_capacity();
    #pragma clang loop unroll(full)
    for (ushort j = 1; j < 4; ++j) {
        if (i + j < tile.get_capacity()) {
            const auto next = tile.get_multidimensional_index(i + j);
            packed = packed && next[1] == id[1] && next[0] == id[0] + j;
        }
    }
    if (packed) {
        if (row < rows && tile.is_valid_element(i)) {
            const float4 v = float4(tile[i], tile[i + 1], tile[i + 2], tile[i + 3]);
            const float4 y = float4(half4(v)) + *((const device float4*)(Bias + col));
#ifdef H3_X2_VALUE
            const uint offset = ((col / 64) * rows + row) * 64 + col % 64;
            *((device half4*)(Y + offset)) = half4(y);
#else
            const uint offset = row * width + col;
            const float4 base = *((const device float4*)(Residual + offset));
            const float4 factor = *((const device float4*)(Scale + col));
            *((device float4*)(Y + offset)) = base + y * factor;
#endif
        }
    } else {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            if (i + j >= tile.get_capacity() || !tile.is_valid_element(i + j)) continue;
            const auto pos = tile.get_multidimensional_index(i + j);
            const uint r = first_row + pos[1], c = first_col + pos[0];
            if (r >= rows) continue;
            const float y = float(half(tile[i + j])) + Bias[c];
#ifdef H3_X2_VALUE
            Y[((c / 64) * rows + r) * 64 + c % 64] = half(y);
#else
            Y[r * width + c] = Residual[r * width + c] + y * Scale[c];
#endif
        }
    }
}
"""


@cache
def _projection_kernel(value):
    tag = "value" if value else "output"
    return mx.fast.metal_kernel(
        name=f"h3_turbo_x2_{tag}",
        input_names=["X", "Weight", "Bias"] + ([] if value else ["Residual", "Scale"]),
        output_names=["Y"], header=_MPP_HEADER,
        source=("#define H3_X2_VALUE 1\n" if value else "") + _ATTENTION_PROJECTION,
        compile_options={"math_mode": "safe"})


def project_attention(x, weight, bias, *, residual=None, scale=None):
    """Emit transposed values or an output projection with a separate residual add."""
    if (x.shape != (1797, 1, 2048) or weight.shape != (2048, 2048) or bias.shape != (2048,)
            or x.dtype != mx.float16 or weight.dtype != mx.float16 or bias.dtype != mx.float32):
        raise ValueError("Unexpected Turbo X2 attention projection.")
    value = residual is None and scale is None
    if not value and (residual is None or scale is None or residual.shape != x.shape
                      or scale.size != 2048 or scale.shape[-1] != 2048
                      or residual.dtype != mx.float32 or scale.dtype != mx.float32):
        raise ValueError("Unexpected Turbo X2 attention residual.")
    return _projection_kernel(value)(
        inputs=[x, weight, bias] + ([] if value else [residual, scale]),
        grid=(32 * 128, 29, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 32, 1797, 64) if value else x.shape],
        output_dtypes=[mx.float16 if value else mx.float32])[0]
