"""Bound the intermediate attention matrices in H3's FP32 Qwen encoder.

The two softmax reductions follow MLX 0.32.0 softmax_single_row and
softmax_looped (copyright Apple Inc., MIT, see metal/p085_MLX_LICENSE.txt).
Fuse the scale and causal mask, keeping the reduction chosen for the *full*
sequence even when the current query block needs fewer columns.
"""

from functools import cache

import mlx.core as mx


# One matrix per KV head. Each consecutive group of eight query rows is
# one token. The mask includes the current token. Dimensions are passed at
# runtime to avoid compiling a new Metal program for each prompt length.
_COMMON = r"""
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint width = Shape[0];
const uint rows = Shape[1];
const uint first = Shape[2];
const uint groups = Shape[3];
const uint bound = first + (row % rows) / 8;
const uint base = row * width;
"""

_SHORT = r"""
threadgroup float scratch[32];
float4 logits;
float peak = -INFINITY;
#pragma clang loop unroll(full)
for (uint j = 0; j < 4; ++j) {
    const uint i = tid * 4 + j;
    const float x = i <= bound && i < width ? X[base + i] * Scale[0] : -INFINITY;
    logits[j] = x;
    peak = max(peak, x);
}
const float partial = simd_max(peak);
if (lane == 0) scratch[sg] = partial;
threadgroup_barrier(mem_flags::mem_threadgroup);
peak = simd_max(lane < groups ? scratch[lane] : -INFINITY);
threadgroup_barrier(mem_flags::mem_threadgroup);
float normalizer = 0;
#pragma clang loop unroll(full)
for (uint j = 0; j < 4; ++j) {
    const float e = metal::fast::exp(logits[j] - peak);
    logits[j] = e;
    normalizer += e;
}
const float sum = simd_sum(normalizer);
if (lane == 0) scratch[sg] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = 1.0f / simd_sum(lane < groups ? scratch[lane] : 0.0f);
#pragma clang loop unroll(full)
for (uint j = 0; j < 4; ++j) {
    const uint i = tid * 4 + j;
    if (i < width) Y[base + i] = logits[j] * inv;
}
"""

# The looped path covers exactly two strips of up to 4096 keys each. A
# missing strip contains only masked entries. Keep the finite initial max
# so lanes that never see a key do not evaluate minus infinity minus itself.
_LONG = r"""
threadgroup float maxima[32], totals[32];
float peak = -3.402823466e38f;
float acc = 0.0f;
float4 logits[2];
#pragma clang loop unroll(full)
for (ushort j = 0; j < 2; ++j) {
    const float previous = peak;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
        const uint col = tid * 4 + j * 4096 + i;
        const float x = col <= bound && col < width ? X[base + col] * Scale[0] : -INFINITY;
        logits[j][i] = x;
        peak = max(peak, x);
    }
    acc *= metal::fast::exp(previous - peak);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) acc += metal::fast::exp(logits[j][i] - peak);
}
const float group_peak = simd_max(peak);
const float group_sum = simd_sum(acc * metal::fast::exp(peak - group_peak));
if (lane == 0) maxima[sg] = group_peak;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float local_peak = simd_max(maxima[lane]);
if (lane == 0) totals[sg] = group_sum * metal::fast::exp(group_peak - local_peak);
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = 1.0f / simd_sum(totals[lane]);
#pragma clang loop unroll(full)
for (ushort j = 0; j < 2; ++j) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
        const uint col = tid * 4 + j * 4096 + i;
        if (col < width) Y[base + col] = metal::fast::exp(logits[j][i] - local_peak) * inv;
    }
}
"""


@cache
def _kernel(looped):
    return mx.fast.metal_kernel(
        name="h3_turbo_text_" + ("looped" if looped else "short"),
        input_names=["X", "Scale", "Shape"], output_names=["Y"],
        source=_COMMON + (_LONG if looped else _SHORT),
        compile_options={"math_mode": "safe"})


def _softmax(scores, first, length, scale):
    heads, rows, width = scores.shape
    looped = length > 4096
    groups = 32 if looped else (width + 127) // 128
    shape = mx.array([width, rows, first, groups], dtype=mx.uint32)
    return _kernel(looped)(
        inputs=[scores, scale, shape], grid=(heads * rows * groups * 32, 1, 1),
        threadgroup=(groups * 32, 1, 1), output_shapes=[scores.shape],
        output_dtypes=[mx.float32])[0]


def causal_attention(query, key, value):
    """Return token-major attention or defer unsupported shapes to the original path."""
    length = query.shape[0]
    if (not 256 <= length <= 8192 or query.shape != (length, 64, 128)
            or key.shape != (length, 8, 128) or value.shape != key.shape
            or not query.dtype == key.dtype == value.dtype == mx.float32):
        return None
    scale = mx.array([128 ** -0.5], dtype=mx.float32)
    pieces = []
    for start in range(0, length, 256):
        end = min(length, start + 256)
        count = end - start
        # Every query in this block can only see keys before end.
        q = query[start:end].reshape(count, 8, 8, 128)
        q = q.transpose(1, 0, 2, 3).reshape(8, count * 8, 128)
        probs = _softmax(q @ key[:end].transpose(1, 2, 0), start, length, scale)
        y = probs @ value[:end].transpose(1, 0, 2)
        pieces.append(y.reshape(8, count, 8, 128).transpose(1, 0, 2, 3).reshape(count, 64, 128))
    return mx.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
