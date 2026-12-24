"""Share X2 projections over overlapping space and time windows.

Inspired by TileShare (Ye et al., arXiv:2610.32233). Each window keeps
its own RoPE coordinates, register rows and attention. Blend the attention
results before the output projection. Preserve the FP16 X2 multiplications.
"""

from dataclasses import dataclass
from functools import cache

import mlx.core as mx
import numpy as np

from .._vendor.fastvideo_mlx import minimax_h3_video_vae as core
from .quantization import linear_fp16
from .turbo_x2 import project_swiglu_rows


@dataclass
class Plan:
    frames: int
    height: int
    width: int
    side: int
    extra: int
    starts: list
    lookup: np.ndarray
    slots: np.ndarray
    weights: np.ndarray

    @property
    def sequence(self):
        return self.frames * self.side**2 + self.extra

    @property
    def count(self):
        return len(self.starts)

    @property
    def patches(self):
        return self.frames * self.height * self.width

    @property
    def unique(self):
        return self.patches + self.count * self.extra


def make_plan(ys, xs, t, side=16, ratio=16, extra=5):
    """Return local->global and global->local with a normalized weighted inverse.

    The reference product blends the top neighbor into the current tile first,
    then the original left tile into this result. At a crossing the fourth tile
    is absent, giving at most three nonzero coefficients for any location.
    Average the pixel ramps over the whole token. Each window retains
    its register and class rows.
    """
    if not (all(start % ratio == 0 for start in list(ys) + list(xs))):
        raise ValueError("Unaligned X2 windows.")
    ys, xs = [[int(s) // ratio for s in starts] for starts in (ys, xs)]
    if not (
        all(
            v and v[0] == 0 and all(0 < b - a <= side for a, b in zip(v, v[1:], strict=False))
            for v in (ys, xs)
        )
    ):
        raise ValueError("Invalid X2 window starts.")
    h, w = ys[-1] + side, xs[-1] + side
    starts = [(r, c) for r in ys for c in xs]
    total = t * h * w
    seq = t * side**2 + extra
    n = len(starts)
    ix = np.arange(total, dtype=np.int32).reshape(t, h, w)
    local = np.stack([ix[:, r : r + side, c : c + side].reshape(-1) for r, c in starts])
    reg = total + np.arange(n * extra, dtype=np.int32).reshape(n, extra)
    local = np.concatenate([local, reg], axis=-1)
    if not (local.shape == (n, seq)):
        raise ValueError("Invalid spatial window map.")
    idx = np.zeros((total + n * extra, 3), dtype=np.int32)
    coeff = np.zeros(idx.shape, dtype=np.float32)

    # The rightmost tile start at or before the location owns the output.
    def ramps(size, starts):
        u = np.arange(size)
        i = np.searchsorted(starts, u, side="right") - 1
        lo = np.take(starts, i)
        d = u - lo
        span = np.where(i > 0, side + np.take(starts, i - 1) - lo, 0)
        fraction = (d + (ratio - 1) / (2 * ratio)) / np.maximum(span, 1)
        earlier = np.where(d < span, 1 - fraction, 0)
        prev = np.where(d < span, d + side - span, d)
        return i, d, prev, earlier

    ri, y, yup, above = [u[:, None] for u in ramps(h, ys)]
    ci, x, xleft, left = [u[None, :] for u in ramps(w, xs)]
    tx = ri * len(xs) + ci
    offset = np.arange(t)[:, None, None] * side**2
    weighs = [(1 - above) * (1 - left), above * (1 - left), left + np.zeros_like(above)]
    sources = [
        tx * seq + y * side + x,
        np.where(above > 0, tx - len(xs), tx) * seq + yup * side + x,
        np.where(left > 0, tx - 1, tx) * seq + y * side + xleft,
    ]
    for i, (v, a) in enumerate(zip(sources, weighs, strict=True)):
        idx[:total, i] = (offset + v).reshape(-1)
        coeff[:total, i] = np.broadcast_to(a, (t, h, w)).reshape(-1)
    idx[total:] = ((np.arange(n)[:, None] + 1) * seq - extra + np.arange(extra)).reshape(-1, 1)
    coeff[total:, 0] = 1
    plan = Plan(t, h, w, side, extra, starts, local, idx, coeff)
    if not ((coeff >= 0).all() and (coeff <= 1).all()):
        raise ValueError("Invalid spatial blend weight.")
    if not (np.allclose(coeff.sum(axis=1), 1, atol=2e-7, rtol=0)):
        raise ValueError("Incomplete spatial blend.")
    if not (idx.min() >= 0 and idx.max() < local.size):
        raise ValueError("X2 spatial lookup exceeds tile bounds.")
    if not (np.all(local.ravel()[idx] == np.arange(plan.unique)[:, None])):
        raise ValueError("X2 spatial inverse mismatch.")
    return plan


@dataclass
class Timeline:
    frames: int
    duration: int
    height: int
    width: int
    side: int
    extra: int
    chunks: int
    lookup: np.ndarray
    slots: np.ndarray
    weights: np.ndarray

    @property
    def sequence(self):
        return self.frames * self.side**2 + self.extra

    @property
    def count(self):
        return self.lookup.shape[0]

    @property
    def patches(self):
        return self.duration * self.height * self.width

    @property
    def unique(self):
        return self.patches + self.count * self.extra


def stitch_plan(p, chunks):
    """Each latent can occur in at most two time windows.

    The 17-frame H3 group emits 1+4+4+4+4 frames. The first two latents
    at each seam have five common displayed frames. At the first position
    the earlier window supplies 100% of the output, and at the second the
    current window supplies (1+2+3+4)/20. The existing spatial plan gives
    the three possible contributors per window.
    """
    if not (p.frames == 7 and p.extra == 5 and 1 <= chunks <= 21):
        raise ValueError("Invalid X2 time windows.")
    duration = chunks * 5 + 2
    area = p.height * p.width
    total = area * duration
    registers = p.count * p.extra
    ids = np.zeros((total + chunks * registers, 6), np.int32)
    weights = np.zeros_like(ids, dtype=np.float32)
    rows = []
    for j in range(chunks):
        offset = j * p.lookup.size
        ix = p.lookup.copy()
        ix[:, : -p.extra] += 5 * j * area
        ix[:, -p.extra :] += total - p.patches + registers * j
        rows.append(ix)
        extras = slice(total + j * registers, total + (j + 1) * registers)
        ids[extras, :3] = p.slots[p.patches :] + offset
        weights[extras, :3] = p.weights[p.patches :]
        for i in range(7):
            slot = 5 * j + i
            src = slice(i * area, (i + 1) * area)
            dst = slice(slot * area, (slot + 1) * area)
            if j > 0 and i < 2:
                w = i * 0.5
                side = slice(3, 6)
            else:
                w = 1.0 if i < 5 or j == chunks - 1 else 1.0 - (i - 5) * 0.5
                side = slice(0, 3)
            ids[dst, side] = p.slots[src] + offset
            weights[dst, side] = p.weights[src] * w
    lookup = np.concatenate(rows)
    plan = Timeline(p.frames, duration, p.height, p.width, p.side, p.extra, chunks, lookup, ids, weights)
    if not (ids.shape == (plan.unique, 6) and plan.count == chunks * p.count):
        raise ValueError("Invalid temporal window map.")
    if not (lookup.shape == (plan.count, plan.sequence) and lookup.dtype == ids.dtype == np.int32):
        raise ValueError("Unexpected shared X2 lookup.")
    if not (
        ids.min() >= 0 and ids.max() < lookup.size and lookup.min() == 0 and lookup.max() == plan.unique - 1
    ):
        raise ValueError("X2 temporal lookup exceeds clip bounds.")
    if not (np.all((weights >= 0) & (weights <= 1))):
        raise ValueError("Invalid temporal blend weight.")
    if not (np.allclose(weights.sum(1), 1, atol=3e-7, rtol=0)):
        raise ValueError("Incomplete temporal blend.")
    positive = weights > 0
    if not (np.all((lookup.ravel()[ids] == np.arange(plan.unique)[:, None]) | ~positive)):
        raise ValueError("X2 temporal inverse mismatch.")
    return plan


def frame_indices(n):
    """Indices of valid raw projected frames after dropping each leading three."""
    if not (1 <= n <= 21):
        raise ValueError("Invalid X2 group count.")
    keep = np.r_[np.arange(3, 20)[None, :] + np.arange(n)[:, None] * 20].reshape(-1)
    return np.r_[keep, np.arange(n * 20 + 3, n * 20 + 8)].astype(np.int32)


GATHER = r"""
#pragma clang fp contract(off)
const uint p=thread_position_in_grid.x;
const uint v=p%16;
const uint r=p/16;
const uint j=r%S;
const uint qidx=r/S;
const uint g=qidx/32;
const uint h=qidx%32;
const uint t=Index[g*S+j];
const uint z=(t*32+h)*16;
float4 a=((const device float4*)Q)[z+v];
float4 b=((const device float4*)K)[z+v];
if (v<12) {
    const uint other=v<6 ? v+6 : v-6;
    const float4 altq=((const device float4*)Q)[z+other];
    const float4 altk=((const device float4*)K)[z+other];
    const float4 c=((const device float4*)Cos)[j*12+v];
    const float4 s=((const device float4*)Sin)[j*12+v];
    const float4 q1=a*c,q2=(v<6 ? -altq : altq)*s;
    const float4 k1=b*c,k2=(v<6 ? -altk : altk)*s;
    a=q1+q2;
    b=k1+k2;
}
((device half4*)Qr)[p]=half4(a);
((device half4*)Kr)[p]=half4(b);
((device half4*)Vr)[p]=half4(((const device float4*)V)[z+v]);
"""
BLEND = r"""
#pragma clang fp contract(off)
const uint p=thread_position_in_grid.x;
const uint r=p/(2048/4);
const uint h=(p/16)%32;
const uint ch=p%16;
float4 v=float4(0);
#pragma clang loop unroll(full)
for (uint i=0;i<6;i++) {
    const float w=Weight[r*6+i];
    if (w>0) {
        const uint id=Index[r*6+i];
        const uint offset=(((id/S)*32+h)*S+id%S)*16+ch;
        v+=w*float4(((const device half4*)X)[offset]);
    }
}
((device half4*)Y)[p]=half4(v);
"""


@cache
def gather_kernel():
    return mx.fast.metal_kernel(
        name="h3_ultrafast_share_expand",
        source=GATHER,
        input_names=["Q", "K", "V", "Index", "Cos", "Sin"],
        output_names=["Qr", "Kr", "Vr"],
        compile_options={"math_mode": "safe"},
    )


@cache
def blend_kernel():
    return mx.fast.metal_kernel(
        name="h3_ultrafast_share_blend",
        source=BLEND,
        input_names=["X", "Index", "Weight"],
        output_names=["Y"],
        compile_options={"math_mode": "safe"},
    )


def blend(p, x, indices, weights):
    if x.shape != (p.count, 32, p.sequence, 64) or x.dtype != mx.float16:
        raise ValueError("Invalid X2 attention output.")
    return blend_kernel()(
        inputs=[x, indices, weights],
        template=[("S", p.sequence)],
        grid=(p.unique * 512, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(p.unique, 2048)],
        output_dtypes=[x.dtype],
    )[0]


def expand(p, q, k, v, idx, c, s):
    if not (all(x.dtype == mx.float32 and x.shape == (p.unique, 32, 64) for x in (q, k, v))):
        raise ValueError("Invalid query, key or value geometry.")
    if not (c.shape == s.shape == (p.sequence, 1, 1, 48)):
        raise ValueError("Unexpected X2 rotation table.")
    return gather_kernel()(
        inputs=[q, k, v, idx, c, s],
        template=[("S", p.sequence)],
        grid=(p.count * p.sequence * 32 * 16, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(p.count, 32, p.sequence, 64)] * 3,
        output_dtypes=[mx.float16] * 3,
    )


def make_positions(va, p):
    grids = [2 * (mx.arange(0.5, l, dtype=mx.float32) / l) - 1 for l in (p.frames, p.side, p.side)]
    coords = mx.stack([a.reshape(-1) for a in mx.meshgrid(*grids, indexing="ij")], axis=-1)
    coords = mx.concatenate([coords, mx.zeros((p.extra, 3), dtype=mx.float32)])
    return core._rotary_cos_sin(coords, rotary_dim=va.rotary_dim, theta=va.config.decoder_rope_theta)


def frame_windows(chunks):
    """Bound the unfolded RGB projection and keep the final five frames once."""
    if not 7 <= chunks <= 21:
        raise ValueError("UltraFast expects 7–21 temporal windows.")
    for base in range(0, chunks, 7):
        count = min(7, chunks - base)
        final = base + count == chunks
        ids = frame_indices(count)
        yield base * 5, count * 5 + 2 * int(final), ids if final else ids[:-5]


def decode_shared(va, z):
    """Decode a single Ref2VA request with the prepared learned X2 model."""
    cfg = va.config
    if (
        z.ndim != 5
        or z.shape[:2] != (1, 24)
        or z.shape[3:] not in ((34, 60), (60, 34))
        or not 37 <= z.shape[2] <= 107
        or (z.shape[2] - 2) % 5
        or (cfg.token_overlap, cfg.tokens_chunk_size, cfg.frame_pre_padding, cfg.frame_overlap)
        != (2, 5, 3, 5)
        or cfg.decoder_num_register_tokens != 4
        or va.dim != 2048
        or va.rotary_dim != 48
        or va.num_heads != 32
        or va.head_dim != 64
        or va.weights["post_quant_conv.weight"].shape[1:4] != (1, 1, 1)
    ):
        raise ValueError("Unsupported UltraFast X2 geometry or model.")
    _, _, duration, h, w = z.shape
    chunks = (duration - 2) // 5
    ys = va._split_tiles(h * 16, 256, 64)[0]
    xs = va._split_tiles(w * 16, 256, 64)[0]
    p = stitch_plan(make_plan(ys, xs, 7), chunks)
    if (p.height, p.width, p.duration, p.count, p.sequence) != (
        h,
        w,
        duration,
        15 * chunks,
        1797,
    ) or p.unique * 8192 >= 2**31:
        raise ValueError("Invalid UltraFast shared decoder plan.")
    c, s = make_positions(va, p)
    ix, ids, weights = [mx.array(u) for u in (p.lookup, p.slots, p.weights)]
    mx.eval(ix, ids, weights, c, s)
    eps = cfg.decoder_norm_eps

    def shared(b, x, ix, ids, weights, c, s):
        norm = core._rms_norm_affine(x, b["norm1.weight"], eps).astype(mx.float16)

        def proj(name):
            y = norm @ b[f"attn.to_{name}.weight"].T
            y = y.astype(mx.float32) + b[f"attn.to_{name}.bias"]
            return y.reshape(p.unique, 32, 64)

        q, k = [core._rms_norm_no_affine(proj(name), eps) for name in ("q", "k")]
        q, k, v = expand(p, q, k, proj("v"), ix, c, s)
        attended = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
        attended = blend(p, attended, ids, weights)
        out = (attended @ b["attn.to_out.0.weight"].T).astype(mx.float32) + b["attn.to_out.0.bias"]
        x = x + out * b["scale1"].reshape(-1)
        ff = core._rms_norm_affine(x, b["norm2.weight"], eps).astype(mx.float16)
        activated = project_swiglu_rows(ff, b["ff.net.0.proj.weight"], b["ff.net.0.proj.bias"])
        if not (b["ff.net.2.weight"].dtype == activated.dtype == mx.float16):
            raise ValueError("Invalid X2 output projection precision.")
        down = (activated @ b["ff.net.2.weight"].T).astype(mx.float32) + b["ff.net.2.bias"]
        return x + down * b["scale2"].reshape(-1)

    def initialize(z):
        w = va.weights
        a = core._causal_conv3d(z, w["post_quant_conv.weight"], w["post_quant_conv.bias"])
        tokens = core._ct(a, 0, 2, 3, 4, 1).reshape(p.patches, -1)
        tokens = va._decoder_linear(tokens, w["decoder.proj_in.weight"], w["decoder.proj_in.bias"])
        registers = mx.concatenate([w["decoder.register_tokens"].reshape(4, 2048), mx.zeros((1, 2048))])
        extra = mx.broadcast_to(registers, (p.count, 5, 2048)).reshape(-1, 2048)
        return mx.concatenate([tokens, extra], axis=0)

    def project(x, t, h, w):
        params = va.weights
        x = core._layer_norm(x, params["decoder.norm_out.weight"], params["decoder.norm_out.bias"], eps=eps)
        values = linear_fp16(x, params["decoder.proj_out.weight"], params["decoder.proj_out.bias"])
        a = values.reshape(1, t, h, w, 12, 4, 16, 16).transpose(0, 4, 1, 5, 2, 6, 3, 7)
        return mx.contiguous(a).reshape(1, 12, t * 4, h * 16, w * 16)

    core_layers = va._decoder_blocks()
    if len(core_layers) != 36:
        raise ValueError("Expected 36 X2 decoder blocks.")
    compiled = mx.compile(shared)
    x = initialize(z)
    for index, block in enumerate(core_layers):
        x = compiled(block, x, ix, ids, weights, c, s)
        if (index + 1) % 3 == 0:
            mx.eval(x)
            if mx.get_peak_memory() > 80 * 1024**3:
                raise RuntimeError("UltraFast X2 exceeded the 80 GiB working limit.")
            if va.observer is not None:
                va.observer.emit({"phase": "video_decode", "block": index + 1, "blocks": 36})
    result = []
    for first, count, keep in frame_windows(chunks):
        raw = project(x[first * h * w : (first + count) * h * w], count, h, w)
        if not bool(mx.all(mx.isfinite(raw)).item()):
            raise ValueError("Nonfinite UltraFast decoder values.")
        pixels = mx.take(raw, mx.array(keep), axis=2)
        mx.eval(pixels)
        result.append(pixels)
        del raw
    merged = core._concat_video_chunks(result) if len(result) > 1 else result[0]
    if merged.shape != (1, 12, 17 * chunks + 5, h * 16, w * 16):
        raise ValueError("UltraFast X2 output length changed.")
    if va.observer is not None:
        for _ in range(p.count):
            va.observer.tile()
    return merged, dict(
        name="learned_x2_fp16_shared",
        blocks=len(core_layers),
        windows=p.count,
        unique_rows=p.unique,
        expanded_rows=p.count * p.sequence,
    )
