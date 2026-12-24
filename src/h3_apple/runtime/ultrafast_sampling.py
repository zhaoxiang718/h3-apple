# SPDX-License-Identifier: Apache-2.0
"""Approximate the two middle H3 steps using first-pass residuals and gates.

Adaptation of the LiteCa gate basis for Ref2VA. See THIRD_PARTY_NOTICES.
One observation, three centered directions, fixed coefficients. No fitted
slope or cross-request cache. The solver continues to update both modalities.
"""

from dataclasses import replace
from functools import cache
import hashlib

import numpy as np
import mlx.core as mx
from .._vendor.fastvideo_mlx.minimax_h3_vsa import build_h3_tile_geometry


def _centers(h, w, percent):
    """Keep one point near each cell center, then fill to the target count."""
    if min(h, w) <= 0 or not 1 <= percent <= 100:
        raise ValueError("Invalid reference coverage.")
    total = (h * w * percent + 99) // 100
    if total == h * w:
        return np.arange(h * w)
    th = min(h, total, max(1, round(np.sqrt(total * h / w))))
    tw = min(w, max(1, total // th))
    y, x = np.indices((h, w))
    yy = y * th // h
    xx = x * tw // w
    cell = (yy * tw + xx).ravel()
    dist = (((y + 0.5) * th / h - (yy + 0.5)) ** 2 + ((x + 0.5) * tw / w - (xx + 0.5)) ** 2).ravel()
    priority = -0.045 * dist
    order = np.argsort(-priority, kind="stable")
    first = order[np.unique(cell[order], return_index=True)[1]]
    if not (len(first) == th * tw <= total):
        raise ValueError("Unexpected reference cell count.")
    keep = np.zeros(h * w, dtype=bool)
    keep[first] = True
    fill = order[~keep[order]][: total - len(first)]
    keep[fill] = True
    ids = np.flatnonzero(keep)
    if not (len(ids) == total and np.unique(cell[ids]).size == th * tw):
        raise ValueError("Incomplete spatial reference selection.")
    return ids


def compact_references(layout, condition_rows):
    """Select only reference VAE rows. Preserve every language and audio row."""
    t, *counts, a = layout.reference_prefix_segments
    n = layout.num_condition_video_rows
    before = t + n + a
    if (
        not 1 <= len(counts) <= 9
        or sum(counts) != n
        or len(condition_rows) != n
        or layout.num_condition_audio_rows
        or len(layout.text_indices) != t
        or not np.array_equal(layout.text_indices, np.arange(t))
        or not np.array_equal(layout.video_indices[:n], np.arange(t, t + n))
        or not np.array_equal(layout.audio_indices, np.arange(t + n, before))
        or not np.array_equal(layout.video_indices[n:], np.arange(before, layout.sequence_length))
    ):
        raise ValueError("Unexpected UltraFast reference layout.")
    percent = max(25, (100 + len(counts) - 1) // len(counts))
    selected = []
    cursor = 0
    for count in counts:
        coords = layout.position_ids[t + cursor : t + cursor + count, 1:]
        h, w = (len(np.unique(col)) for col in coords.T)
        if (
            h * w != count
            or not np.all(coords[:, 0].reshape(h, w) == coords[:, 0].reshape(h, w)[:, :1])
            or not np.all(coords[:, 1].reshape(h, w) == coords[:, 1].reshape(h, w)[:1, :])
        ):
            raise ValueError("Expected ordered rectangular reference patches.")
        selected.append(cursor + _centers(h, w, percent))
        cursor += count
    rows = np.concatenate(selected)
    ids = np.r_[np.arange(t), t + rows, np.arange(t + n, layout.sequence_length)]
    end = t + len(rows)
    cut = end + a
    segments = (t, *[len(group) for group in selected], a)
    result = replace(
        layout,
        sequence_length=len(ids),
        position_ids=layout.position_ids[ids],
        token_tags=layout.token_tags[ids],
        video_indices=np.r_[np.arange(t, end), np.arange(cut, len(ids))],
        audio_indices=np.arange(end, cut),
        text_indices=np.arange(t),
        num_condition_video_rows=len(rows),
        reference_prefix_segments=segments,
    )
    if not np.all(np.diff(ids) > 0) or not np.array_equal(
        result.position_ids[cut:], layout.position_ids[before:]
    ):
        raise ValueError("Reference selection altered the generated layout.")
    info = dict(
        kept_prefix=list(segments),
        reference_percent=percent,
        positions_sha256=hashlib.sha256(ids[:end].astype("<i8").tobytes()).hexdigest(),
    )
    return result, condition_rows[rows], info


def basis(tables):
    """Four steps -> at most three centered gate directions.
    Inputs [four timesteps, row classes, blocks, two projections, width].
    """
    data = np.asarray(tables, dtype=np.float32)
    if data.ndim != 5 or data.shape[0] != 4 or data.shape[3] != 2 or not np.isfinite(data).all():
        raise ValueError("Expected four finite trajectories")
    flat = (data - data.mean(axis=0, keepdims=True)).reshape(4, -1).astype(np.float64)
    gram = flat @ flat.T
    vals, vec = np.linalg.eigh(gram)
    s = np.sqrt(np.maximum(vals[::-1][:3], 0))
    left = vec[:, ::-1][:, :3]
    live = s > max(float(s[0]) * 1.0e-8, 1.0e-12)
    right = (left.T @ flat) / np.where(live, s, np.inf)[:, None]
    err = float(np.max(np.abs((left * s) @ right - flat)))
    if err > max(1.0e-5, float(np.max(np.abs(flat))) * 2.0e-6):
        raise ValueError("Gate decomposition failed")
    axes = np.ascontiguousarray(right.reshape(3, *data.shape[1:]).transpose(2, 1, 0, 3, 4), np.float32)
    return (left * s).astype(np.float32), axes, err


def trajectory(dit, layout, schedule):
    """Rows with identical AdaLN+tag histories share vector coefficients."""
    cache = dit._adaln_cache
    rows = np.stack([cache.positions(t)[inv] * 3 + layout.token_tags for t, inv in schedule])
    if rows.shape != (4, layout.sequence_length):
        raise ValueError("Schedule/rows disagree")
    distinct, inv = np.unique(rows.T, axis=0, return_inverse=True)
    index = np.ascontiguousarray(inv.reshape(-1), np.int32)
    if not np.array_equal(distinct[index].T, rows):
        raise ValueError("Invalid gate class lookup.")
    if np.any((distinct % 3) != distinct[:, :1] % 3):
        raise ValueError("Cannot change row type")
    return distinct.T.astype(np.int32), index


# One vectorized pass over two pre-gate features per layer. At every product
# and addition preserve BF16 rounding, as in a native packed accumulator.
ACC = r"""
#pragma clang fp contract(off)
const uint p=thread_position_in_grid.x;
const uint i=p/S;
const uint col=p%S;
const uint row=idx[i]*S+col;
const uint g=classid[i]*6*S+col;
const bfloat4 att=((const device bfloat4*)A)[p];
const bfloat4 ffn=((const device bfloat4*)F)[p];
const bfloat4 base=((const device bfloat4*)R)[p];
const bfloat4 ar=att*((const device bfloat4*)G1)[row];
const bfloat4 fr=ffn*((const device bfloat4*)G2)[row];
((device bfloat4*)Y)[p]=(base+ar)+fr;
#pragma clang loop unroll(full)
for (uint d=0;d<3;d++) {
   const bfloat4 w1=((const device bfloat4*)W)[g+(2*d)*S];
   const bfloat4 w2=((const device bfloat4*)W)[g+(2*d+1)*S];
   const bfloat4 u=att*w1;
   const bfloat4 v=ffn*w2;
   const uint k=d*N+p;
   const bfloat4 history=((const device bfloat4*)H)[k];
   ((device bfloat4*)Z)[k]=(history+u)+v;
}
"""


@cache
def kernel():
    return mx.fast.metal_kernel(
        name="h3_ultrafast_accumulate",
        input_names=["R", "H", "A", "F", "W", "G1", "G2", "idx", "classid"],
        output_names=["Y", "Z"],
        source=ACC,
        compile_options={"math_mode": "safe"},
    )


def accumulate(base, banks, a, f, directions, g1, g2, indices, classes):
    n, k = base.shape
    if not (
        a.shape == f.shape == (n, k) and banks.shape == (3, n, k) and k % 4 == 0 and 0 < 3 * n * k < 2**31
    ):
        raise ValueError("Invalid UltraFast feature bank geometry.")
    if not (g1.shape == g2.shape and g1.shape[-1] == k):
        raise ValueError("Inconsistent modulation gates.")
    if not (directions.shape[1:] == (3, 2, k)):
        raise ValueError("Invalid gate direction tensor.")
    if not (indices.shape == classes.shape == (n,)):
        raise ValueError("Gate row count changed.")
    if not (all(x.dtype == mx.bfloat16 for x in (base, banks, a, f, directions, g1, g2))):
        raise ValueError("Expected BF16 gate tensors.")
    if not (indices.dtype == classes.dtype == mx.int32):
        raise ValueError("Expected int32 gate indices.")
    return kernel()(
        inputs=[base, banks, a, f, directions, g1, g2, indices, classes],
        template=[("S", k // 4), ("N", n * k // 4)],
        grid=(n * k // 4, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[base.shape, banks.shape],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )


def mapping(shape, phase):
    t, h, w = shape
    if not 37 <= t <= 107 or (t - 2) % 5 or min(h, w) <= 0 or phase not in range(4):
        raise ValueError("Invalid UltraFast time grid.")
    frame = np.arange(t)
    clock = np.cumsum(np.resize([1, 4, 4, 4, 4], t)) - np.resize([1, 4, 4, 4, 4], t)
    kind = (frame % 5 == 0).astype(int)
    chosen = (frame % 4) == phase
    chosen[0] = chosen[-1] = True
    chosen[::5] = True
    active = frame[chosen]
    reverse = np.full(t, -1, np.int32)
    reverse[active] = np.arange(len(active))
    coords = np.zeros((t, 3), np.int32)
    alpha = np.zeros(t, np.float32)
    for k in frame:
        candidates = active[kind[active] == kind[k]]
        j = np.searchsorted(candidates, k)
        lo = candidates[max(0, j - 1)]
        hi = candidates[min(j, len(candidates) - 1)]
        if chosen[k]:
            lo = hi = k
        if hi > lo:
            alpha[k] = (clock[k] - clock[lo]) / (clock[hi] - clock[lo])
        coords[k] = [reverse[k], reverse[lo], reverse[hi]]
    if not (0 <= alpha.min() and alpha.max() <= 1):
        raise ValueError("Invalid time interpolation fraction.")
    if not (np.all(coords[:, 1:] >= 0)):
        raise ValueError("Missing time neighbors.")
    if not (np.array_equal(kind[active[coords[:, 1:]]], np.tile(kind[:, None], (1, 2)))):
        raise ValueError("Time neighbors cross incompatible frame types.")
    if not (np.array_equal(coords[active], np.tile(np.arange(len(active))[:, None], (1, 3)))):
        raise ValueError("Retained positions changed.")
    return active.astype(np.int32), coords, alpha


def static_links(shape, coords, alpha):
    t, h, w = shape
    n = h * w
    raw = coords[:, None, :] * n + np.arange(n)[None, :, None]
    return np.ascontiguousarray(np.maximum(raw, -1).reshape(t * n, 3), np.int32), np.repeat(alpha, n)


RESTORE = r"""
#pragma clang fp contract(off)
const uint i=thread_position_in_grid.x;
if(i>=SIZE)return;
const uint row=i/VEC,c=i%VEC;
const device bfloat4* small=(const device bfloat4*)Stage;
const device bfloat4* before=(const device bfloat4*)Old;
const device bfloat4* base=(const device bfloat4*)Base;
device bfloat4* out=(device bfloat4*)Result;
if(row<P){out[i]=small[i];return;}
const uint r=row-P;
const int direct=Link[r*3];
if(direct>=0){out[i]=small[(P+direct)*VEC+c];return;}
const uint left=(P+Link[r*3+1])*VEC+c,right=(P+Link[r*3+2])*VEC+c;
const float f=Fraction[r];
float4 a=float4(small[left]),b=float4(small[right]);
float4 v=float4(0.f);
if constexpr(DELTA){
    a-=float4(base[left]);b-=float4(base[right]);
    v=float4(before[i]);
}
out[i]=bfloat4(v+((1.f-f)*a+f*b));
"""


@cache
def _restore_kernel():
    return mx.fast.metal_kernel(
        name="h3_ultrafast_restore",
        source=RESTORE,
        input_names=["Old", "Base", "Stage", "Link", "Fraction"],
        output_names=["Result"],
        compile_options={"math_mode": "safe"},
    )


def restore(x, sub, y, p, link, f, delta=True):
    rows, d = x.shape
    if not (y.shape == sub.shape and y.dtype == sub.dtype == x.dtype == mx.bfloat16 and d == 5376):
        raise ValueError("Mismatched temporal residuals.")
    if not (link.shape == (rows - p, 3) and f.shape == (rows - p,)):
        raise ValueError("Inconsistent temporal interpolation table.")
    if not (link.dtype == mx.int32 and f.dtype == mx.float32):
        raise ValueError("Unexpected interpolation table precision.")
    n = x.size // 4
    return _restore_kernel()(
        inputs=[x, sub, y, link, f],
        template=[("P", p), ("VEC", d // 4), ("DELTA", delta), ("SIZE", n)],
        grid=(((n + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


class Forecast:
    """Per-call state for two actual passes separated by two estimates."""

    def __init__(self, dit, layout, schedule):
        self.step = -1
        self.taps = 0
        self.reduced = 0
        self.history = None
        self.temporal = {}
        self.frame_counts = []
        distinct, classes = trajectory(dit, layout, schedule)
        tables = dit._adaln_cache.block_tables
        if len(tables) != 50:
            raise ValueError("Expected 50 H3 transformer layers.")
        gates = mx.stack([mx.stack([b[2], b[5]]) for b in tables])
        current = mx.take(gates, mx.array(distinct), axis=2).transpose(2, 3, 0, 1, 4)
        self.coordinates, axes, self.error = basis(np.asarray(current.astype(mx.float32)))
        self.axes = mx.array(axes).astype(mx.bfloat16)
        self.classes = mx.array(classes)
        self.ids = distinct[:, classes]
        mx.eval(self.axes, self.classes)

    def begin(self, step, x, indices):
        if (
            step != self.step + 1
            or not 0 <= step < 4
            or x.dtype != mx.bfloat16
            or x.shape != (self.ids.shape[1], 5376)
        ):
            raise ValueError("Unexpected UltraFast transformer state.")
        self.step = step
        if not np.array_equal(self.ids[step], np.asarray(indices)):
            raise ValueError("UltraFast gate indices drifted.")
        if step == 0:
            self.history = (mx.zeros_like(x), mx.zeros((3, *x.shape), x.dtype))
        if step in (0, 3):
            return x, False
        if self.taps != 50 or self.history is None:
            raise ValueError("Missing first-pass features.")
        residual, components = self.history
        estimate = residual.astype(mx.float32)
        for axis in range(3):
            offset = float(self.coordinates[step, axis] - self.coordinates[0, axis])
            estimate = estimate + components[axis].astype(mx.float32) * offset
        result = x + estimate.astype(x.dtype)
        if not bool(mx.all(mx.isfinite(result)).item()):
            raise ValueError("Nonfinite UltraFast forecast.")
        if step == 2:
            self.history = self.axes = self.classes = None
        return result, True

    def _route(self, g, phase):
        if phase not in self.temporal:
            t, h, w = g.dit_seq_shape
            keep, coords, fraction = mapping((t, h, w), phase)
            links, alpha = static_links((t, h, w), coords, fraction)
            small = build_h3_tile_geometry(tuple(g.prefix_segments), (len(keep), h, w), 64)
            prefix = g.prefix_length
            ids = np.r_[
                np.arange(prefix), prefix + (keep[:, None] * (h * w) + np.arange(h * w)).ravel()
            ].astype(np.int32)
            if (
                len(ids) != small.total_seq_length
                or not np.all(np.diff(ids) > 0)
                or ids[-1] != prefix + t * h * w - 1
                or links.max() >= len(keep) * h * w
            ):
                raise ValueError("Invalid UltraFast time selection.")
            self.temporal[phase] = (small, mx.array(ids), mx.array(links), mx.array(alpha))
            self.frame_counts.append(len(keep))
        return self.temporal[phase]

    def first_block(self, call, layer, weights, x, tables, index, cos, sin, **kw):
        """Only middle layers of the first pass interpolate missing time positions."""
        if self.step != 0 or layer != self.taps:
            raise ValueError("Unexpected UltraFast layer order.")
        ops = kw["turbo_ops"]
        small = 4 <= layer < 46
        g = kw["vsa_geometry"]
        prefix = g.prefix_length
        if small:
            geometry, take, links, alpha = self._route(g, (layer - 4) % 4)
            kw["vsa_geometry"] = geometry
            block_input = x[take]
            block_index = index[take]
            cos, sin = cos[take], sin[take]
            self.reduced += 1
        else:
            block_input, block_index = x, index

        def capture(attn, ff, g1, g2, indices):
            if self.taps != layer or indices.shape != block_index.shape:
                raise ValueError("Unexpected UltraFast gate capture.")
            if small:
                attn = restore(x, block_input, attn, prefix, links, alpha, False)
                ff = restore(x, block_input, ff, prefix, links, alpha, False)
            self.history = accumulate(
                *self.history, attn, ff, self.axes[layer], g1, g2, index, self.classes
            )
            self.taps += 1

        ops.capture = capture
        try:
            out = call(weights, block_input, tables, block_index, cos, sin, **kw)
        finally:
            ops.capture = None
        if self.taps != layer + 1:
            raise ValueError("Incomplete UltraFast gate capture.")
        if small:
            out = restore(x, block_input, out, prefix, links, alpha)
        mx.eval(out, *self.history)
        if layer == 49:
            self.temporal.clear()
        return out

    def report(self):
        if self.step != 3 or self.taps != 50 or self.reduced != 42 or self.history is not None:
            raise ValueError("Incomplete UltraFast forecast.")
        return dict(
            solver_updates=4,
            transformer_passes=[1, 4],
            forecast_updates=[2, 3],
            transformer_blocks=100,
            reduced_layers=42,
            first_pass_time_counts=self.frame_counts,
            gate_rank=3,
            gate_basis_max_error=self.error,
        )
