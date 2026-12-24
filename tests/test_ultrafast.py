"""Check time selection, shared decoding and draft-only arithmetic without model files."""

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.hardware


def test_centered_gate_basis_recovers_four_trajectories():
    from h3_apple.runtime.ultrafast_sampling import basis

    src = np.random.default_rng(7).normal(size=(4, 5, 8, 2, 32)).astype(np.float32)
    for data in (src, np.ones_like(src), np.repeat(src[::2], 2, axis=0)):
        coeffs, axes, error = basis(data)
        assert error < 1e-5
        assert axes.shape == (8, 5, 3, 2, 32)
        estimate = np.einsum("tk,lckpw->tclpw", coeffs, axes)
        np.testing.assert_allclose(estimate, data - data.mean(axis=0), atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        basis(src[:3])
    src.flat[-1] = np.nan
    with pytest.raises(ValueError):
        basis(src)


@pytest.mark.parametrize("count", range(1, 10))
def test_compact_references_keep_each_input_and_every_target_row(count):
    from h3_apple.runtime.ultrafast_sampling import compact_references
    from h3_apple.runtime.ref2va import build_ref2va_layout, ReferenceGeometry

    refs = [ReferenceGeometry("image", 1, 10 + 2 * i, 24) for i in range(count)]
    original = build_ref2va_layout([1, 0, 1, 0, 1], refs, 37, 34, 60, 43)
    n = original.num_condition_video_rows
    data = np.arange(n * 96, dtype=np.float32).reshape(n, 96)
    selected, rows, info = compact_references(original, data)
    before = sum(original.reference_prefix_segments)
    after = sum(selected.reference_prefix_segments)
    assert info["reference_percent"] == max(25, (100 + count - 1) // count)
    assert len(info["kept_prefix"]) == count + 2
    assert info["kept_prefix"][0] == 5 and info["kept_prefix"][-1] == 86
    assert np.all(np.diff(rows[:, 0]) > 0)
    assert len(rows) == selected.num_condition_video_rows
    assert sum(info["kept_prefix"][1:-1]) == len(rows)
    assert all(v > 0 for v in info["kept_prefix"])
    assert (len(rows) == n) == (count == 1)
    np.testing.assert_array_equal(original.position_ids[before:], selected.position_ids[after:])
    np.testing.assert_array_equal(
        original.position_ids[original.audio_indices], selected.position_ids[selected.audio_indices]
    )
    np.testing.assert_array_equal(
        original.position_ids[original.text_indices], selected.position_ids[selected.text_indices]
    )


@pytest.mark.parametrize("groups", range(7, 22))
def test_each_padded_duration_preserves_group_starts_and_ends(groups):
    from h3_apple.runtime.ultrafast_sampling import mapping, static_links
    from h3_apple.runtime.ultrafast_x2 import frame_windows, frame_indices

    t = 5 * groups + 2
    area = 3 * 5
    for phase in range(4):
        take, links, weights = mapping((t, 3, 5), phase)
        assert np.all(np.isin(np.r_[np.arange(0, t, 5), t - 1], take))
        assert len(take) < t and np.all(np.diff(take) > 0)
        if groups == 7:
            assert len(take) == 16
        np.testing.assert_array_equal(links[take, 0], np.arange(len(take)))
        expanded, fraction = static_links((t, 3, 5), links, weights)
        for j in (1, 2):
            np.testing.assert_array_equal(expanded[:, j] % area, np.arange(t * area) % area)
        assert np.all((0 <= fraction) & (fraction <= 1))
    windows = list(frame_windows(groups))
    keep = np.concatenate([4 * start + ids for start, _, ids in windows])
    np.testing.assert_array_equal(keep, frame_indices(groups))
    assert keep.size == 17 * groups + 5
    assert keep[-1] == 4 * t - 1 and np.all(np.diff(keep) > 0)
    assert sum(n for _, n, _ in windows) == t
    assert all(ids.min() >= 0 and ids.max() < 4 * length for _, length, ids in windows)


@pytest.mark.parametrize("height,width", [(34, 60), (60, 34)])
def test_shared_decoder_inverse_and_registers_for_every_duration(height, width):
    from h3_apple.runtime.ultrafast_x2 import make_plan, stitch_plan
    from h3_apple._vendor.fastvideo_mlx.minimax_h3_video_vae import MLXMiniMaxH3VideoVAE

    mock = SimpleNamespace(spatial_compression_ratio=16)

    def starts(n):
        return MLXMiniMaxH3VideoVAE._split_tiles(mock, 16 * n, 256, 64)[0]

    p = make_plan(starts(height), starts(width), 7)
    for chunks in range(7, 22):
        plan = stitch_plan(p, chunks)
        assert plan.count == 15 * chunks and plan.sequence == 1797
        assert plan.unique == (5 * chunks + 2) * 2040 + 75 * chunks
        assert plan.unique * 8192 < 2**31 and plan.count * plan.sequence * 2048 < 2**31
        assert np.allclose(plan.weights.sum(1), 1, atol=3e-7, rtol=0)
        assert np.all(plan.weights[plan.patches :, 0] == 1)
        assert len(np.unique(plan.lookup[:, -5:])) == 75 * chunks
        if chunks == 7:
            assert plan.unique == 76005 and plan.lookup.size == 188685
    with pytest.raises(ValueError):
        stitch_plan(p, 22)
    with pytest.raises(ValueError):
        make_plan([0, 1], starts(width), 7)


@pytest.mark.parametrize("length,width", [(9, 128), (65, 5376), (287, 14336)])
def test_signed_projection_handles_partial_tiles_and_zero_rows(length, width):
    from h3_apple.runtime.ultrafast_linear import SignedProjection

    layer = SignedProjection()
    rng = np.random.default_rng(31)
    x = rng.normal(size=(length, width)).astype(np.float32)
    x[0] = 0
    w = rng.normal(size=(128, width)).astype(np.float32)
    packed = layer.pack(mx.array(x).astype(mx.bfloat16))
    prepared = layer.pack(mx.array(w).astype(mx.bfloat16))
    result = layer.project_packed(packed, prepared).astype(mx.float32)
    a, s = (np.array(v) for v in packed)
    b, t = (np.array(v) for v in prepared)
    assert np.all(a[0] == 0) and np.isfinite(s).all()
    dots = (a.astype(np.int32) @ b.astype(np.int32).T).astype(np.float32)
    expected = mx.array(dots * (s * t.T)).astype(mx.bfloat16).astype(mx.float32)
    np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))
    assert layer.pack_calls == 2 and layer.calls == 1
    with pytest.raises(ValueError):
        layer.pack(mx.array(x))


def test_ultrafast_query_embedding_and_draft_attention():
    from h3_apple.runtime.ultrafast_linear import text_linear, text_attention

    rng = np.random.default_rng(9)
    x = mx.array(rng.normal(size=(131, 128)).astype(np.float32))
    w = mx.array(rng.normal(size=(256, 128)).astype(np.float32)).astype(mx.bfloat16)
    got = text_linear(x, w)
    expected = x.astype(mx.float16).astype(mx.float32) @ w.astype(mx.float16).astype(mx.float32).T
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError):
        text_linear(x, w[:99])
    q = x.reshape(131, 1, 128)
    out = text_attention(q, q, q)
    assert out.shape == q.shape and out.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(out[0]), np.asarray(q[0]), atol=0.003, rtol=0.001)


def test_time_restore_keeps_prefix_and_interpolates_deltas():
    from h3_apple.runtime.ultrafast_sampling import mapping, static_links, restore

    ids, coords, mix = mapping((37, 1, 1), 0)
    link, weights = static_links((37, 1, 1), coords, mix)
    prefix = 7
    base = mx.broadcast_to(mx.arange(37 + prefix)[:, None], (37 + prefix, 5376)).astype(mx.bfloat16)
    take = mx.array(np.r_[np.arange(prefix), prefix + ids], mx.int32)
    sub = base[take]
    updated = sub + 3
    got = restore(base, sub, updated, prefix, mx.array(link), mx.array(weights))
    assert bool(mx.array_equal(got, base + 3))
    raw = restore(base, sub, updated, prefix, mx.array(link), mx.array(weights), False)
    assert bool(mx.array_equal(raw[take], updated))
