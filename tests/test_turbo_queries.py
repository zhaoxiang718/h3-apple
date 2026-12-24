"""Check Turbo's compact query dispatch against full 64-row sparse attention."""
from types import SimpleNamespace

import numpy as np
import pytest

from h3_apple.runtime.qk_smooth import compact_query_groups


@pytest.mark.parametrize("lengths", [
    [1], [16, 16, 16], [64] * 4, [64, 17, 8, 4, 1, 33, 63, 48, 49],
    list(range(1, 65)),
])
def test_compact_groups_preserve_every_real_query_once(lengths):
    groups = compact_query_groups(lengths)
    assert groups.dtype == np.int32
    assert groups.size % 4 == 0
    valid = [4*i+k for i, size in enumerate(lengths) for k in range(4) if 16*k < size]
    assert groups.tolist() == valid + [4*len(lengths)] * (-len(valid) % 4)


@pytest.mark.parametrize("shape", [(37, 17, 30), (37, 30, 17)])
def test_fast_544_geometry_skips_408_empty_groups_per_head(shape):
    from h3_apple._vendor.fastvideo_mlx.minimax_h3_vsa import build_h3_tile_geometry
    g = build_h3_tile_geometry((119, 65, 512), shape)
    lengths = g.variable_block_sizes[g.num_prefix_tiles:]
    assert len(lengths) == 400 and sum(lengths) == 18_870
    assert compact_query_groups(lengths).size == 1192


@pytest.mark.parametrize("bad", [[], [0], [65], [[16, 32]], [1.5, 2.5], [True], [-1]])
def test_compact_groups_reject_invalid_tile_sizes(bad):
    with pytest.raises(ValueError, match="length"):
        compact_query_groups(bad)


@pytest.mark.hardware
def test_mixed_query_routes_match_full_dispatch_including_padding():
    mx = pytest.importorskip("mlx.core")
    from h3_apple.runtime.qk_smooth import SmoothQKSparse
    baseline, turbo = SmoothQKSparse(), SmoothQKSparse(turbo=True)
    rng = np.random.default_rng(304)
    for lengths in ([1], [1, 15, 7, 16], [64, 31, 7, 52], [64, 64, 64, 64],
                    [19, 48, 49, 33, 32], [2, 17, 33, 62, 63, 15, 5, 2, 1]):
        sizes = np.array([17, 64, *lengths], np.int32)
        heads, video, total = 3, len(lengths), sizes.size
        g = SimpleNamespace(tile_elems=64, num_prefix_tiles=2, num_video_tiles=video,
                            padded_length=total*64, variable_block_sizes=sizes)
        # Nonzero padding and variable route lengths exercise the tail
        # sentinel and threadgroups whose SIMD groups follow different keys.
        q, k, v = [mx.array(rng.normal(size=(g.padded_length, heads, 128)).astype(np.float32),
                           mx.bfloat16) for _ in range(3)]
        idx = np.empty((heads, video, total), np.int32)
        counts = np.empty((heads, video), np.int32)
        for h in range(heads):
            for t in range(video):
                idx[h, t] = rng.permutation(total)
                counts[h, t] = 1 + (h + 3*t) % total
                idx[h, t, counts[h, t]:] = -99
        args = q, k, v, mx.array(idx), mx.array(counts), g, 128**-0.5
        expected = baseline(*args)
        for _ in range(2):
            actual = turbo(*args)
            assert bool(mx.array_equal(actual, expected))
        if video == 1:
            pack = baseline.pack(*args[:-1])
            ref = baseline.run_packed(*pack, *args[3:], debug=True)
            out = turbo.run_packed(*pack, *args[3:], debug=True)
            for a, b in zip(out, ref, strict=True):
                assert bool(mx.array_equal(a, b))
