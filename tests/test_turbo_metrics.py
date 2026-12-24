"""Variance of displayed pixels, including very low-contrast videos."""

import math
import os

import numpy as np
import pytest

from h3_apple.runtime import turbo_metrics as metrics


@pytest.mark.parametrize("shape", [(1, 1, 1, 3), (7, 13, 19, 3), (16, 8, 4, 3)])
@pytest.mark.parametrize("value", [None, 0, 1, 127, 255])
def test_rgb_variance(shape, value, monkeypatch):
    rng = np.random.default_rng(2401)
    x = rng.integers(256, size=shape, dtype=np.uint8) if value is None else np.full(shape, value, np.uint8)
    saved = x.copy()
    x.flags.writeable = False
    for block in (1 << 20, 137, 256):
        monkeypatch.setattr(metrics, "_BLOCK", block)
        for clip in (x, x[:, ::-1, :, :], x.transpose(0, 2, 1, 3)):
            got = metrics.video_std(clip)
            np.testing.assert_allclose(got, clip.std(), atol=1e-11, rtol=0)
            assert (got == 0) == bool(np.all(clip == clip.flat[0]))
    np.testing.assert_array_equal(x, saved)


def test_histogram_keeps_every_rgb_sample():
    x = np.zeros((4, 12, 8, 3), np.uint8)
    x[:, :, :, 1] = 255
    assert metrics.video_std(x) == pytest.approx(255 * math.sqrt(2) / 3)


@pytest.mark.parametrize("shape,dtype", [((1, 2, 2, 3), np.float32), ((1, 1, 2), np.uint8),
                                          ((1, 2, 2, 4), np.uint8), ((0, 1, 1, 3), np.uint8)])
def test_invalid_pixels(shape, dtype):
    with pytest.raises(ValueError, match="RGB"):
        metrics.video_std(np.empty(shape, dtype))


def test_missing_counts_fail(monkeypatch):
    monkeypatch.setattr(metrics, "_histogram", lambda x: [0] * 256)
    with pytest.raises(RuntimeError, match="histogram"):
        metrics.video_std(np.zeros((1, 2, 2, 3), np.uint8))


@pytest.mark.skipif(os.environ.get("H3_TEST_LARGE_ARRAYS") != "1", reason="full-size RGB array")
@pytest.mark.parametrize("level", [0, 255])
def test_one_changed_byte_in_a_full_clip(level):
    frames = np.full((120, 1088, 1920, 3), level, np.uint8)
    assert metrics.video_std(frames) == 0.0
    frames[-1, -1, -1, -1] ^= 1
    measured = metrics.video_std(frames)
    expected = math.sqrt(frames.size - 1) / frames.size
    assert measured == pytest.approx(expected, rel=1e-13, abs=0)
