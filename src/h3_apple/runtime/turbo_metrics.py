"""Check every displayed RGB value without casting the whole video to FP64."""

from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
from PIL import Image


# A 1920 × 1088 X2 frame has 6,266,880 values. Keep even a single-color
# histogram well below the library's signed 32-bit count limit.
_BLOCK = 32 * 1024**2


def _histogram(values):
    # Each byte is one observation. "L" here wraps the raw memory and
    # does not convert an RGB image to grayscale or change the buffer.
    with Image.frombuffer("L", (values.size, 1), values, "raw", "L", 0, 1) as view:
        return view.histogram()


def video_std(frames):
    """Population standard deviation over all frames, pixels and channels."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not frames.size:
        raise ValueError("Expected a nonempty uint8 RGB video.")
    values = np.ascontiguousarray(frames).reshape(-1)
    if values.size <= _BLOCK:
        counts = _histogram(values)
    else:
        blocks = (values[i:i + _BLOCK] for i in range(0, values.size, _BLOCK))
        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = [sum(group) for group in zip(*pool.map(_histogram, blocks), strict=True)]
    n = sum(counts)
    if n != frames.size or len(counts) != 256:
        raise RuntimeError("Incomplete RGB histogram.")
    # Python integers preserve a tiny variance even on nearly white clips.
    total = sum(i * count for i, count in enumerate(counts))
    squares = sum(i * i * count for i, count in enumerate(counts))
    return math.sqrt((n * squares - total * total) / (n * n))
