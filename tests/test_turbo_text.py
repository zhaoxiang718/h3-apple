"""Compare the exact FP32 Qwen layout, mask and reduction with the released path."""

import os

import pytest

np = pytest.importorskip("numpy")
mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.hardware

large = pytest.mark.skipif(os.environ.get("H3_TEST_LARGE_ARRAYS") != "1",
                           reason="Full 64-head long-prompt attention needs the large-array test host.")


def reference(q, k, v):
    length = len(q)
    k, v = [mx.repeat(x, 8, axis=1) for x in (k, v)]
    scores = (q.transpose(1, 0, 2) @ k.transpose(1, 2, 0)) * 128**-0.5
    mask = mx.triu(mx.ones((length, length), dtype=mx.bool_), k=1)
    scores = mx.where(mask[None], mx.array(-np.inf, dtype=mx.float32), scores)
    return (mx.softmax(scores, axis=-1) @ v.transpose(1, 0, 2)).transpose(1, 0, 2)


@pytest.mark.parametrize("length", [
    256, 257, 273, 511, 512, 675, 1025,
    pytest.param(1881, marks=large),
    pytest.param(4096, marks=large),
    pytest.param(4097, marks=large),
    pytest.param(5212, marks=large),
])
def test_grouped_attention_matches_all_64_heads(length):
    from h3_apple.runtime.turbo_text import causal_attention

    rng = np.random.default_rng(191 + length)
    q, k, v = [mx.array(rng.standard_normal((length, heads, 128), dtype=np.float32))
               for heads in (64, 8, 8)]
    expected = reference(q, k, v)
    mx.eval(expected)
    actual = causal_attention(q, k, v)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == mx.float32
    assert bool(mx.array_equal(actual.view(mx.uint32), expected.view(mx.uint32)))


@pytest.mark.parametrize("length,first,count", [
    (256, 0, 128), (257, 256, 1), (4096, 3840, 256),
    (4097, 0, 1), (4097, 256, 128), (4097, 4096, 1),
    (4678, 2048, 32), (5212, 5120, 92), (8192, 7936, 256),
])
def test_future_keys_in_the_original_full_row_only_contribute_zero(length, first, count):
    from h3_apple.runtime.turbo_text import _softmax

    rng = np.random.default_rng(length + first)
    x = mx.array(rng.normal(0, 9, (1, count * 8, length)).astype(np.float32))
    scale = mx.array([128**-0.5], dtype=mx.float32)
    future = mx.arange(length)[None, :] > first + mx.arange(count * 8)[:, None] // 8
    reference = mx.softmax(mx.where(future[None], mx.array(-np.inf), x * scale), axis=-1)
    end = first + count
    y = _softmax(x[:, :, :end], first, length, scale)
    assert bool(mx.array_equal(y, reference[:, :, :end]))
    if end < length:
        assert bool(mx.all(reference[:, :, end:] == 0))


@pytest.mark.parametrize("length,heads,kv,dim", [
    (0, 64, 8, 128), (255, 64, 8, 128), (8193, 64, 8, 128),
    (333, 8, 1, 128), (333, 64, 8, 64), (333, 64, 4, 128),
])
def test_other_networks_and_lengths_defer_to_the_reference(length, heads, kv, dim):
    from h3_apple.runtime.turbo_text import causal_attention

    q = mx.broadcast_to(mx.array(0.0), (length, heads, dim))
    k = mx.broadcast_to(mx.array(0.0), (length, kv, dim))
    assert causal_attention(q, k, k) is None


def test_unsupported_dtype_does_not_reinterpret_storage():
    from h3_apple.runtime.turbo_text import causal_attention

    q = mx.zeros((257, 64, 128), dtype=mx.float32)
    k = mx.zeros((257, 8, 128), dtype=mx.float32)
    assert causal_attention(q, k.astype(mx.float16), k) is None
