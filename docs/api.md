# Python API

Use the [H3 Conda environment](install.md).

```python
from h3_apple import generate

result = generate(
    prompt="A slow push-in on Picture 1. Soft ambient music.",
    reference_images=["reference.jpg"],
)
print(result.video_path, result.metadata_path)
```

This generates five seconds with the fast configuration (VSA 544p + X2) and
chooses a new output directory. Add `quality="medium"` for native 768p or `quality="high"` for
Pika six-step Dense native 768p. High requires 128 GiB. Set `quality="high", upscale=True` to save
both the native video and a 2× restoration. See [requirements and terms](upscale.md).

Fast and medium both accept `mode="VSA"` or `mode="SOL"`; VSA is the default.
For example, `generate(..., quality="medium", mode="SOL")` uses SOL at native
768p.

Use `prompt_file="scene.txt"` instead of `prompt` for UTF-8 files.
Supply 1–9 still images in Picture order, with aspect ratios from 1:4 to 4:1.
EXIF orientation is applied; prompt text and image order are preserved.

## Settings

| Argument | Default | Accepted values |
| --- | --- | --- |
| `quality` | Fast configuration | `"fast"`, `"ultrafast"`, `"medium"`, `"high"`. Omit (`None`) to customize advanced settings |
| `mode` | `"VSA"` | `"VSA"` or `"SOL"` for Fast, Medium and custom configurations. UltraFast and High require VSA models |
| `attention` | Automatic | `"vsa"` or `"dense"` with `mode="VSA"`; Dense requires native 768p, 5 seconds and 128 GiB |
| `duration` | `5` | 5–15 seconds at whole 24 fps frames for Fast, UltraFast and Medium. High and Dense require 5 seconds |
| `resolution` | Automatic | Selected by quality; otherwise `"544p"`, or `"768p"` with `upscale=True`; explicit `"576p"` also supported |
| `aspect_ratio` | `"16:9"` | `"16:9"`, `"9:16"` |
| `x2` | Automatic | On for Fast and UltraFast, off for Medium and High. Without quality, on normally or off with `upscale=True`. Explicit `True` requires 544p/576p |
| `seed` | Random, recorded | Unsigned 32-bit integer |

`resolution` sets sampling size; [X2](x2.md) doubles output dimensions.
Fast and Medium use four LightX2V v1.0 forwards on both backends. High uses
six Pika H3 Flex Dense forwards. Each recipe can produce different output for the same seed.

Use `quality="high"` for a five-second clip, or `quality="medium", duration=8.5`
for a longer clip. High and advanced Dense calls reject other durations before
reading inputs or setting up models; they never truncate the request. Explicit
resolution, decoder, attention or restoration settings that contradict a named
quality raise `ValueError` before setup. Fast and medium allow either mode;
omitted settings use that quality's values. For custom combinations, omit quality.
`generate(..., upscale=True)` defaults to VSA native 768p + VOSR. Set `mode="SOL"`
explicitly to retain SOL for existing calls.

`resolve(...)` validates generation inputs and returns a `GenerationRequest`
without loading or downloading models. It accepts the same quality, duration,
mode, attention, resolution, X2 and restoration choices as `generate(...)`.
Its width/height describe the generation stage; `upscale=True` doubles them in
the final video. `generate(...)` also accepts:

| Argument | Purpose |
| --- | --- |
| `model_dir=None` | Prepared models for the selected mode |
| `x2_model_dir=None` | X2 decoder directory; requires `x2=True` |
| `upscale=None` | Off by default. Explicit `True` generates native video then restores with VOSR |
| `upscale_model_dir=None` | Restoration model directory for `upscale=True` |
| `upscale_timeout=14400` | Restoration timeout, seconds; separate from generation |
| `output=None` | New MP4 path; otherwise a unique folder in `runs/` |
| `on_progress=None` | Progress callback in the caller |
| `diagnostics=False` | Keep working files |
| `timeout=7200` | Generation timeout, seconds |
| `allow_large_download=False` | Consent to downloads over 20 GB |

## First use

Missing models and runtimes are prepared automatically. The API never prompts:
`DownloadApprovalRequired` reports `download_bytes` and `additional_disk_bytes`.
Review these before retrying with `allow_large_download=True`.
Importing the package does not download anything.

## Results

`GenerationResult` contains `video_path`, `metadata_path`, `elapsed_seconds` and
`seed`, plus `native_video_path` when super-resolution is enabled (`None` otherwise).
Setup time is excluded from both the timeout and `elapsed_seconds`. With
super-resolution, elapsed time sums the two stages; each retains its own timer
and run record. The final record links the native video and its generation record.

Existing outputs are refused. Ctrl-C and timeout stop the worker group.
Delivery checks decode the full video and verify dimensions, frame count, timing
and stereo 32 kHz audio. Run records identify inputs, settings, models and runtime.

Audio is always generated. Describe speech, music, ambience or silence in the
prompt. Exact speech, timing, identity and continuity remain model limitations.

Native output requires `x2=False` and `resolution="576p"` or `"768p"`.

## UltraFast drafts

```python
draft = generate(prompt="Wind rustles the leaves in Picture 1. Birds chirp.",
                 reference_images=["tree.jpg"], quality="ultrafast", duration=8.5)
```

UltraFast is experimental. It requires 128 GiB and uses a fresh worker for
each request. It can change fine details, motion and audio timing. The run
record reports `solver_updates=4` and `actual_nfe=2`. The first value counts
solver updates. The second counts passes through the transformer.
`ref2va.ultrafast` records the selected reference rows, forecast steps,
latent checksums and shared X2 decoder workload.

## Fast sessions

`generate()` automatically accelerates Fast VSA renders on a 40-core M5 Max
with 128 GiB. Use `duration=8.5`, for example, to generate 204 frames.
Each call releases its worker when it finishes.

For several clips in a row, `TurboSession` keeps the model weights loaded.
You can change the duration, orientation, prompt, images and seed between calls.

```python
from h3_apple import TurboSession

with TurboSession() as session:
    for prompt, image, seconds in [
        ("A breeze rustles the leaves in Picture 1. Birds chirp.", "tree.jpg", 5),
        ("Rain ripples the pond in Picture 1. Soft thunder.", "pond.jpg", 8.5),
    ]:
        clip = session.generate(prompt, reference_images=[image], duration=seconds)
        print(clip.video_path)
```

The first request starts an isolated worker. Later requests reuse model
weights and process every prompt and reference image again. Each run keeps
the four Fast sampling steps, X2 decoding, 24 fps and 32 kHz stereo. The
run record's `turbo.warm` field tells you whether the worker was reused.
The `turbo.single` field identifies a one-shot call.

The `turbo` entry is present only when acceleration ran. The standard
deviation in `video_std` can differ in the last decimal places because the
accelerated runtime uses an integer histogram of every delivered RGB byte.

For end-to-end timing, measure the entire `session.generate()` call, including
preparation checks. Report the first and subsequent requests separately.

Pass custom `model_dir`, `x2_model_dir` and `allow_large_download` options to
`TurboSession()`. Each call accepts `prompt` or `prompt_file`, `reference_images`,
`seed`, `aspect_ratio`, `output`, `on_progress`, `diagnostics` and `timeout`.
Sessions require `quality="fast"`, `mode="VSA"` and 128 GiB.
The duration defaults to five seconds and accepts 5–15 seconds at whole 24 fps frames.

Run one request at a time. The worker reserves the H3 device lock until the
context exits, you call `close()`, a run fails or 90 idle seconds pass.
After idle expiry the next request starts a fresh worker. Changes to pinned
model files invalidate the session's worker. The existing `generate()` API
continues to release its worker after each request.

## Super-resolution

Use `generate(..., quality="high", upscale=True)` for Dense generation and restoration, or
`upscale("video.mp4")` for an existing native or X2 video. Both choose a fresh output
path unless you supply `output`. Restoration failures preserve the native video
and report a retry command. [Input formats, options and results](upscale.md).
