# Development

## Runtime

| Generation | Entry | Implementation |
| --- | --- | --- |
| VSA, default | `runtime/engine.py` | Vendored MLX; W8A8 projections, shared QKV activation packing, INT8 QK |
| UltraFast draft | `runtime/engine.py` | Two VSA passes, two forecasts, shared FP16 X2 projections |
| Dense (High) | `runtime/engine.py` | W8A8 projections; BF16 full SDPA; sparse routing and gates bypassed |
| SOL | `engine.py` | Native vpipe; INT8 GEMM, SOL and Sage attention |

Fast and Medium use LightX2V v1.0 four-step Ref2VA. SOL and VSA use
different checkpoint formats. Both fuse the adapter into the original BF16
projections before W8G64 quantization.

High uses a separate Pika H3 Flex Ref2VA bundle. Its six-step MLX sampler
uses full BF16 attention with W8A8 projections, keeps reference latents in
FP32 and re-noises both modalities between its first five predictions. The
sixth returns the clean prediction. High delivers native video. VOSR runs
when requested. The advanced four-step Dense path can replay a v0.1 VSA bundle.

The Python facade owns validation, preparation, resource limits, progress,
cancellation, media checks and run records. Workers isolate inference dependencies.
VSA conversion runs separately. Installation includes both modes and X2.

`runtime/dispatch.py` fixes VSA arithmetic. Reference preprocessing uses sampling
area and 32-pixel alignment. Native 768p is center-cropped; extra frames are
trimmed with sample-accurate audio endpoints.

[Implementation and credits](#implementation-and-credits) ·
[File origins](sources.json) · [Model sources](../src/h3_apple/data/model-sources.json) ·
[VSA gates](../src/h3_apple/data/vsa-gates.json) · [Notices](../THIRD_PARTY_NOTICES)

## Verify a change

```bash
conda create --prefix .local/envs/h3 -c conda-forge python=3.11 ffmpeg=8.1.2 pip -y
.local/envs/h3/bin/python -m pip install -r environments/dev.lock
.local/envs/h3/bin/python -m pip install --no-build-isolation "."
.local/envs/h3/bin/python -I -m pytest tests -q
```

Use `-m "not hardware"` to skip GPU tests. Hardware tests compare real M5 kernels with independent
numerical oracles. Tests use temporary inputs, not previous experiments.

Release checks also require a clean wheel install, model preparation or verified
reuse, and complete CLI/API videos. Execution, quality and speed are separate claims.

## Fast acceleration

Fast VSA with X2 uses the optimized path automatically on the 128 GiB M5 Max.
The normal worker verifies its exit status before publishing the MP4. It releases
the input models before denoising and the transformer before loading X2.
Checksum verification for a complete X2 installation overlaps input processing.
Denoising waits for every checksum, and the caller checks for file changes again
before publishing the output. Incomplete installations use normal preparation.

A [TurboSession](api.md#fast-sessions) pins a single verified model bundle and keeps its processor, vision
encoder, DiT, prepared affine weights and X2 decoder in a private worker.
The text encoder still streams its weights. The parent serializes requests
and retires the worker on error, timeout, cancellation or idle expiry.
Each request gets new noise, image snapshots, solver state, routing geometry,
dispatch counters, logs and output validation.

The CPU vision tower and MLX image encoder can run concurrently because
they consume the same prepared pixels independently. The text refiner has
no timestep input, so Turbo runs it once within each four-step generation.
The main transformer still processes the full reference prefix at every step.

Language weights expand to FP32 one layer at a time. The still-image
encoder omits empty temporal padding while retaining the original spatial
padding and 3D convolution. The FP32 Qwen encoder processes 256 tokens at a time for sequences of
256 to 8,192 tokens. Each group of eight query heads shares a key and
value head. A block only loads keys through its last token, and the
causal mask hides later tokens inside the block. The reduction follows
the [MLX softmax](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/backend/metal/kernels/softmax.h)
algorithm for the original sequence length. This matters above 4,096
tokens, where MLX changes its summation order. Other shapes use the
original encoder path.

The Metal path preserves the affine group size and order of accumulation.
It loads four BF16 scales together and visits small groups of output tiles
in vertical bands. Once the two BF16 offset corrections are ready, the
specialized kernel no longer needs the raw weight sums. The SwiGLU
packing kernel reads a 128 KiB table computed
by MLX for all BF16 inputs. Rotary position encoding, residual updates and
VSA tile assembly avoid full-size temporary arrays. Turbo follows the
reduction order of the pinned MLX [RMSNorm](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/backend/metal/kernels/rms_norm.metal)
and [column reduction](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/backend/metal/kernels/reduction/reduce_col.h)
implementations.

X2 stores projection weights in the FP16 format used by its matrix
multiplications. The feed-forward layer splits its output before adding
the FP32 biases to limit temporary storage. A Metal kernel combines
the query and key bias, normalization, rotation and transpose. It sums
each head's 64 squares in order and keeps the two FP32 rotation products
separate before the final FP16 conversion. Tile boundaries, overlap
weights and the 36 decoder blocks stay the same. When packed colors exceed
the signed 32-bit index range, the host slices the decoded buffer into
17-frame windows before sending contiguous blocks to Metal for RGB conversion.

The sparse attention kernel handles 16 query rows per SIMD group. A
37 × 17 × 30 video grid uses 400 padded tiles. Turbo schedules 1,192 of
the 1,600 possible groups per head. The other 408 contain only padding.
Every real query visits the original keys in their original order. The
full kernel remains available for dot-product diagnostics.

For a regression test, use the same input files, prompt, order and seed
with two pinned package versions. Compare the conditioning and
noise hashes, VSA counters, decoded RGB and PCM, timestamps and MP4 hash.
Measure the full public call separately from diagnostics. Report fresh and
reused workers separately and include the chip, memory and actual output.

## UltraFast drafts

UltraFast reuses LightX2V v1.0, the VSA bundle and the learned X2 decoder.
It keeps four joint solver updates but executes 100 transformer blocks per
request. Fast executes 200. Both preserve the requested frame count and export
24 fps video and 32 kHz stereo audio.

- The vision encoder uses an 86,016-pixel budget per image. The text encoder
  uses FP16 projections with FP32 accumulation and FP16 attention. For several
  images, the transformer retains a grid of reference patches from each image,
  with a minimum target of 25% per image. Every text and audio row stays.
- The worker converts the prepared affine transformer weights to signed INT8
  with one scale per row. This conversion is local to the request. Sparse attention
  uses a 90% target. Fast keeps its original affine arithmetic and 75% target.
- The first pass uses a subset of time positions in layers 5–46. Each layer
  keeps the group starts, both endpoints and a rotating set of intermediate
  positions. It interpolates residuals between neighbors of the same frame type.
- Following [LiteCa](https://github.com/samynhn/LiteCa/tree/b123ec141e023b89f1a28c8f408c64fd35113e9e), three directions describe the change in
  attention and feed-forward gates across the four updates. Our image-conditioned
  implementation uses the first pass to forecast updates two and three, with
  fixed coefficients. The last pass visits every time position. No features
  are reused between requests.
- Inspired by [TileShare](https://arxiv.org/abs/2610.32233), our MLX decoder shares
  FP16 projection work across overlapping space and time windows. Each window
  keeps its own rotary coordinates and attention. A five-second clip processes
  76,005 distinct rows across 105 windows in each of the 36 layers. The
  decoder combines the weighted results and drops temporal padding.

The saved video and audio can differ from Fast. Identify the preset when
comparing results. [Usage and limitations](advanced.md#ultrafast-drafts)

## X2 decoder

`runtime/x2_vae.py` serves both modes. SOL supplies normalized latents and original
audio to an isolated MLX worker. Sampling and delivery dimensions stay separate;
reference budgets follow sampling. Validation rejects 768p + X2 before setup.

Tests cover both modes/orientations, RGB packing and native-768p cropping.
Run the large-array temporal-copy regression with:

```sh
H3_TEST_LARGE_ARRAYS=1 .local/envs/h3/bin/python -m pytest tests/test_vae_chunks.py tests/test_turbo_kernels.py
```

## Implementation and credits

**0.10.0** accelerates the default Fast path, adds optional model reuse
for batches and introduces experimental UltraFast drafts. [Release notes](releases/0.10.0.md).

**0.9.0** selects LightX2V v1.0 for Fast and Medium, native Pika High
and optional restoration. [Preset and migration details](releases/0.9.0.md).

**0.8.3** fast and medium accept either VSA or SOL through the existing
`mode` option, defaulting to VSA. Quality sets geometry and decoding independently
of that backend choice. Preparation and diagnostics use the same default.
The inference implementations, weights and High workflow are unchanged.
[Usage and migration](releases/0.8.3.md).

**New in 0.8.2:** three quality choices share the CLI/API configuration resolver.
Fast selects existing SOL 544p/X2, medium selects VSA native 768p, and high uses
Dense native 768p followed by the existing VOSR workflow. Dense uses MLX's BF16
scaled dot-product attention on the inherited H3 full-attention branch. The
four-step weights and projection arithmetic are unchanged; runtime counters
verify 200 Dense blocks and zero sparse calls. Fast and medium accept 5–15 seconds
at whole 24 fps frames; high and advanced Dense calls are fixed at five seconds.
This does not imply uniform quality improvements.

**New in 0.8.1:** VOSR accepts H3 X2 output in either orientation. For these larger
inputs, VAE attention processes 2,048 queries at a time against the complete key
and value tensors. This bounds temporary memory without spatial VAE tiles.
Native inputs retain their existing execution and fixed noise. New sizes use
deterministic CPU noise, with its checksum recorded for replay.

**New in 0.8.0:** full-video VOSR restoration through `upscale()` and `h3 upscale`.
The worker uses PyTorch 2.14.1 native FP16 attention, fused RMSNorm and resident
FP16 DINO/DiT projections; VAE precision is scoped and tile submission is
nonblocking. Sensitive normalization boundaries, blending and color processing
remain FP32. Fixed noise preserves the qualified output across the Torch upgrade.

VOSR supplies model definitions, conditioning and tiling; PyTorch supplies the
GPU kernels. Our work covers the Mac precision/execution policy, model preparation,
video/audio handling and validation. [File origins](evidence/v0.8.0-source-components.json)
and [component terms](../THIRD_PARTY_NOTICES) include the inherited noncommercial
DiT code. Models download separately.

**New in 0.7.0:** MLX X2 integration, SOL preparation/guards and the fixes below.
VSA kernel work shipped in 0.6.0. H3, VSA, SOL, SageAttention, Turbo, rotated INT8
quantization and X2 originate upstream. The table distinguishes reused code,
algorithm references and independently written integration.

| Component | Upstream | h3-apple |
| --- | --- | --- |
| Pika High | [Pika H3 Flex Ref2VA weights and notice](https://huggingface.co/Pika-Labs/Pika-H3-Flex/tree/ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56), [six-step reference sampler](https://github.com/Pika-Labs/Pika-H3-Flex/blob/6dacb6250e60b006d1df9efdaf04f0a54c1a6755/src/pika_h3/core/sampling.py) | Ported the six-step audio and video updates to MLX and verified the native checkpoints, sampling schedule and output. |
| Base model and Turbo | [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/bfc8ed0353f5a9733be73e6b2c98ec0948195b86); [LightX2V Ref2VA Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/30f485ed874aa44c8183348ad361c5eabad318da), four-step v1.0 | Content-pinned preparation, compatible model manifests and explicit migration. |
| VSA runtime | Selected MLX code from [FastVideo](https://github.com/hao-ai-lab/FastVideo/tree/7bb76b5ec99807a66aa3047b901f15019abe0f00), Apache-2.0 | Ref2VA worker integration, preparation, fixed compute dispatch, delivery and reproducible source records. File-level origins/modifications are in the [source inventory](sources.json). |
| VSA gates/routing | [Kablex Ref2VA-VSA](https://github.com/Kablex/ComfyUI-Ref2VA-VSA/blob/92e3f8357c626f63cfe3813ec914f2cf3fbc500c/nodes.py): gate-only transplant and dense-exempt reference prefix; [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen/blob/62c5bb4a5f2f818d4be7e2a51f83aaf1286a1243/comfy_kitchen/backends/eager/sol_attn.py): routing semantics | Mac implementation and validation of prefix offsets, valid-key masks, padded lanes, tie retention and local routing. Only 50 FastH3 gate matrices are used; its T2VA deltas are not applied. |
| VSA sparse Metal attention | MLX / [mlx-flashattention-steel](https://github.com/marcogva-hub/mlx-flashattention-steel/tree/b1e7ac2586fde9e28412d81b62540f0bff281771) / MFA (MIT), Draw Things (BSD-3-Clause); retained [kernel notice](../src/h3_apple/runtime/metal/p085_NOTICE.txt) is authoritative | Selected-route traversal, reference-prefix handling and shape/mask adaptation with independent numerical checks. |
| VSA W8A8 projections | [vpipe](https://github.com/tgo-app-dev/vpipe/tree/f34e2cc3a3adae759eea254419f436f5b7800057) unsigned Metal MMA GEMM and affine compensation, Apache-2.0 | MLX address-space integration, direct BF16 output, consecutive QKV **activation-pack reuse**, dispatch records and tests. Q/K/V projections remain separate and share packed input data. See the [integer-kernel source and changes](../src/h3_apple/runtime/metal/p139_NOTICE.txt). |
| VSA INT8 QK | [SageAttention2](https://arxiv.org/abs/2411.10958), smoothing/mean-restoration idea | Independently written MLX/Metal centered per-token INT8 QK using the paper's smoothing and mean-restoration idea. Local tests and benchmarks establish Mac correctness and performance. |
| SOL engine | [vpipe](https://github.com/tgo-app-dev/vpipe/tree/f34e2cc3a3adae759eea254419f436f5b7800057), T-Go LLC, Apache-2.0: native inference, INT8 GEMM, SOL and Sage attention | Python product wrapper, fixed compute policy, strict replay and allocation checks, RoPE correction following [upstream](https://github.com/tgo-app-dev/vpipe/commit/8ffe228d54d7), and BF16 Turbo premerge before quantization with compatibility/double-application guards. Native SOL/Sage remains upstream code. |
| Ordinary VAE | vpipe native decoder; [h3.c](https://github.com/antirez/h3.c/tree/8974cc055ea9c02fcd14cc27dfda3e1027c05153) kernels (MIT); Comfy Kitchen H256/ConvRot INT8 idea | Native fusion preserves explicit BF16 round points; local Metal H256 W8A8 linear implementation and bounded temporal copy. These INT8 choices apply to ordinary VAE decoding. |
| X2 | [MiniMax H3 X2 Detail VAE](https://huggingface.co/speach1sdef178/MiniMax-H3-X2-Detail-VAE/tree/af8c92d267c6849fec5032c35a65d5766737b338) weights/reference design, MiniMax terms and author NOTICE; [ComfyUI-H3-X2-Stream](https://github.com/sepiablue-ai/ComfyUI-H3-X2-Stream/tree/eb148a3d0f91a273668bbe027bfcbafb85f2c5e8) architectural reference | Independent MLX decoder/key mapping/RGB PixelShuffle integration on the inherited H3 VAE core; sampling-vs-delivery dimensions, SOL normalized-latent bridge, audio preservation and portrait/landscape interfaces. No GPL ComfyUI runtime, CUDA, NVENC or ConvRot code from Stream is copied. B32 source-image enhancement is not used. |


[Notices](../THIRD_PARTY_NOTICES), [file origins](sources.json), model manifests
and kernel notices retain exact authorship and licenses. Original integration is
Apache-2.0; third-party code and models keep their own terms.

### Correctness details

- **SOL preparation:** merge Turbo in FP32, round to BF16, then quantize to
  W8G64. This removed duplicate subjects in the regression and two fresh cases.
  The controlled integration pair was 7.15% slower; the change improves
  correctness. [Evidence](evidence/sol-premerge-source.json).
- **X2 color grids:** MLX 0.32.0 overflowed 32-bit offsets when copying temporal
  views of a 2,562,195,456-element array. Final concatenation uses the CPU above
  the signed-32-bit limit; decoding stays on GPU.
  [Copy and long-clip checks](evidence/v0.7.0-x2-grid-fix.json).
- **Geometry and cancellation:** preserve native-768p cropping and X2 dimensions;
  tolerate worker groups that have already exited while surfacing permission
  errors for live processes. The green borders seen in early previews were CSS.

## Build the engine artifact

Start from [vpipe `f34e2cc`](https://github.com/tgo-app-dev/vpipe/tree/f34e2cc3a3adae759eea254419f436f5b7800057),
including submodules. Apply [these patches](../tools/engine-patches/README.md) in order:

1. `stable-compute.patch`
2. `vae-fusion.patch`
3. `vae-int8.patch`
4. `rope-precision.patch`
5. `bf16-premerge.patch`
6. `premerge-quantize.patch`

Build in Release mode with FFmpeg 8 headers and upstream CMake/platform tools:

```bash
conda create --prefix .local/envs/engine-build -c conda-forge ffmpeg=8.1.2
cmake -S /path/to/vpipe -B /path/to/build -DCMAKE_BUILD_TYPE=Release \
  -DVPIPE_METAL_RUNTIME_COMPILE=ON \
  -DVPIPE_FFMPEG_INCLUDE_DIRS="$PWD/.local/envs/engine-build/include"
cmake --build /path/to/build --target vpipe vpipe-cli -j 8
.local/envs/h3/bin/python tools/package_engine.py \
  --source-dir /path/to/vpipe --build-dir /path/to/build \
  --output /path/to/h3-apple-engine-macos-arm64.zip --local-only \
  --capability stable-compute-v1 \
  --capability vae-h256-int8-v1 --capability h3-premerge-quantize-v1
```

Metal sources compile at runtime. FFmpeg loads from the active Python environment's
`lib`; the CLI/library link only to system libraries.

Packaging caches the archive and updates `data/engine.json`, which pins every
member by size and SHA256. Build the wheel afterward. Use `--url HTTPS_URL`
instead of `--local-only` for a published artifact; packaging itself does not publish.
Build identities are recorded; byte-identical output across SDKs is not promised.

## Publish the Python package

Build and check using the project environment:

```sh
.local/envs/h3/bin/python -m build
.local/envs/h3/bin/python -m twine check dist/*
```

Source and wheel must contain identical Python/data files. Verify a clean wheel
install and real CLI/API generation. Reuse the qualified engine until its code
changes; never bundle weights or user references.

A version tag triggers `publish.yml`: distributions, engine verification, then
a GitHub Release containing the wheel, sdist, engine, Ref2VA skill, manifest and
checksums. Notes come from `docs/releases/<version>.md`; links target that tag.

For PyPI, configure [Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
with owner `zhaoxiang718`, repository `h3-apple`, workflow `publish.yml`, environment
`pypi`. Run that tag's workflow with `publish_to_pypi` enabled. Tag, package and
project versions must agree. Until configured, install the GitHub release wheel.
