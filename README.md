# h3-apple

Turn 1–9 reference images and a prompt into a video with stereo sound on your Mac.
MiniMax-H3 generates 5–15 seconds at 24 fps, in landscape or portrait.

[Install](#install) · [Generate your first clip](#generate-a-video) · [What's new in 0.10.0](docs/releases/0.10.0.md)

**The Last Slice** · The 0.10.0 release film

[![Play The Last Slice, a 15-second anime comedy about the last piece of birthday cake](https://raw.githubusercontent.com/zhaoxiang718/h3-apple/1beb0abe372da6504b7cb7493671ccca3ee86e58/the-last-slice/poster.jpg)](https://zhaoxiang718.github.io/h3-apple/the-last-slice/)

One character sheet, six reactions and a missing slice of cake. Fast generated the animation and voice together.
On a 40-core M5 Max with 128 GiB, this 15-second scene took **9m 25s** in 0.10.0 and **12m 18s** in 0.9.0.
The MP4s matched byte for byte. Peak MLX memory fell from **50.06 GiB to 36.31 GiB**.
Each time covers one full Python call with prepared VSA and X2 models, including export.

[Watch side by side](https://zhaoxiang718.github.io/h3-apple/the-last-slice/) · [Original MP4](https://zhaoxiang718.github.io/h3-apple/the-last-slice/fast.mp4) · [Prompt, reference and memory use](https://zhaoxiang718.github.io/h3-apple/the-last-slice/#make) · [Previous film](https://zhaoxiang718.github.io/h3-apple/?release=0.9.0#wind-it-up)

## Install

Use a **40-core Apple M5 Max** with **macOS 26.2 or later** and at least **64 GiB of unified memory**.
We tested on 128 GiB. A fresh default setup needs about **156 GB of downloads**
and **351 GB of free disk**. First use shows the download estimate and asks before transfers above 20 GB.

Use Conda to install the release. [Get Miniforge for Apple Silicon](https://github.com/conda-forge/miniforge#miniforge3) · [Installation guide](docs/install.md)

```sh
conda create -n h3 -c conda-forge python=3.11 ffmpeg=8.1.2 pip -y
conda activate h3
python -m pip install https://github.com/zhaoxiang718/h3-apple/releases/download/v0.10.0/h3_apple-0.10.0-py3-none-any.whl
```

## Generate a video

Save the sample as `apex.png`, or use one of your own images. [Download the rally-car reference](https://raw.githubusercontent.com/zhaoxiang718/h3-apple/15ceb7749aef752aa016e9b40723fb617facfbd1/features/wind-it-up/refs/apex.png)

```sh
h3 generate --image apex.png --output rally.mp4 \
  --prompt "The red coupe in Picture 1 slides around a snowy bend and accelerates past the camera. Its engine echoes across the valley."
```

Open `rally.mp4` to play the five-second clip. Add `--duration 8.5` for a longer take
or `--aspect-ratio 9:16` for portrait. Fast accepts 5–15 seconds in whole frames at 24 fps.
In a new terminal, run `conda activate h3` first.

**Fast is the default.** On a 40-core M5 Max with 128 GiB, the median time for a
five-second video with sound fell from **4m 36s to 3m 11s**. All eight Fast MP4s
matched 0.9.0 byte for byte. These are full Python calls with prepared VSA and
X2 models, including export.

For an experimental draft, add `--quality ultrafast`. The same eight scenes took
**62 seconds** at the median. Motion and sound can change when you switch to Fast.

[Timings and quality choices](docs/advanced.md#performance) · [Python API](docs/api.md)

## Optional super-resolution

Double the width and height of a finished clip and keep its stereo audio.
VOSR writes a second MP4 and requires **128 GiB of unified memory** plus a **6.97 GB** model download.

```sh
h3 upscale --input rally.mp4 --output rally-2x.mp4
```

[Super-resolution examples, timings and noncommercial terms](docs/upscale.md)

---

h3-apple is an independent community project built on MiniMax-H3, LightX2V and Pika H3 Flex.
Our original code uses Apache-2.0. Model weights and third-party components carry their own terms.
[Credits](docs/development.md#implementation-and-credits) · [Code license](LICENSE) · [Model license](licenses/MiniMax-H3.txt) · [Third-party notices](THIRD_PARTY_NOTICES) · [Validation](docs/validation.md) · [Use with Codex](docs/advanced.md#use-with-codex)
