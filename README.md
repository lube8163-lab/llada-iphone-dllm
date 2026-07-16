# LLaDA iPhone dLLM

Standalone iPhone probe for running a diffusion language model with
`llama.cpp`, GGUF, and Metal.

This repository is the extracted `DiffusionProbe` side experiment from
`lube8163-lab/llm-smallification`. It intentionally does not include Gemma 4
Core ML assets, converted Core ML packages, GGUF weights, or `llama.cpp`
checkout/build outputs.

## What This Runs

- App: SwiftUI iOS app, `DiffusionProbe`
- Runtime: `llama.cpp` static libraries for `iphoneos` arm64
- Generation helper: `llama.cpp/examples/diffusion`
- Tested `llama.cpp` ref: `665892536dfb1b7532161e3182304bd35c33e768`
- Tested model: `LLaDA-MoE-7B-A1B-Instruct-TD`
- Tested GGUF source:
  [`mradermacher/LLaDA-MoE-7B-A1B-Instruct-TD-GGUF`](https://huggingface.co/mradermacher/LLaDA-MoE-7B-A1B-Instruct-TD-GGUF)
- Primary quant: `IQ4_XS`
- Fallback quant: `Q3_K_M`

The app keeps `llama_model` and `llama_context` resident while the process is
alive. It clears llama memory and re-encodes the compact prompt for each turn.
This is not an autoregressive KV cache.

## Repository Layout

- `ios/DiffusionProbe/`: standalone Xcode project and app source.
- `scripts/setup_llama_cpp.sh`: clone/build local Mac `llama.cpp` tools.
- `scripts/build_llada_ios_device_libs.sh`: build `llama.cpp` static libraries
  for iPhone.
- `scripts/download_llada_moe_td_gguf.sh`: checksum-verified GGUF download.
- `scripts/copy_llada_gguf_to_diffusion_probe_device.sh`: copy GGUF into the
  app data container.
- `scripts/run_diffusion_probe_device.sh`: launch repeatable autorun probes.
- `docs/experiment-log.md`: detailed experiment notes.
- `docs/article-zenn.md`: Japanese article draft.

## Prerequisites

- macOS with Xcode and iOS device support.
- CMake.
- USB-connected iPhone with Developer Mode enabled.
- Enough local disk space for `llama.cpp` build outputs and a 3-4 GB GGUF.

## Quick Start

Clone and build the host-side `llama.cpp` tools:

```bash
./scripts/setup_llama_cpp.sh
```

The script checks out the tested `llama.cpp` commit by default. To test a newer
upstream revision, set `LLAMA_CPP_REF=<commit-or-tag>`.

Download the tested GGUF:

```bash
./scripts/download_llada_moe_td_gguf.sh IQ4_XS
```

Build the iPhone static libraries:

```bash
./scripts/build_llada_ios_device_libs.sh
```

Build the app:

```bash
SKIP_LLAMA_BUILD=1 CODE_SIGNING_ALLOWED=NO ./scripts/build_diffusion_probe_ios.sh
```

For device installation from Xcode, open:

```text
ios/DiffusionProbe/DiffusionProbe.xcodeproj
```

Select the `DiffusionProbe` scheme, set your signing team, and run on device.

Copy the model into the installed app container:

```bash
DEVICE=<your-device-udid> ./scripts/copy_llada_gguf_to_diffusion_probe_device.sh IQ4_XS
```

Run an autorun prompt:

```bash
DEVICE=<your-device-udid> ./scripts/run_diffusion_probe_device.sh
```

## Reproducible Settings

The app defaults to the speed-oriented settings used in the iPhone smoke tests:

```text
model: IQ4_XS
seq_len: 64, with seq_len=128 fallback for longer prompts
steps: 8
block_length: 32
temperature: 0
seed: 1234
```

The detailed iPhone 17 measurements are in `docs/experiment-log.md`.

## Model Distribution

This repository does not republish model weights. It downloads the existing
public GGUF conversion from Hugging Face and verifies file size plus SHA-256.

Create a separate model repository only if you publish modified GGUF files,
Core ML packages, or app-ready model archives.

## License

Repository scripts and app code are MIT licensed. Upstream models,
`llama.cpp`, tokenizers, and third-party components remain governed by their
own licenses and terms.
