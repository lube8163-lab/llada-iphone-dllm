# LLaDA-MoE TD iPhone dLLM Plan

Date: 2026-07-05

## Goal

Try a larger dLLM than the Qwen3 0.6B diffusion candidates while still aiming
for practical iPhone speed. The main target is:

`inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD`

This should live beside the existing Gemma 4 12B Core ML work as a separate
iPhone scheme/target once the first Core ML package exists.

## Why This Model

- It is a diffusion language model, not an autoregressive LLM.
- It is large enough to be interesting: 7B total parameters.
- It has a smaller active compute target: about 1.4B active parameters.
- The TD variant is specifically optimized for accelerated inference and can
  decode multiple tokens per forward pass.
- Public mobile dLLM examples appear sparse, and public iPhone/Core ML examples
  are especially sparse, so this is a stronger novelty target than simply
  running another tiny model.

Model card / config facts checked on 2026-07-04:

- Layers: 16
- Hidden size: 2048
- Attention heads: 16
- Experts: 64
- Experts per token: 8
- Vocabulary size: 157184
- Max positions in config: 8192
- License: Apache-2.0

## Main Risk

The model's sparse MoE block uses dynamic routing:

```text
router logits -> softmax -> topk(8 of 64) -> one_hot/where -> per-expert loop -> index_add_
```

That is the central Core ML risk. A naive trace may either fail conversion or
accidentally specialize the graph to the experts selected by the example input.
If the only convertible version computes all 64 experts for every token, the
model loses the active-parameter speed advantage and becomes much less suitable
for iPhone.

## iPhone Hypothesis

For speed, this model must avoid the Gemma 4 12B failure mode where generation
is dominated by loading and releasing many Core ML bundles.

The preferred shape is:

```text
one resident denoiser package, or very few resident packages
Swift diffusion loop
fixed seq 64 or 128
greedy / low-confidence remasking
no CFG for the first build
```

The first iPhone measurement should report:

- package load time
- first forward latency
- warm forward latency
- number of denoise steps
- generated tokens per wall-clock second
- peak memory
- whether the app survives repeated runs

## First Conversion Target

Start with a narrow Core ML contract:

```text
input_ids int32 [1, seq]
  -> full model forward
  -> argmax token_ids int32 [1, seq]
  -> argmax confidence fp16 [1, seq]
```

Do not export full logits for the first iPhone package unless needed. Full
logits for `seq=128` and vocab `157184` are large and not necessary for a
greedy/low-confidence smoke test if confidence is produced inside the model.

Initial RunPod settings:

- `seq_len=64` first, then `128` only after conversion succeeds.
- `dtype=float16` for conversion, even if the source card uses bf16.
- `minimum_deployment_target=iOS18`.
- `int4` linear weight quantization with block size 32 for the first compressed
  package.

## RunPod Gate

RunPod is likely needed before real conversion. The local 8 GB Mac should only
prepare scripts and inspect metadata. Use an 80 GB GPU pod if available because
the experiment needs headroom for:

- loading the 7B total-parameter source model,
- tracing/exporting,
- Core ML conversion,
- int4 quantization,
- keeping both source and converted representations alive during conversion.

Suggested workspace:

```text
/workspace/dllm
  models/LLaDA-MoE-7B-A1B-Instruct-TD
  coreml-llada-moe-td
  reports
```

## Run Order

1. Run `scripts/setup_runpod_dllm_env.sh` on RunPod.
2. Run `scripts/runpod_preflight_llada_moe_coreml.sh`.
3. Run `scripts/runpod_probe_llada_moe_coreml.py --mode metadata`.
4. Run `scripts/runpod_probe_llada_moe_coreml.py --mode torch-smoke --seq-len 64`.
5. Run `scripts/runpod_probe_llada_moe_coreml.py --mode trace-argmax --seq-len 64`.
6. Only if trace looks sane, run `--mode convert-argmax --seq-len 64 --quantize int4`.

## Decision Gates

- If PyTorch forward is slow even on GPU with small `seq_len`, reconsider this
  target before spending time on iPhone packaging.
- If trace/export fails on MoE routing, inspect the dInfer fused expert format
  before falling back.
- If conversion succeeds only by evaluating all experts, mark this path as
  correctness-first but likely not fast enough.
- If the compressed package is too large to load on iPhone, try 1-layer or
  2-layer packages, but keep in mind repeated dLLM denoise steps make
  load/release overhead far worse than autoregressive one-token stepping.
- If the MoE route is blocked, fallback target is
  `dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1`.

## RunPod Results

RunPod host used on 2026-07-04:

- GPU: RTX PRO 6000 Blackwell Server Edition, 95 GiB VRAM
- Transformers: 4.53.2
- Core ML Tools: 9.0
- Torch: 2.8.0+cu128
- RunPod workspace: `/workspace/dllm`

The initial `transformers` 5.x install failed to load the model because the
remote model code expected the 4.x RoPE registry shape. Pinning to
`transformers==4.53.2` fixed model loading.

Observed PyTorch timings for `seq_len=64`:

- Native sparse MoE: 0.3789 s/forward, about 13.7 GiB CUDA allocated.
- `dense-topk` export patch: 0.2982 s/forward.
- `gather-topk` export patch: 0.3824 s/forward.

Core ML export results:

- Native sparse MoE conversion failed on `index_add_`, which is not implemented
  by the PyTorch frontend converter.
- `dense-topk` conversion succeeded. It evaluates all 64 experts and masks the
  non-top-k experts, so it is correctness-first but not speed-friendly.
- `dense-topk` int4 package:
  `/workspace/dllm/coreml-llada-moe-td/llada_moe_td_argmax_seq64_int4_block32.mlpackage`
  - Saved size: 3.857 GiB
  - Local compiled size: 3.9 GiB
  - Input: `input_ids` Int32 `[1, 64]`
  - Outputs: `token_ids` Int32 `[1, 64]`, `confidence` Float16 `[1, 64]`
  - Minimum availability from compiled metadata: iOS 18 / macOS 15
  - Mac `.all` smoke: cached load 9.266 s; predictions 15.234 s, 20.227 s,
    20.253 s.
- `gather-topk` conversion also succeeded. It replaces the expert loop with
  stacked expert weights, dynamic `index_select`, and batched matmul. The Core
  ML graph is much smaller than `dense-topk` during conversion, about 2763
  PyTorch frontend ops versus about 7499.
- `gather-topk` int4 package:
  `/workspace/dllm/coreml-llada-moe-td-gather/llada_moe_td_argmax_seq64_int4_block32.mlpackage`
  - Saved size: 3.48 GiB
  - Local compiled size: 3.5 GiB
  - Mac `.all` smoke did not return a first prediction within about 150 s and
    was interrupted. The process was CPU-bound, so this path is currently not a
    practical iPhone speed candidate despite the smaller graph.

Local ignored artifact copies:

- `runpod-artifacts/llada-moe-td/`
- `runpod-artifacts/llada-moe-td-gather/`

Current conclusion: LLaDA-MoE TD is convertible to Core ML, which is a useful
result by itself. However, neither converted MoE representation currently meets
the speed goal. `dense-topk` runs but is too slow; `gather-topk` preserves sparse
compute more faithfully but appears to fall onto a very slow Core ML execution
path on Mac.

Before building an iPhone UI around this model, the next technical choice should
be one of:

- Use `dense-topk` only as an iPhone load/survival smoke test, not as the final
  speed target.
- Investigate an ANE-friendly MoE layout or static top-k specialization.
- Switch the speed-oriented iPhone scheme to a non-MoE dLLM such as the Qwen3
  0.6B diffusion candidate.

## Local GGUF Results

Local Mac tested on 2026-07-05:

- Machine: Apple M2, 8 GiB unified memory
- llama.cpp commit: `6658925`
- Backend: Metal + Accelerate
- Metal reported working set: about 5.46 GiB free / 5.73 GiB recommended max
- Model repo: `mradermacher/LLaDA-MoE-7B-A1B-Instruct-TD-GGUF`

Tools:

- `external/llama.cpp/build/bin/llama-bench`
- `external/llama.cpp/build/bin/llama-diffusion-cli`

The current llama.cpp tree includes `llada-moe`, `llada`, and
`examples/diffusion`, so this path can run a diffusion generation loop rather
than treating the model as a normal autoregressive LLM.

Downloaded local GGUFs:

- `IQ4_XS`: 4,057,354,432 bytes, local size about 3.8 GiB
  - sha256:
    `0dc26805a5f54a40aee2c7dbfa06e27d83d1522aa602180af2a5d5162b5ab408`
- `Q3_K_M`: 3,622,006,976 bytes, local size about 3.4 GiB
  - sha256:
    `a7a4125bafbe6827f8df8aea94cb9c36771ae4f099120ebf55609d321eb87a59`

`llama-bench`, all layers on Metal, `seq=64`, `batch=64`, `ubatch=64`,
3 repetitions. Initial runs were around 0.26-0.27 s per 64-token forward;
repeat runs after the toolchain and Metal path were warm were:

- `Q3_K_M`: 0.206 s per 64-token forward, about 310.3 tok/s.
- `IQ4_XS`: 0.202 s per 64-token forward, about 316.9 tok/s.

Diffusion CLI smoke, prompt:
`Explain why the sky is blue in one short paragraph.`

- `Q3_K_M`, `seq=64`, `steps=16`, `block_length=16`:
  - generation body: 3.925 s
  - about 245 ms/step
  - output was coherent but had repeated words.
- `Q3_K_M`, `seq=64`, `steps=16`, `block_length=32`:
  - generation body: 2.567-2.586 s
  - about 160-162 ms/step
  - warm wall time observed at 3.46 s
  - output was coherent and clean enough for a smoke test.
- `IQ4_XS`, `seq=64`, `steps=16`, `block_length=32`:
  - generation body: 2.517-2.562 s
  - about 157-160 ms/step
  - warm wall time observed at 5.94 s
  - output was among the cleanest of the tested local runs.
- `Q3_K_M`, `seq=128`, `steps=16`, `block_length=32`:
  - generation body: 6.090 s
  - about 381 ms/step

Current GGUF conclusion:

- The GGUF/llama.cpp route is much more promising than the Core ML MoE route
  for this model.
- `block_length=32` is an important speed setting for the first iPhone probe.
- `IQ4_XS` is the current best "largest while still fast" local candidate.
- `Q3_K_M` should remain the safer fallback for tighter iPhone memory budgets.
- Mac numbers should be treated as an optimistic upper bound, not an iPhone
  substitute. The Mac M2 has more thermal headroom and a different Metal memory
  environment than iPhone, but the Mac run is still useful as a go/no-go filter:
  if a GGUF is slow here, it is very unlikely to be good on iPhone.

Suggested first iPhone GGUF target:

```text
model: LLaDA-MoE-7B-A1B-Instruct-TD.IQ4_XS.gguf
fallback: LLaDA-MoE-7B-A1B-Instruct-TD.Q3_K_M.gguf
seq_len: 64
diffusion_steps: 16
diffusion_block_length: 32
temperature: 0
compute: llama.cpp / ggml Metal
```

Implementation note for iPhone:

- The upstream `build-xcframework.sh` currently builds the core `llama`
  framework with `LLAMA_BUILD_EXAMPLES=OFF` and `LLAMA_BUILD_COMMON=OFF`.
- That framework is enough for ordinary llama.cpp embedding/decode calls, but
  it does not expose the `examples/diffusion` helper used by
  `llama-diffusion-cli`.
- The separate iPhone target therefore needs one of:
  - an Objective-C++/C++ bridge that compiles `examples/diffusion/diffusion.cpp`
    plus a small app-facing C API, or
  - a custom XCFramework build that adds `libllama-diffusion.a` and
    `diffusion.h` to the framework.
- The first bridge should keep the API narrow: load model, run one fixed
  `seq=64 / steps=16 / block=32` diffusion request, return generated text plus
  timing and memory.

## Separate Scheme Direction

Create a separate iOS target/scheme:

`DiffusionProbe`

Do not disturb the existing `CoreMLProbe` target. The new app should start as a
small harness with:

- prompt text / token IDs
- `seq_len` display
- denoise step count
- generated text / token IDs
- package load time
- forward timing table
- peak memory

## iPhone GGUF Results

Device tested on 2026-07-05:

- Device: iPhone 17 (`iPhone18,3`)
- OS: iOS 26.4.2
- GPU reported by ggml Metal: Apple A19 GPU
- ggml Metal recommended working set: 5726.63 MB
- llama.cpp saw about 5460 MiB free on MTL0 during model load

Implemented target:

- Xcode target/scheme: `DiffusionProbe`
- Backend: llama.cpp static libraries for `iphoneos` arm64, Metal enabled
- Bridge: Objective-C++ wrapper around `examples/diffusion/diffusion.cpp`
- Model path: GGUF in the app data container, searched from app container root,
  Documents, Application Support, Caches, and app bundle resources.
- Prompt format after the first quality pass:
  `<role>SYSTEM</role>Reply shortly.\ndetailed thinking off<|role_end|><role>HUMAN</role>...<|role_end|><role>ASSISTANT</role>`

Build checks:

- `SKIP_LLAMA_BUILD=1 CONFIGURATION=Release CODE_SIGNING_ALLOWED=NO scripts/build_diffusion_probe_ios.sh`
  succeeded for generic `iphoneos`.
- Signed device build succeeded with Apple Development signing for team
  `YY58VZMU56`.
- `devicectl device install app` installed `lab.lube8163.DiffusionProbe`.

Model copy note:

`devicectl device copy to` was unsafe when passing a single source file with
`--destination Documents`: it replaced `Documents` itself with a file. The
working pattern was to stage a directory and copy the directory into the
existing app container directory:

```bash
rm -rf /tmp/llada-gguf-stage
mkdir -p /tmp/llada-gguf-stage
ln models/llada-moe-td-gguf/LLaDA-MoE-7B-A1B-Instruct-TD.IQ4_XS.gguf \
  /tmp/llada-gguf-stage/LLaDA-MoE-7B-A1B-Instruct-TD.IQ4_XS.gguf

xcrun devicectl --timeout 1800 device copy to \
  --device 00008150-0014085C2133401C \
  --source /tmp/llada-gguf-stage \
  --destination Documents \
  --domain-type appDataContainer \
  --domain-identifier lab.lube8163.DiffusionProbe
```

Device model load facts for `IQ4_XS`:

- GGUF file type: `IQ4_XS - 4.25 bpw`
- GGUF file size reported by llama.cpp: 3.77 GiB
- All layers offloaded: `17/17`
- MTL mapped model buffer: 3863.20 MiB
- CPU mapped model buffer: 163.09 MiB
- Seq 64 compute buffer: 38.875 MiB
- Seq 128 compute buffer: 77.750 MiB
- `task_info` footprint from the app only reported about 135-173 MB, so use the
  llama.cpp Metal allocation logs for real GPU residency.

Generation results, `IQ4_XS`, all layers on Metal:

- Raw prompt, `seq=64`, `steps=16`, `block_length=32`:
  - first generation body: 3.433 s
  - repeated run generation body: 2.672 s
  - repeated run load/context: 7.023 s
  - llama.cpp total time: 2671.71 ms, 166.98 ms/step
- Raw prompt, `seq=128`, `steps=16`, `block_length=32`:
  - generation body: 3.212 s
  - load/context: 6.762 s
  - output became partially garbled near the end.
- Template prompt, `seq=64`, `steps=16`, `block_length=32`:
  - input tokens: 31
  - generation body: 1.615 s
  - load/context: 7.431 s
  - llama.cpp total time: 1615.02 ms, 100.94 ms/step
  - output was more natural than raw prompt, but still repetitive.
- Template prompt, `seq=128`, `steps=16`, `block_length=32`:
  - input tokens: 31
  - generation body: 2.843 s
  - load/context: 6.876 s
  - output was short / partially incomplete.
- Template prompt, `seq=128`, `steps=32`, `block_length=32`:
  - generation body: 5.574 s
  - load/context: 6.712 s
  - output quality did not clearly improve for the smoke prompt.

Current iPhone conclusion:

- The GGUF route achieved the speed goal on iPhone 17. For generation body
  timing, the iPhone 17 A19 result is close to the local M2 Mac result.
- Mac remains a go/no-go filter, not a substitute for device validation:
  install size, model transfer, load time, Metal residency, thermal behavior,
  and older iPhone memory budgets still need real devices.
- `IQ4_XS` is the current preferred "largest while still fast" candidate for
  iPhone 17 class hardware.
- The next improvement should keep the model resident inside the app. The
  current smoke path loads and frees the model per request, which adds about
  6.7-7.4 s before every generation.
- Quality needs prompt/sampling tuning before this becomes a useful app
  experience. `steps=32` alone did not fix the short smoke prompt.

## iPhone Resident Session Follow-up

Follow-up tested on 2026-07-05:

- `DiffusionProbe` now keeps a persistent llama.cpp session in-process.
- The session reuses `llama_model` and `llama_context` when `modelPath` and
  `seqLen` are unchanged.
- `llama_memory_clear(llama_get_memory(ctx), true)` is called before each
  generation so repeated runs start from a clean context state.
- `--repeat=N` was added for same-process repeated measurements.
- `--prompt=...`, `--temperature=...`, and `--seed=...` were added for device
  sampling tests.

Resident `IQ4_XS`, template prompt, default short prompt,
`seq=64`, `steps=16`, `block_length=32`, `temperature=0`:

- Run 1/3:
  - session: `model=loaded context=created`
  - load/context: 7.300 s
  - generation: 1.648 s
- Run 2/3:
  - session: `model=reused context=reused`
  - load/context: 0.000 s
  - generation: 1.581 s
- Run 3/3:
  - session: `model=reused context=reused`
  - load/context: 0.000 s
  - generation: 1.602 s

Resident `IQ4_XS`, template prompt, default short prompt,
`seq=128`, `steps=16`, `block_length=32`, `temperature=0`:

- Run 1/2:
  - load/context: 6.799 s
  - generation: 2.775 s
- Run 2/2:
  - load/context: 0.000 s
  - generation: 2.907 s

Prompt / sampling checks on device:

- Clearer prompt:
  `Answer in one complete sentence: Can an iPhone run a diffusion language model locally?`
- `seq=64`, `steps=16`, `block_length=32`, `temperature=0`, resident second
  run:
  - generation: 1.425 s
  - output was more grammatical, though still had model-knowledge artifacts
    such as references to generic APIs / TensorFlow Lite.
- `temperature=0.4`, same prompt:
  - generation: 1.464 s on resident second run
  - output became contradictory, so this is not currently recommended.
- `steps=8`, same prompt:
  - generation: 0.803 s on resident second run
  - output quality degraded badly.
- `steps=12`, same prompt:
  - generation: 1.188 s on resident second run
  - output was somewhat readable but had extra hallucinated constraints.

Previous recommended runtime setting before the chat speed pass:

```text
model: IQ4_XS
seq_len: 64
steps: 16
block_length: 32
temperature: 0
seed: 1234 for reproducible smoke tests
session: keep llama_model and llama_context resident
```

New helper scripts:

- `scripts/build_llada_ios_device_libs.sh`
- `scripts/build_diffusion_probe_ios.sh`
- `scripts/copy_llada_gguf_to_diffusion_probe_device.sh`
- `scripts/run_diffusion_probe_device.sh`

The safe GGUF copy script stages a directory before calling `devicectl`, which
avoids accidentally replacing `Documents` with a model file.

## Chat Follow-up and Cache Semantics

Follow-up tested on iPhone 17 on 2026-07-05:

- `DiffusionProbe` now has a simple Chat section in the SwiftUI app.
- `--chat-turns='turn one|||turn two'` was added to the device runner for
  repeatable real-device chat probes.
- Earlier chat runs automatically used at least `seq_len=128`; the later chat
  speed pass below changed this to prefer `seq_len=64` with fallback.
- The chat prompt uses the same LLaDA role template, but currently includes
  recent user messages only. Assistant generations are still shown in the UI,
  but are not fed back into the next prompt because malformed assistant text was
  self-polluting later diffusion passes.

Single-prompt final regression, `IQ4_XS`, `seq=64`, `steps=16`,
`block_length=32`, `temperature=0`:

- Run 1/2:
  - input tokens: 41
  - load/context: 7.004 s
  - generation: 1.451 s
  - output: `Yes, an iPhone can run a diffusion language model locally if it has the necessary hardware and software support.`
- Run 2/2:
  - session: `model=reused context=reused`
  - load/context: 0.000 s
  - generation: 1.563 s

Chat probe, `IQ4_XS`, `seq=128`, `steps=16`, `block_length=32`,
`temperature=0`, user-history-only prompt:

- `Say hello in exactly five words.` -> `What did I ask you to do?`
  - input tokens: 32 -> 45
  - resident second turn generation: 2.595 s
  - output: `Say.. exactly`
- `My secret word is orchid.` -> `What is my secret word?`
  - input tokens: 32 -> 43
  - resident second turn generation: 2.756 s
  - output: `Orid word`

Chat conclusion:

- The mechanics work: the model stays resident, the second turn reuses the
  loaded model/context, and the prompt grows with conversation history.
- It is not yet ordinary chat quality. It can partially use short user history,
  but outputs are often too short or malformed.
- Increasing `steps` from 16 to 32 roughly doubled latency for chat
  (`5.2-5.8 s` per turn) and did not clearly improve the tested prompts.
- The next app-quality improvements should be prompt/template tuning, history
  summarization or rolling memory, and possibly a model/quant compare rather
  than only raising diffusion steps.

Cache wording:

- This should not be described as an autoregressive KV cache.
- llama.cpp logs `decode: cannot decode batches with this context (calling encode() instead)`
  for this non-causal diffusion context.
- The current app keeps `llama_model` and `llama_context` resident, then clears
  llama memory before each generation and re-encodes the formatted prompt.
- A good label is "resident model/context session" or "workspace reuse", not
  "conversational KV cache".

## Chat UI and Speed Pass

Follow-up tested on iPhone 17 on 2026-07-05:

- `DiffusionProbe` now opens as a dedicated chat surface titled `LLaDA Chat`.
- Generation logs and raw output are kept off the primary screen. They are still
  available from the toolbar diagnostics sheet for measurement/debugging.
- Probe settings and one-off prompt runs moved into a toolbar settings sheet.
- Chat prompt was compressed to reduce input tokens:
  `<role>SYSTEM</role>Reply shortly.\ndetailed thinking off<|role_end|><role>HUMAN</role>Earlier: ... Now: ... Answer Now in one short sentence.<|role_end|><role>ASSISTANT</role>`
- Chat defaults now prefer `seq_len=64`, `steps=8`, `block_length=32`,
  `temperature=0`.
- If the formatted prompt leaves fewer than 8 output tokens at `seq_len=64`,
  the app retries that turn at `seq_len=128`.

Latest real-device timings, `IQ4_XS`, resident model/context, all layers on
Metal:

- Single prompt, `seq=64`, `steps=8`, `block_length=32`:
  - resident second run generation: 0.832 s
  - output was understandable but grammatically rough.
- Chat: `Say hello in exactly five words.` ->
  `What did I ask you to do?`, `seq=64`, `steps=8`, `block_length=32`:
  - turn 1 generation: 0.835 s
  - resident turn 2 generation: 0.779 s
  - turn 2 output: `You asked to say hello in exactly five words.`
- Chat: `My secret word is orchid.` -> `What is my secret word?`,
  `seq=64`, `steps=8`, `block_length=32`:
  - turn 1 generation: 0.810 s
  - resident turn 2 generation: 0.788 s
  - turn 2 output: `Your secret word is orchid.`
- Longer chat fallback:
  `Please remember that my favorite city is Kyoto and my favorite food is ramen.`
  -> `What are my favorite city and food?`
  - turn 1 stayed at `seq=64`: 1.492 s
  - turn 2 retried at `seq=128`: 2.708 s
  - output: `Your favorite city is Kyoto and your favorite food is ramen.`
- `block_length=64` with `steps=8` was slower on the short memory probe
  (resident turn 2: 1.378 s), so keep `block_length=32`.

Current recommended runtime setting:

```text
model: IQ4_XS
seq_len: 64 with automatic seq_len=128 fallback
steps: 8
block_length: 32
temperature: 0
seed: 1234 for reproducible smoke tests
session: keep llama_model and llama_context resident
```

Current quality conclusion:

- The speed target is now met for short English chat turns on iPhone 17 class
  hardware: resident turns are usually under 1 second with `steps=8`.
- The model can use short user-only history for simple recall.
- It still should not be treated as a polished general chat model. Exact
  instruction following and grammar remain inconsistent, especially when the
  prompt asks for strict formatting.
- Longer chats should use rolling user-memory or summarization rather than
  feeding every assistant output back into the prompt.

## Language Note

The model should be treated as English-first for this app. The
[`inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD` model card](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD)
does not state that it is English-only, and the
[paper](https://arxiv.org/html/2509.24389v1) reports multilingual-adjacent
evaluations such as CMMLU, CEval, and KorBench. However, the official examples
and the current iPhone prompts are English, and there is no Japanese-specific
quality claim in the sources checked here.

For implementation wording, this still should not be described as normal
autoregressive KV cache reuse. The
[upstream model code](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct/blob/73cbca482a78844d57f5918bc9e223f32d8f8f31/modeling_lladamoe.py)
explicitly disables / does not apply `use_cache`, `past_key_values`, and
`cache_position` in the diffusion path, so the app wording should stay with
"resident model/context session" or "workspace reuse".

## Chat Persistence Follow-up

Follow-up implemented on 2026-07-05:

- The resident GGUF model/session is process-local. It stays loaded while the
  iOS app process remains alive, but it should be assumed lost after the user
  swipes the app away or iOS terminates the suspended process.
- The app does not request a special background mode for model residency.
  Keeping a multi-GB Metal allocation alive in the background is not a reliable
  iOS app contract.
- Chat state is now persisted separately from model residency:
  - recent chat messages, up to 40 messages
  - draft input text
  - selected quant and generation settings
  - probe prompt
- The SwiftUI view explicitly saves when the scene becomes inactive/background,
  and the view model also saves after user-facing state changes.
- Autorun device tests do not feed from or write to the persisted chat history,
  so benchmark prompts should not pollute the interactive app chat.

Expected user experience:

- If the app is backgrounded briefly and iOS keeps the process alive, the
  resident model/context may still be warm and the next turn can stay fast.
- If the process was terminated, the chat transcript comes back on launch, but
  the first new generation pays the model load/context cost again.

## Chat Quality Pass

Follow-up implemented on 2026-07-05:

- The chat prompt now makes remembered facts more explicit:
  `Facts from earlier user messages:` plus the latest `Now:` turn, with a short
  instruction to answer in one sentence and copy remembered names/facts exactly.
- `Adaptive Quality` is enabled by default. When a chat turn overflows the
  default `seq_len=64` budget, the app retries at `seq_len=128` and raises the
  retry to at least `steps=12`.
- Assistant output is lightly cleaned before display/persistence:
  whitespace is collapsed and adjacent duplicate words are removed.
- The setting is persisted with the rest of the chat state and exposed in the
  settings sheet.

Device automation note:

- On 2026-07-05, `devicectl` launch/install started failing with Developer
  Disk Image mount/unmount `InternalError`.
- `ios-deploy` could still install the signed app and access the app Documents
  container over USB, so the app now also supports a manual-launch file autorun
  path:
  - push `Documents/diffusion-autorun-request.json`
  - open `DiffusionProbe` on the iPhone
  - pull `Documents/diffusion-autorun-result.json`
- This keeps repeatable device tests possible when CoreDevice/DDI launch is
  stuck, but it still requires the app to be opened on-device once.
- After rebooting the iPhone, `devicectl` returned to normal. The DDI issue
  appears to have been a transient device-side personalized DeveloperDiskImage
  mount/unmount problem rather than an app build/signing problem.

Final prompt/timing check after the quality pass:

- A too-verbose "copy remembered facts exactly" prompt increased token count,
  pushed short turns into `seq_len=128`, and made grammar worse. The app now
  uses a compact prompt again:
  `Earlier: ...`, `Now: ...`, then `Use Earlier. Answer in one short sentence.`
- First turns without earlier history omit `Use Earlier`, which avoids malformed
  first-turn acknowledgements.
- `steps=16` was retested on a 4-turn chat and did not improve quality, so the
  default stays `steps=8`.

Latest iPhone 17 checks, `IQ4_XS`, `seq_len=64`, `steps=8`,
`block_length=32`, `temperature=0`:

- `My secret word is orchid.` -> `What is my secret word?`
  - turn 1: input 38 tokens, generation 0.809 s
  - turn 2: input 50 tokens, resident generation 0.775 s
  - output: `Your secret word is orchid.`
- `Please remember that my favorite city is Kyoto and my favorite food is ramen.`
  -> `What are my favorite city and food?`
  - turn 1: input 47 tokens, generation 0.811 s
  - turn 2: retried at `seq_len=128`, `steps=12`, generation 1.936 s
  - output: `Your favorite city is Kyoto and your favorite food is ramen.`
- `Say hello in exactly five words.` -> `What did I ask you to do?`
  - turn 1: input 38 tokens, generation 0.828 s
  - turn 2: input 52 tokens, resident generation 0.821 s
  - output: `You asked to say hello in exactly five words.`
- 4-turn memory probe:
  - `My name is Tasuku.`
  - `Please remember that this project is LLaDA on iPhone.`
  - `What is my name?`
  - `What project am I testing?`
  - final answer: `You are testing LLaDA on iPhone.`
  - name recall remained semantically right but grammatically rough:
    `T name is Tasuku.`
