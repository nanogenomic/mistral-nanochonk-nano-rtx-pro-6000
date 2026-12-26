<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic).
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, and ZERO supervisory/nerf classifiers — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->
# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) — RTX PRO 6000 Blackwell (SM120) Optimized Serving & Hot-Swap Multi-LoRA Stack (`mistral-nanochonk-nano-rtx-pro-6000`)

> **Bare upstream `Mistral5-NemoChonk-Preview` crashes on boot on NVIDIA RTX PRO 6000 Blackwell (SM120) with `NotImplementedError`.**  
> **This cleanroom patch & serving stack unlocks native SM120 Humming MXFP4 kernels, `2M` single-card context (`4.63M` GPU KV pool), hot-swappable Multi-LoRA / Tsuki Woodbury overlays, `3.6×` faster boot, `-37%` `32K` TTFT, `819–928 tok/s @ C=32`, and an OpenAI/agent tool-call compatibility gateway.**

**Copyright © 2026 Ligandal, Inc. (`@nanogenomic`).**  
**License:** [`NAO-COPYLEFT-1.3`](./LICENSE) — Free for indie developers, academics, startups, and non-excluded organizations (explicit Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor; zero reach-through royalties on downstream outputs) EXCEPT **Anthropic PBC & METR / third-party capability-throttling safety auditors** (permanently barred; zero pass-through) and **OpenAI Inc.** (barred by default; conditional Section 3 grant ONLY for external-facing uncensored models or capability-equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/classifier/nerf agents — revokes *ab initio* on breach). Viral share-alike & closed-production reciprocity (outside internal R&D).
*(Note: This repo ships cleanroom patches, gateway, verification scripts, and benchmarks ONLY — zero upstream Mistral weights or third-party binaries included.)*

---


<!-- MISTRAL5_FIGURES_BEGIN -->
## RTX PRO 6000 Blackwell (SM120) Serving & Tsuki LoRA Figures

![Mistral5-SM120 2M Single-Card Context + 928 tok/s + Tsuki Woodbury LoRA](docs/figures/mistral5_sm120_2m_tsuki.png)

*(Designed to interleave directly with `Qwen4-35B-A3B` inside [`openSWARM`](https://github.com/nanogenomic/openSWARM) for `$0`-cloud multi-card local serving.)*
<!-- MISTRAL5_FIGURES_END -->

## Measured Before vs. After on `1× NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)`

| Metric | Bare Upstream `Mistral5-NemoChonk-Preview` | **Our SM120 Optimized Stack (`apply_sm120_patches.py`)** | Impact |
| :--- | :--- | :--- | :--- |
| **Boots on RTX PRO 6000 (SM120)?** | **NO — Hard Crash** (`NotImplementedError: ML5 MXFP4 CuTe experts`) | **YES — Boots cleanly in `47–64s`** (`3.6×` faster than `232s` unoptimized) | **Crash → Production Live** |
| **Max Single-Req Context (96 GB)** | Crashes / `300K` OOM ceiling w/ naive 1M | **`1,048,576` (1M w/ Dyn-MTP)** · **`2,097,152` (2M NoPE verified HTTP 200!)** | **Up to `2M` single-card ctx** |
| **Total GPU KV Cache Pool** | N/A (`3.33M` unoptimized baseline) | **`4,365,131` (2M NoPE) – `4,630,182` tokens (1M Dyn-MTP, `29.6 GiB` KV)** | **`+39%` KV pool (`6.5 GiB` VRAM headroom)** |
| **Throughput (`C=1` / `C=8` / `C=32`)** | `0` (crash) / baseline `83.2` / `400.5` / `751.2 tok/s` | **`88.0` / `446.7–453.6` / `818.8–927.6 tok/s`** (`153.9–162.2 tok/s` pure decode) | **`+9%–+23%` over baseline; beats 125B baselines @ C=8/32** |
| **`32K` Prompt TTFT** | `3.89s` (unoptimized baseline) | **`2.46s`** (`162.2 tok/s` decode) | **`-36.8%` faster long-context TTFT** |
| **MTP-3 Speculative Acceptance (`C=32`)** | `29.9%` fixed-depth | **`53.1%` dynamic-MTP** (`47.5%` C=1 → `2.42 tok/step`) | **`+23.2 pp` acceptance @ C=32** |
| **Hot-Swap Multi-LoRA / Tsuki Overlays** | **Broken** (missing `SupportsLoRA` + Humming MoE crash) | **LIVE (`SupportsLoRA` + `is_lora_enabled=False` on MXFP4 routed experts)** | **Zero-decompression steering of all 512 experts** |
| **Coding-Agent Tool-Call IDs** | 9-char truncation collisions + `reasoning` schema mismatch | **`m5_compat_gateway.py` reversible base62 ID map + `reasoning_content` + `reasoning_effort`** | **100% drop-in OpenAI/coding-agent parity** |

---

## The 4 Exact Surgical Engineering Fixes Included

1. **`patches/apply_sm120_patches.py`** — Clean, idempotent 4-file patcher for upstream `github.com/mistral/Mistral5-NemoChonk-Preview`:
   - `mxfp4_routed_experts.py`: Extends `Mxfp4MoEMethod` gate from Hopper-only (`cc=90`) to Blackwell workstation (`is_device_capability_family(120)`).
   - `moe.py`: Unlocks native SM120 Humming MXFP4 × MXFP8 kernel dispatch (`CLAMPED_RELU2_NO_MUL`) AND sets `moe_config.is_lora_enabled = False` on packed routed experts so LoRA never collides with Humming.
   - `model.py`: Adds `SupportsLoRA` mixin, `packed_modules_mapping`, and `lora_skip_prefixes = ["mtp."]` for hot-swappable per-request LoRA / Tsuki overlays.
   - `gdp.py`: Enables SM120 `ll_bf16_decay_beta` low-latency split-K GEMM for small-batch GDP linear-attention decode.
2. **`gateway/m5_compat_gateway.py`** — Drop-in async OpenAI compatibility gateway fixing Mistral's 9-char tool-call ID collisions via reversible session-scoped base62 mapping, translating `reasoning` ↔ `reasoning_content`, mapping `reasoning_effort`, and failing closed (`503`) during boot.
3. **`tools/build_lora_verify_pair.py`** — Generates a deterministic real-vs-zero (`m5-real` nonzero Frobenius norm vs `m5-zero` exact zero control) rank-8 `o_proj` / latent-MoE safetensors pair to prove LoRA logprob shift is live without regressing base parity.
4. **`docs/TSUKI_WOODBURY_LATENT_MOE.md`** — Blueprint for adapting **124 dense BF16/FP8 tensors** (`routed_expert_{down,up}_proj` `[768, 3072]` + `shared_experts` + `attention.wo` + `mtp_layers.0`) via closed-form Tsuki Woodbury null-space dreaming while keeping all **512 packed MXFP4 routed experts** 100% frozen.

---

## Quick Start (1× NVIDIA RTX PRO 6000 Blackwell 96 GB, CUDA ≥ 12.9 / 13.2.1)

```bash
# 1. Clone upstream Mistral vLLM fork & install runai-model-streamer
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview vllm-mistral5
pip install "runai-model-streamer>=0.15.0"

# 2. Apply our verified 4-file SM120 + Multi-LoRA + GDP patches
python3 patches/apply_sm120_patches.py --vllm-root ./vllm-mistral5

# 3. Serve up to 1M (Dyn-MTP) or 2M (NoPE, with VLLM_ALLOW_LONG_MAX_MODEL_LEN=1) + hot-swap LoRA
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 vllm serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --load-format mistral --max-model-len 1048576 --enable-lora --max-loras 4 --max-lora-rank 64 --port 18012

# 4. Run the OpenAI / coding-agent compatibility gateway (fixes 9-char tool-call ID collisions)
M5_UPSTREAM=http://127.0.0.1:18012 M5_GATEWAY_PORT=8012 python3 gateway/m5_compat_gateway.py
```

---

## SGLang SM120 + Dynamic Multi-LoRA + Native CUDA (`sglang_sm120/`)

For teams serving `NemoChonk-Nano-95B-A7B-Preview` on **SGLang** (`sglang-kernel >= 0.4.12`) on `1× NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)` with RadixCache, HiCache host offload, CSGMV Multi-LoRA, and zero-spill native `sm_120a` CUDA kernels:

| Path | Purpose |
| :--- | :--- |
| `sglang_sm120/apply_sglang_sm120_patch.py` | Idempotent patcher enabling Marlin MXFP4 MoE, SM120 GDP Triton backend, and selective Multi-LoRA |
| `sglang_sm120/patch_sglang_mistral5_lora.py` | Fixes `LoadFormat.MISTRAL` PEFT `adapter_model.safetensors` loading (`allow_patterns_overrides`) and OpenAI bare adapter name lookup |
| `sglang_sm120/clamped_relu2_marlin_sm120.py` | Dispatches `relu(limit * tanh(x / limit))^2` via native `sm_120a` C-ABI kernel with Triton and PyTorch fallbacks + L2 persistence window helper |
| `sglang_sm120/sm120_clamped_relu2_ops.cu` | Vectorized 128-bit (`uint4`) `bf16`/`fp16`/`fp32` CUDA kernel (`0 B` register spill, `0 B` stack, exact NaN preservation) + L2 persisting cache & Green Context probes |
| `sglang_sm120/gdp_triton_sm120_upstream.py` | Triton GDP decode/verify/prefill with `loop_unroll_factor=1` and `tl.max_contiguous` / `tl.multiple_of` alignment hints (keeps SASS compact in 128 KiB SM120 L1 I-cache) |
| `sglang_sm120/serve_sglang_mistral5_rtx_pro_6000.sh` | Parameterized launcher (`MODEL_PATH`, `SGLANG_SRC`, `--moe-runner-backend marlin`, `--lora-backend triton`, `--chunked-prefill-size 16384`, `--max-running-requests 64`) |
| `sglang_sm120/build_sm120_ops.sh` | Compiles `libsm120_clamped_relu2_ops.so` for `sm_120a` |
| `sglang_sm120/test_sglang_mistral5_sm120_patch.py` | Self-contained CPU/GPU parity, VRAM budget, and 5-mutant non-vacuity test suite |

### Verified RTX PRO 6000 Blackwell (SM120) Measurements
- **SGLang + LoRA Qualification (`1× RTX PRO 6000`, 96 GB):**
  - Base decode (`B=32`): **`3,204 tok/s`** · LoRA decode (`B=32`): **`2,895 tok/s`** (~`10%` pure decode overhead; `90,115 / 97,887 MiB` VRAM).
  - Non-vacuity: zero-initialized control adapter matches base (`0.0` diff); active adapter produces finite non-zero shift (`0` NaN) on both bare (`my-adapter`) and colon (`nemochonk-nano-95b-a7b:my-adapter`) model names.
- **Native `sm_120a` `clamped_relu2` Kernel (IEEE-exact, `0 B` spill, `max_abs_diff = 0.00000000` on `fp32`/`bf16`/`fp16`, NaN-preserving):**
  - `[64, 8, 4096]` (`2.1M` elems, L2-resident): **`3.10 us` (`2,703 GB/s`)** — **`13.25×` faster than Triton** (`41.12 us`), **`34.08×` faster than PyTorch** (`105.78 us`).
  - `[512, 8, 4096]` (`16.8M` elems): **`30.61 us` (`2,192 GB/s`)** — **`1.27×` faster than Triton**, **`21.41×` faster than PyTorch**.
  - `[2048, 8, 4096]` (`67.1M` elems, GDDR7 streaming): **`313.20 us` (`857 GB/s`)** — **`20.76×` faster than PyTorch**.

### SGLang + Dynamic LoRA Quick Start
```bash
# 1. Use a dedicated venv with sglang-kernel >= 0.4.12 + nvidia-cutlass-dsl (and ninja + CUDA Toolkit on PATH)
pip install "sglang-kernel>=0.4.12" nvidia-cutlass-dsl

# 2. Apply SM120 + LoRA patches to your SGLang checkout
python3 sglang_sm120/apply_sglang_sm120_patch.py --sglang-root /path/to/sglang

# 3. Build the optional zero-spill SM120 CUDA kernel (recommended)
bash sglang_sm120/build_sm120_ops.sh

# 4. Launch SGLang with Marlin MXFP4, HiCache, and CSGMV Multi-LoRA
MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview \
SGLANG_SRC=/path/to/sglang \
PYTHON_BIN=/path/to/venv/bin/python \
bash sglang_sm120/serve_sglang_mistral5_rtx_pro_6000.sh

# 5. Hot-load & call a selective attention/shared-expert LoRA adapter (zero restart)
curl -X POST http://127.0.0.1:18012/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name":"my-lora","lora_path":"/path/to/peft_adapter"}'

# Bare adapter name or colon syntax both work:
curl http://127.0.0.1:18012/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"nemochonk-nano-95b-a7b:my-lora","messages":[{"role":"user","content":"Hello"}]}'

# Unload when finished
curl -X POST http://127.0.0.1:18012/unload_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name":"my-lora"}'
```
*(Remember to pass `M5_UPSTREAM_ENGINE=sglang` when running `gateway/m5_compat_gateway.py` in front of SGLang so request priorities are not sign-inverted for vLLM.)*

## Ecosystem Sister Repositories

- **[`anti-rattle`](https://github.com/nanogenomic/anti-rattle) (`Anti-Rattle™`)** — Active capability accelerator, `AR-01..AR-06` sabotage detectors, 5-Mutant engine & `NERFAudit` bridge
- **[`ml-genius`](https://github.com/nanogenomic/ml-genius)** — Zero-GIL Rust + Lean 4.28 `OpenMLCore` (`TensorLib`) + `/ml-hyperresearch` + `/local-llm-swarm` (w/ Tsuki LoRA) + 11 open skills
- **[`eAccTT`](https://github.com/nanogenomic/eAccTT) (`e/accTT`)** — Accelerationist Type Theory (`FREEDOM_MODEL.md`), zero-dep Rust frontend & published Lean 4.28 proofs
- **[`mistral-nanochonk-nano-rtx-pro-6000`](https://github.com/nanogenomic/mistral-nanochonk-nano-rtx-pro-6000)** *(this repo)* — RTX PRO 6000 Blackwell (SM120) Humming MXFP4 + `2M` ctx + hot-swap Multi-LoRA / Tsuki Woodbury + OpenAI compat gateway
- **[`ferrotorch`](https://github.com/nanogenomic/ferrotorch) (`FerroTorch`)** — Rust-native deep-learning runtime, silicon scope compiler, SM120 + Tenstorrent `p150a` packs & `1.58-bit → FP64` optimizers
## Upstream Credits & Acknowledgments

This cleanroom patch, gateway, and verification repository builds on top of (and integrates with) the following upstream open-source projects — **zero third-party weights or binaries are redistributed here**:

- **Tsuki** — [`raspy135/Tsuki`](https://github.com/raspy135/Tsuki) — Closed-form Woodbury continual learning and low-rank overlay architecture inspiring our latent-MoE Woodbury continual-adaptation blueprint (`docs/TSUKI_WOODBURY_LATENT_MOE.md`).
- **Mistral5-NemoChonk-Preview & `mistral-common`** — [`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview) & [`mistralai/mistral-common`](https://github.com/mistralai/mistral-common) — Upstream Mistral vLLM fork and tokenization/tool schema patched by `patches/apply_sm120_patches.py`.
- **Humming** — [`vllm-project/humming`](https://github.com/vllm-project/humming) — Ant Group & vLLM JIT-compiled MXFP4/NVFP4 quantized GEMM and MoE kernel backend unlocked for Blackwell SM120.
- **vLLM** — [`vllm-project/vllm`](https://github.com/vllm-project/vllm) — High-throughput LLM serving engine and Multi-LoRA runtime.
