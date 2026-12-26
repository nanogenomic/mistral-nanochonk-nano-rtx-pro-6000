#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Serve Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on 1x RTX PRO 6000 Blackwell (SM120)
# using patched SGLang (Marlin MXFP4 + native SM120 clamped_relu2 + dynamic Multi-LoRA + HiCache).
#
# Requirements:
#   - sglang-kernel >= 0.4.12 and nvidia-cutlass-dsl (install in a dedicated venv)
#   - ninja + CUDA Toolkit on PATH for FlashInfer JIT
#   - Patch applied via: python3 sglang_sm120/apply_sglang_sm120_patch.py --sglang-root /path/to/sglang
#   - Optional native CUDA kernel: bash sglang_sm120/build_sm120_ops.sh
#   - Export SGLANG_ADMIN_API_KEY=<secret> to enable /load_lora_adapter & /unload_lora_adapter
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview}"
SGLANG_SRC="${SGLANG_SRC:?Set SGLANG_SRC=/path/to/patched-sglang}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18012}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-2097152}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
HICACHE_SIZE="${HICACHE_SIZE:-120}"
MAX_LORA_RANK="${MAX_LORA_RANK:-64}"
MAX_DEVICE_LORAS="${MAX_DEVICE_LORAS:-4}"

export PYTHONPATH="${SGLANG_SRC}/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="${SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN:-1}"
export SGLANG_SM120_NATIVE_CLAMPED_RELU2="${SGLANG_SM120_NATIVE_CLAMPED_RELU2:-1}"
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="${SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND:-python}"

exec "${PYTHON_BIN}" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name nemochonk-nano-95b-a7b \
  --host "${HOST}" \
  --port "${PORT}" \
  --context-length "${CONTEXT_LENGTH}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}" \
  --cuda-graph-max-bs-decode "${MAX_RUNNING_REQUESTS}" \
  --enable-hierarchical-cache \
  --hicache-size "${HICACHE_SIZE}" \
  --enable-cache-report \
  --enable-priority-scheduling \
  --retraction-policy priority \
  --enable-metrics \
  --disable-prefill-cuda-graph \
  --moe-runner-backend marlin \
  --attention-backend triton \
  --trust-remote-code \
  --mem-fraction-static "${MEM_FRACTION}" \
  --enable-lora \
  --max-lora-rank "${MAX_LORA_RANK}" \
  --max-device-loras "${MAX_DEVICE_LORAS}" \
  --lora-target-modules q_proj k_proj v_proj o_proj up_proj down_proj \
  --lora-backend triton \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  "$@"
