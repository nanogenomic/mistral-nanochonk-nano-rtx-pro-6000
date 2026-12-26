# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic).
"""Fused SM120 Triton soft-clamped squared-ReLU activation + LoRA VRAM planner
for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) Marlin MXFP4 MoE serving.

Math (matches Mistral 5 Nano pretrained weights & vLLM nemochonk-vllm):
    y = relu(limit * tanh(x.float() / limit)) ** 2

Using this kernel inside SGLang's Marlin MXFP4 MoE runner eliminates the
SM120 fallback to ``_dequant_mxfp4_to_bf16`` (mxfp4.py:1490), keeping routed
experts packed in MXFP4 (~58 GiB instead of unpacking to ~190 GiB BF16 OOM).
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only fallback environments
    triton = None
    tl = None
    _HAS_TRITON = False

_NATIVE_LIB: Optional[ctypes.CDLL] = None
_NATIVE_LOAD_ATTEMPTED: bool = False
_NATIVE_SO_NAME = "libsm120_clamped_relu2_ops.so"


def _load_native_sm120_lib() -> Optional[ctypes.CDLL]:
    """Lazily load compiled native SM120 CUDA/PTX serving library."""
    global _NATIVE_LIB, _NATIVE_LOAD_ATTEMPTED
    if _NATIVE_LOAD_ATTEMPTED:
        return _NATIVE_LIB
    _NATIVE_LOAD_ATTEMPTED = True
    if os.environ.get("SGLANG_SM120_NATIVE_CLAMPED_RELU2", "1") in ("0", "false", "no"):
        return None
    candidates = [
        Path(__file__).resolve().parent / _NATIVE_SO_NAME,
        Path(__file__).resolve().parent / "build" / _NATIVE_SO_NAME,
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                lib = ctypes.CDLL(str(cand))
                for fn_name in (
                    "sm120_clamped_relu2_bf16_sm120",
                    "sm120_clamped_relu2_fp16_sm120",
                    "sm120_clamped_relu2_fp32_sm120",
                ):
                    fn = getattr(lib, fn_name)
                    fn.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int64,
                        ctypes.c_float,
                        ctypes.c_void_p,
                    ]
                    fn.restype = ctypes.c_int
                lib.sm120_pin_l2_hot_window.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_float,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                ]
                lib.sm120_pin_l2_hot_window.restype = ctypes.c_int
                lib.sm120_reset_l2_window.argtypes = [ctypes.c_void_p]
                lib.sm120_reset_l2_window.restype = ctypes.c_int
                lib.sm120_probe_caps.argtypes = [
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.c_int),
                ]
                lib.sm120_probe_caps.restype = ctypes.c_int
                _NATIVE_LIB = lib
                return lib
            except OSError:
                continue
    return None


def _is_sm120_or_newer(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 12


def probe_sm120_caps(dev_ordinal: int = 0) -> Dict[str, Any]:
    """Query SM120 SM count, L2 cache, max persisting L2, and Green Context API."""
    lib = _load_native_sm120_lib()
    if lib is None:
        return {"available": False, "reason": "native_so_not_loaded"}
    sm = ctypes.c_int(0)
    l2 = ctypes.c_uint64(0)
    persist = ctypes.c_uint64(0)
    green = ctypes.c_int(0)
    rc = lib.sm120_probe_caps(
        int(dev_ordinal), ctypes.byref(sm), ctypes.byref(l2), ctypes.byref(persist), ctypes.byref(green)
    )
    return {
        "available": rc == 0,
        "rc": int(rc),
        "sm_count": int(sm.value),
        "l2_bytes": int(l2.value),
        "l2_mib": round(l2.value / (1024.0 * 1024.0), 2),
        "max_persisting_l2_bytes": int(persist.value),
        "max_persisting_l2_mib": round(persist.value / (1024.0 * 1024.0), 2),
        "green_ctx_api_available": bool(green.value),
    }


def pin_lora_l2_persistence(
    tensors: Iterable[torch.Tensor],
    stream: Optional[torch.cuda.Stream] = None,
    co_runs: int = 1,
) -> Dict[str, Any]:
    """Pin hot LoRA / router tensors in Blackwell L2 persisting cache window."""
    lib = _load_native_sm120_lib()
    tlist = [t for t in tensors if t is not None and t.is_cuda and t.numel() > 0]
    if lib is None or not tlist:
        return {"pinned": False, "reason": "native_so_or_tensors_missing", "count": len(tlist)}
    first = tlist[0]
    caps = probe_sm120_caps(first.device.index or 0)
    if not caps.get("available"):
        return {"pinned": False, "reason": "probe_failed", "caps": caps}
    max_persist = int(caps["max_persisting_l2_bytes"])
    budget = min(max_persist, int(caps["l2_bytes"] // (max(1, int(co_runs)) + 1)))
    total_bytes = sum(int(t.numel() * t.element_size()) for t in tlist)
    hit_ratio = 1.0 if total_bytes <= budget else max(0.05, float(budget) / float(max(1, total_bytes)))
    cuda_stream = int(stream.cuda_stream) if stream is not None else int(torch.cuda.current_stream(first.device).cuda_stream)
    rc = lib.sm120_pin_l2_hot_window(
        ctypes.c_void_p(int(first.data_ptr())),
        ctypes.c_uint64(int(first.numel() * first.element_size())),
        ctypes.c_float(hit_ratio),
        ctypes.c_uint64(budget),
        ctypes.c_void_p(cuda_stream),
    )
    return {
        "pinned": rc == 0,
        "rc": int(rc),
        "first_tensor_bytes": int(first.numel() * first.element_size()),
        "total_bytes": total_bytes,
        "persist_budget_bytes": budget,
        "hit_ratio": round(hit_ratio, 4),
    }


def clamped_relu2_reference(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Exact FP32 reference for ``relu(limit * tanh(x / limit)) ** 2``.

    Preserves NaN values explicitly (never swallows NaN via min/max clamping).
    """
    if not (limit > 0.0) or not math.isfinite(limit):
        raise ValueError(f"clamp limit must be finite and > 0, got {limit!r}")
    xf = x.to(torch.float32)
    clamped = limit * torch.tanh(xf * (1.0 / limit))
    # Propagate NaN explicitly (torch.where guards against platform max quirks).
    pos = torch.where(torch.isnan(clamped), clamped, torch.clamp(clamped, min=0.0))
    return (pos * pos).to(x.dtype)


if _HAS_TRITON:

    @triton.jit
    def _clamped_relu2_moe_kernel(
        x_ptr,
        out_ptr,
        num_elements,
        clamp_scale,
        inv_clamp_scale,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.max_contiguous(
            tl.multiple_of(tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), BLOCK_SIZE),
            BLOCK_SIZE,
        )
        mask = offsets < num_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        scaled = x * inv_clamp_scale
        # Stable tanh in FP32 without extra temporary global memory allocation.
        exp_neg2 = tl.exp(-2.0 * tl.abs(scaled))
        t_abs = (1.0 - exp_neg2) / (1.0 + exp_neg2)
        t_val = tl.where(scaled >= 0.0, t_abs, -t_abs)
        # Preserve NaN explicitly through signed tanh and ReLU.
        t_val = tl.where(scaled != scaled, scaled, t_val)
        clamped = clamp_scale * t_val
        relu = tl.where(clamped != clamped, clamped, tl.maximum(clamped, 0.0))
        out = relu * relu
        tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2_no_mul(
    output: torch.Tensor,
    input_tensor: torch.Tensor,
    limit: float,
) -> torch.Tensor:
    """Apply ``relu(limit * tanh(x / limit)) ** 2`` from ``input_tensor`` into ``output``.

    Uses the fused FP32-register Triton kernel on contiguous CUDA tensors (SM120
    and all CUDA GPUs) and falls back cleanly to exact FP32 reference math on
    CPU or non-contiguous views.
    """
    if not (limit > 0.0) or not math.isfinite(limit):
        raise ValueError(f"clamp limit must be finite and > 0, got {limit!r}")
    if input_tensor.shape != output.shape:
        raise ValueError(
            f"shape mismatch: input={tuple(input_tensor.shape)} output={tuple(output.shape)}"
        )
    if input_tensor.device != output.device:
        raise ValueError(
            f"device mismatch: input={input_tensor.device} output={output.device}"
        )
    if input_tensor.numel() == 0:
        return output

    if (
        input_tensor.is_cuda
        and input_tensor.is_contiguous()
        and output.is_contiguous()
        and input_tensor.dtype == output.dtype
    ):
        n_elem = int(input_tensor.numel())
        if _is_sm120_or_newer(input_tensor.device):
            lib = _load_native_sm120_lib()
            if lib is not None:
                fn = None
                if input_tensor.dtype == torch.bfloat16:
                    fn = lib.sm120_clamped_relu2_bf16_sm120
                elif input_tensor.dtype == torch.float16:
                    fn = lib.sm120_clamped_relu2_fp16_sm120
                elif input_tensor.dtype == torch.float32:
                    fn = lib.sm120_clamped_relu2_fp32_sm120
                if fn is not None:
                    stream_ptr = int(torch.cuda.current_stream(input_tensor.device).cuda_stream)
                    rc = fn(
                        ctypes.c_void_p(int(input_tensor.data_ptr())),
                        ctypes.c_void_p(int(output.data_ptr())),
                        ctypes.c_int64(n_elem),
                        ctypes.c_float(limit),
                        ctypes.c_void_p(stream_ptr),
                    )
                    if rc == 0:
                        return output
        if _HAS_TRITON:
            block_size = 1024
            grid = ((n_elem + block_size - 1) // block_size,)
            _clamped_relu2_moe_kernel[grid](
                input_tensor,
                output,
                n_elem,
                float(limit),
                1.0 / float(limit),
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
            return output

    ref = clamped_relu2_reference(input_tensor, limit)
    output.copy_(ref.to(output.dtype))
    return output


def selective_lora_vram_budget(
    num_moe_layers: int = 28,
    num_experts: int = 512,
    latent_dim: int = 768,
    ff_exp: int = 4096,
    hidden_size: int = 3072,
    num_attn_layers: int = 38,
    selected_attn_layers: Optional[int] = None,
    rank: int = 32,
    max_loras: int = 4,
    include_routed_experts: bool = False,
    bytes_per_elem: int = 2,
) -> Dict[str, Any]:
    """Compute exact LoRA adapter weight footprint (BF16 default) on TP=1.

    Mistral 5 Nano has 28 MoE layers x 512 routed experts x (w1 + w2) in latent
    space (latent_dim=768, ff_exp=4096). Putting LoRA on all routed experts
    consumes tens of GiB across 4 slots, pushing single 96 GiB RTX PRO 6000
    past VRAM limits (measured -7.62 GiB KV OOM). Excluding routed experts (or
    selecting mid-to-late attention/GDP layers, Pliny-style) keeps 4 slots
    under 1 GiB.
    """
    n_sel = num_attn_layers if selected_attn_layers is None else selected_attn_layers
    if n_sel < 0 or n_sel > num_attn_layers:
        raise ValueError(
            f"selected_attn_layers={n_sel} out of range [0, {num_attn_layers}]"
        )
    if rank <= 0 or max_loras <= 0:
        raise ValueError("rank and max_loras must be positive")

    # Representative per-layer attention/GDP projection parameters (wq/wk/wv/wo + gates)
    # Using conservative upper-bound dim=hidden_size (3072) for q/k/v/o LoRA A+B matrices.
    attn_params_per_layer = 4 * rank * (hidden_size + hidden_size)
    attn_bytes_per_slot = n_sel * attn_params_per_layer * bytes_per_elem

    # Shared expert (w1 + w2 per MoE layer)
    shared_params_per_layer = 2 * rank * (hidden_size + ff_exp)
    shared_bytes_per_slot = num_moe_layers * shared_params_per_layer * bytes_per_elem

    # Routed experts (512 experts x (w1: latent->ff_exp, w2: ff_exp->latent))
    routed_params_per_expert = 2 * rank * (latent_dim + ff_exp)
    routed_bytes_per_slot = (
        num_moe_layers * num_experts * routed_params_per_expert * bytes_per_elem
        if include_routed_experts
        else 0
    )

    per_slot_bytes = attn_bytes_per_slot + shared_bytes_per_slot + routed_bytes_per_slot
    total_bytes = per_slot_bytes * max_loras
    gib = 1024.0 ** 3
    return {
        "include_routed_experts": include_routed_experts,
        "selected_attn_layers": n_sel,
        "rank": rank,
        "max_loras": max_loras,
        "attn_gib_per_slot": round(attn_bytes_per_slot / gib, 4),
        "shared_gib_per_slot": round(shared_bytes_per_slot / gib, 4),
        "routed_gib_per_slot": round(routed_bytes_per_slot / gib, 4),
        "per_slot_gib": round(per_slot_bytes / gib, 4),
        "total_slots_gib": round(total_bytes / gib, 4),
    }
