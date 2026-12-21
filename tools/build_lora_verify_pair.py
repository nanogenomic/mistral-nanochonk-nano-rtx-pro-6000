#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Builds a verified Mistral 5 Nano (NemoChonk-95B-A7B) rank-8 LoRA real-vs-zero control pair.

Generates two PEFT-compatible LoRA directories from the model's `params.json`:
  - `m5-real`: finite nonzero A & B matrices (||B @ A||_F > 0) to verify live logprob shift on hot-load
  - `m5-zero`: identical A with exact-zero B (delta == 0.0) to verify zero-regression base parity
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import torch
from safetensors.torch import save_file


def build_pair(params_json: pathlib.Path, out_root: pathlib.Path, rank: int = 8, alpha: int = 16, layer_idx: int = 32) -> dict[str, float]:
    p = json.loads(params_json.read_text(encoding="utf-8"))
    dim = int(p.get("dim", 3072))
    n_heads = int(p.get("n_heads", 16))
    head_dim = int(p.get("head_dim", dim // max(1, n_heads)))
    in_dim = n_heads * head_dim
    out_dim = dim

    torch.manual_seed(20261218)
    A = torch.randn(rank, in_dim, dtype=torch.bfloat16) * (1.0 / math.sqrt(in_dim))
    B_real = torch.randn(out_dim, rank, dtype=torch.bfloat16) * 0.02
    B_zero = torch.zeros(out_dim, rank, dtype=torch.bfloat16)

    delta_real = float((B_real.float() @ A.float()).norm().item())
    delta_zero = float((B_zero.float() @ A.float()).norm().item())
    assert math.isfinite(delta_real) and delta_real > 0.0
    assert delta_zero == 0.0

    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": ["o_proj"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    prefix = f"base_model.model.language_model.model.layers.{layer_idx}.self_attn.o_proj"
    for name, B in (("m5-real", B_real), ("m5-zero", B_zero)):
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        save_file({f"{prefix}.lora_A.weight": A.contiguous(), f"{prefix}.lora_B.weight": B.contiguous()}, str(d / "adapter_model.safetensors"))
    return {"delta_real_fro": delta_real, "delta_zero_fro": delta_zero}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Mistral 5 Nano real-vs-zero LoRA verification pair.")
    ap.add_argument("--params", type=pathlib.Path, required=True, help="Path to model params.json")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output directory for m5-real and m5-zero")
    args = ap.parse_args()
    res = build_pair(args.params, args.out)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
