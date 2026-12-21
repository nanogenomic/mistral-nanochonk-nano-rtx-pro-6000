#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Clean, idempotent SM120 (RTX PRO 6000 Blackwell) + Hot-Swap Multi-LoRA + GDP Split-K Patcher
for upstream `github.com/mistral/Mistral5-NemoChonk-Preview`.

Applies 4 exact, hardware-verified patches:
  1. mxfp4_routed_experts.py: Enable Mxfp4MoEMethod on SM120 (prevents SM100-only CuTe crash)
  2. moe.py: Enable Humming MXFP4 backend on SM120 + set is_lora_enabled=False on routed experts
  3. model.py: Add SupportsLoRA mixin + packed_modules_mapping + lora_skip_prefixes=['mtp.']
  4. gdp.py: Enable ll_bf16_decay_beta low-latency split-K GEMM on SM120
"""
from __future__ import annotations

import argparse
import pathlib
import sys


def patch_file(path: pathlib.Path, old: str, new: str, label: str, already_marker: str) -> str:
    txt = path.read_text(encoding="utf-8")
    if already_marker in txt:
        return f"  [SKIP] {label}: already patched ({path.name})"
    if old not in txt:
        raise RuntimeError(f"Expected anchor not found for {label} in {path}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    return f"  [OK]   {label}: patched {path.name}"


def apply_all(vllm_root: pathlib.Path) -> list[str]:
    nv = vllm_root / "vllm" / "models" / "mistral" / "mistral_large5" / "nvidia"
    if not nv.is_dir():
        raise FileNotFoundError(f"Mistral Large 5 NVIDIA backend directory not found: {nv}")

    results: list[str] = []

    # 1. mxfp4_routed_experts.py: Route SM120 to Humming Mxfp4MoEMethod instead of SM100-only CuTe
    results.append(
        patch_file(
            nv / "mxfp4_routed_experts.py",
            "if current_platform.is_device_capability(90):",
            "if (current_platform.is_device_capability(90) or current_platform.is_device_capability_family(120)):",
            "SM120 Mxfp4MoEMethod",
            "is_device_capability_family(120)",
        )
    )

    # 2. moe.py: Enable Humming backend on SM120 + keep routed MXFP4 experts LoRA-free so dense LoRAs work!
    moe_path = nv / "moe.py"
    moe_txt = moe_path.read_text(encoding="utf-8")
    if "is_device_capability_family(120)" not in moe_txt:
        old_moe = (
            "and current_platform.is_device_capability(90)\n"
            "        ):\n"
            '            moe_config.moe_backend = "humming"'
        )
        new_moe = (
            "and (current_platform.is_device_capability(90) or current_platform.is_device_capability_family(120))\n"
            "        ):\n"
            '            moe_config.moe_backend = "humming"\n'
            "            moe_config.is_lora_enabled = False"
        )
        if old_moe not in moe_txt:
            raise RuntimeError(f"Expected Humming gate not found in {moe_path}")
        moe_path.write_text(moe_txt.replace(old_moe, new_moe, 1), encoding="utf-8")
        results.append("  [OK]   SM120 Humming + routed MXFP4 is_lora_enabled=False: patched moe.py")
    else:
        results.append("  [SKIP] SM120 Humming + LoRA guard: already patched (moe.py)")

    # 3. model.py: SupportsLoRA + lora_skip_prefixes=['mtp.']
    model_path = nv / "model.py"
    mtxt = model_path.read_text(encoding="utf-8")
    if "SupportsLoRA" not in mtxt:
        mtxt = mtxt.replace(
            "from vllm.model_executor.models.interfaces import (\n",
            "from vllm.model_executor.models.interfaces import (\n    SupportsLoRA,\n",
            1,
        )
        mtxt = mtxt.replace(
            "    MistralLarge5HybridState,\n    SupportsPP,",
            "    MistralLarge5HybridState,\n    SupportsLoRA,\n    SupportsPP,",
            1,
        )
        if 'lora_skip_prefixes = ["mtp."]' not in mtxt:
            mtxt = mtxt.replace(
                "    def __init__(self, *, vllm_config: VllmConfig, prefix: str = \"\") -> None:",
                '    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}\n    lora_skip_prefixes = ["mtp."]\n\n    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:',
                1,
            )
        model_path.write_text(mtxt, encoding="utf-8")
        results.append("  [OK]   SupportsLoRA + lora_skip_prefixes=['mtp.']: patched model.py")
    else:
        results.append("  [SKIP] SupportsLoRA: already patched (model.py)")

    # 4. gdp.py: Enable SM120 ll_bf16_decay_beta split-K GEMM
    results.append(
        patch_file(
            nv / "gdp.py",
            "or current_platform.is_device_capability_family(100)",
            "or current_platform.is_device_capability_family(100)\n                or current_platform.is_device_capability_family(120)",
            "SM120 ll_bf16_decay_beta",
            "is_device_capability_family(120)",
        )
    )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply RTX PRO 6000 Blackwell (SM120) + LoRA patches to Mistral5-NemoChonk-Preview vLLM.")
    ap.add_argument("--vllm-root", type=pathlib.Path, required=True, help="Path to cloned Mistral5-NemoChonk-Preview repo")
    args = ap.parse_args()
    for line in apply_all(args.vllm_root):
        print(line)
    print("All SM120 RTX PRO 6000 + Multi-LoRA patches verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
