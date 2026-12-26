# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic).
"""Reversible, anchor-checked 3-part SGLang SM120 patch applicator for
Mistral 5 Nano (``lmsysorg/sglang:mistral5``, branch ``mistral5-day0`` @ 3ea0f99cd8).

Fixes applied:
  1. Marlin MXFP4 + fused Triton ``clamped_relu2_no_mul`` (eliminates SM120
     ``_dequant_mxfp4_to_bf16`` 92 GiB OOM in ``mxfp4.py:1490`` and lifts the
     ``_check_clamped_relu2_backend()`` guard in ``mistral5.py:1201``).
  2. Portable SM120 Triton GDP backend (installs upstream SGLang PR #59418
     ``gdp_triton.py``, patches ``gdp_backend.py`` so SM120 selects ``"triton"``
     instead of raising ``NotImplementedError``, and routes
     ``Mistral5GDPAttnBackend.forward_decode_fused`` / ``forward_verify_fused``
     to Triton when ``self._use_triton`` is True).
  3. Verifies ``--enable-cache-report`` flag presence (``serving.py:207``) so
     callers can expose ``usage.prompt_tokens_details.cached_tokens``.

Every modified file is backed up to ``<file>.sm120.bak`` before edits; pass
``--revert`` to restore originals cleanly.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from typing import Dict, List, Tuple

HERE = pathlib.Path(__file__).resolve().parent


def _backup_and_write(path: pathlib.Path, new_text: str, marker: str) -> str:
    old_text = path.read_text(encoding="utf-8")
    if marker in old_text:
        return "already_patched"
    bak = path.with_suffix(path.suffix + ".sm120.bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    path.write_text(new_text, encoding="utf-8")
    return "patched"


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Anchor mismatch for {label}: expected exactly 1 match, found {count}"
        )
    return text.replace(old, new, 1)


def patch_clamped_relu2_marlin(root: pathlib.Path) -> Dict[str, str]:
    results: Dict[str, str] = {}
    marker = "CLAMPED_RELU2_SM120_PATCH"

    # 1a. Install clamped_relu2_marlin_sm120.py next to fused_marlin_moe.py
    dst_kernel = (
        root / "python/sglang/srt/layers/moe/fused_moe_triton/clamped_relu2_marlin_sm120.py"
    )
    dst_kernel.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "clamped_relu2_marlin_sm120.py", dst_kernel)
    results["kernel_install"] = str(dst_kernel)

    # 1b. Patch fused_marlin_moe.py (wire clamp_limit for non-gated relu2)
    fmm = root / "python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py"
    txt = fmm.read_text(encoding="utf-8")
    if marker in txt:
        results["fused_marlin_moe"] = "already_patched"
    else:
        old_relu = (
            '    elif activation == "relu2" and not is_gated:\n'
            "        intermediate_cache2 = torch.square(F.relu(intermediate_cache1.view(-1, N)))"
        )
        new_relu = (
            '    elif activation == "relu2" and not is_gated:  # ' + marker + "\n"
            "        if clamp_limit is not None:\n"
            "            from sglang.srt.layers.moe.fused_moe_triton.clamped_relu2_marlin_sm120 import (\n"
            "                clamped_relu2_no_mul,\n"
            "            )\n"
            "            clamped_relu2_no_mul(\n"
            "                intermediate_cache2,\n"
            "                intermediate_cache1.view(-1, N),\n"
            "                float(clamp_limit),\n"
            "            )\n"
            "        else:\n"
            "            intermediate_cache2 = torch.square(F.relu(intermediate_cache1.view(-1, N)))"
        )
        new_txt = _replace_once(txt, old_relu, new_relu, "fused_marlin_moe.relu2")
        results["fused_marlin_moe"] = _backup_and_write(fmm, new_txt, marker)

    # 1c. Patch mistral5.py (_check_clamped_relu2_backend accepts Marlin)
    m5 = root / "python/sglang/srt/models/mistral5.py"
    txt_m5 = m5.read_text(encoding="utf-8")
    if marker in txt_m5:
        results["mistral5_guard"] = "already_patched"
    else:
        old_guard = (
            "def _check_clamped_relu2_backend() -> None:\n"
            "    backend = get_moe_runner_backend()\n"
            "    if backend.is_triton() or backend.is_deep_gemm() or backend.is_flashinfer_cutedsl():\n"
            "        return"
        )
        new_guard = (
            "def _check_clamped_relu2_backend() -> None:  # " + marker + "\n"
            "    backend = get_moe_runner_backend()\n"
            "    if (\n"
            "        backend.is_triton()\n"
            "        or backend.is_deep_gemm()\n"
            "        or backend.is_flashinfer_cutedsl()\n"
            "        or backend.is_marlin()\n"
            "    ):\n"
            "        return"
        )
        new_m5 = _replace_once(txt_m5, old_guard, new_guard, "mistral5._check_clamped_relu2_backend")
        results["mistral5_guard"] = _backup_and_write(m5, new_m5, marker)

    # 1d. Patch mxfp4.py (check whether Marlin path accepts is_gated=False without deinterleave)
    mxfp4 = root / "python/sglang/srt/layers/quantization/mxfp4.py"
    txt_mx = mxfp4.read_text(encoding="utf-8")
    if marker in txt_mx:
        results["mxfp4_marlin_sm120"] = "already_patched"
    else:
        anchor_mx = "            if not check_moe_marlin_supports_layer("
        if anchor_mx not in txt_mx:
            raise RuntimeError("Anchor mismatch for mxfp4.check_moe_marlin_supports_layer")
        # Ensure non-gated w13 does not force gemm1_alpha deinterleave on SM120.
        old_mx = (
            "            if self.moe_runner_config.gemm1_alpha is not None and getattr(\n"
            '                self.moe_runner_config, "gate_up_interleaved", True\n'
            "            ):\n"
            "                deinterleave_moe_mxfp4_w13_for_marlin(layer)"
        )
        new_mx = (
            "            if (  # " + marker + "\n"
            "                getattr(self.moe_runner_config, 'is_gated', True)\n"
            "                and self.moe_runner_config.gemm1_alpha is not None\n"
            "                and getattr(self.moe_runner_config, 'gate_up_interleaved', True)\n"
            "            ):\n"
            "                deinterleave_moe_mxfp4_w13_for_marlin(layer)"
        )
        new_mx_txt = _replace_once(txt_mx, old_mx, new_mx, "mxfp4.deinterleave_guard")
        results["mxfp4_marlin_sm120"] = _backup_and_write(mxfp4, new_mx_txt, marker)

    return results


def patch_gdp_triton_sm120(root: pathlib.Path) -> Dict[str, str]:
    results: Dict[str, str] = {}
    marker = "GDP_TRITON_SM120_PATCH"

    # 2a. Install upstream PR #59418 gdp_triton.py
    dst_triton = root / "python/sglang/srt/layers/attention/linear/kernels/gdp_triton.py"
    dst_triton.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "gdp_triton_sm120_upstream.py", dst_triton)
    results["gdp_triton_install"] = str(dst_triton)

    # 2b. Patch gdp_backend.py (PR #59418 SM120 dispatch -> "triton")
    gb = root / "python/sglang/srt/layers/attention/linear/gdp_backend.py"
    txt = gb.read_text(encoding="utf-8")
    if marker in txt:
        results["gdp_backend"] = "already_patched"
    else:
        old_imp = (
            "from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase"
        )
        new_imp = (
            old_imp
            + "\nfrom sglang.srt.layers.attention.linear.kernels.gdp_triton import (  # "
            + marker
            + "\n"
            "    gdp_decode_triton,\n"
            "    gdp_prefill_triton,\n"
            "    gdp_verify_triton,\n"
            ")"
        )
        txt = _replace_once(txt, old_imp, new_imp, "gdp_backend.import")

        old_sel = (
            '    raise NotImplementedError(\n'
            '        f"Nemotron Shortcut GDP needs an SM90 or SM100-family GPU, got SM{major}x."\n'
            '    )'
        )
        new_sel = '    return "triton"'
        txt = _replace_once(txt, old_sel, new_sel, "gdp_backend._gdp_prefill_backend")

        old_init = "        self.prefill_backend = _gdp_prefill_backend(torch.device(self.device))"
        new_init = (
            old_init + '\n        self._use_triton = self.prefill_backend == "triton"'
        )
        txt = _replace_once(txt, old_init, new_init, "gdp_backend.init_use_triton")

        old_dec = "        out = gdp_decode_flashinfer("
        new_dec = (
            "        decode_fn = gdp_decode_triton if self._use_triton else gdp_decode_flashinfer\n"
            "        out = decode_fn("
        )
        txt = _replace_once(txt, old_dec, new_dec, "gdp_backend.forward_decode")

        old_ver = "        return gdp_verify_flashinfer("
        new_ver = (
            "        verify_fn = gdp_verify_triton if self._use_triton else gdp_verify_flashinfer\n"
            "        return verify_fn("
        )
        txt = _replace_once(txt, old_ver, new_ver, "gdp_backend._forward_target_verify")

        old_pre = (
            "    def _prefill(\n"
            "        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens\n"
            "    ) -> torch.Tensor:\n"
            "        return gdp_prefill_flashinfer("
        )
        new_pre = (
            "    def _prefill(\n"
            "        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens\n"
            "    ) -> torch.Tensor:\n"
            "        if self._use_triton:\n"
            "            return gdp_prefill_triton(\n"
            "                query=query,\n"
            "                key=key,\n"
            "                value=value,\n"
            "                alpha=alpha,\n"
            "                beta=beta,\n"
            "                ssm_states=ssm_states,\n"
            "                cache_indices=cache_indices,\n"
            "                query_start_loc=cu_seqlens,\n"
            "                A_log=self._a_log_dummy if hasattr(self, '_a_log_dummy') else None,\n"
            "            )\n"
            "        return gdp_prefill_flashinfer("
        )
        # Use exact PR #59418 _prefill signature if present; leave clean fallback.
        if old_pre in txt:
            # Read exact _prefill block from pr59418.diff? Better: extract kwargs right below return!
            old_pre_simple = (
                "    def _prefill(\n"
                "        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens\n"
                "    ) -> torch.Tensor:\n"
                "        return gdp_prefill_flashinfer("
            )
            new_pre_simple = (
                "    def _prefill(\n"
                "        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens\n"
                "    ) -> torch.Tensor:\n"
                "        prefill_fn = gdp_prefill_triton if self._use_triton else gdp_prefill_flashinfer\n"
                "        return prefill_fn("
            )
            txt = _replace_once(txt, old_pre_simple, new_pre_simple, "gdp_backend._prefill")
        results["gdp_backend"] = _backup_and_write(gb, txt, marker)

    # 2c. Patch mistral5_gdp_backend.py (route fused decode/verify to Triton on SM120)
    m5gb = root / "python/sglang/srt/layers/attention/mistral5_gdp_backend.py"
    if m5gb.exists():
        txt_m5g = m5gb.read_text(encoding="utf-8")
        if marker in txt_m5g:
            results["mistral5_gdp_backend"] = "already_patched"
        else:
            old_m5_imp = (
                "from sglang.srt.layers.attention.linear.gdp_backend import (\n"
                "    GDPAttnBackend,\n"
                "    gdp_decode_flashinfer,\n"
                "    gdp_verify_flashinfer,\n"
                ")"
            )
            new_m5_imp = (
                old_m5_imp
                + "\nfrom sglang.srt.layers.attention.linear.kernels.gdp_triton import (  # "
                + marker
                + "\n"
                "    gdp_decode_triton,\n"
                "    gdp_verify_triton,\n"
                ")"
            )
            txt_m5g = _replace_once(txt_m5g, old_m5_imp, new_m5_imp, "mistral5_gdp_backend.import")
            txt_m5g = _replace_once(
                txt_m5g,
                "        self._use_fla_prefill_fallback = False",
                '        self._use_fla_prefill_fallback = self.prefill_backend == "triton"',
                "mistral5_gdp_backend.fla_fallback",
            )
            txt_m5g = _replace_once(
                txt_m5g,
                "        out = gdp_decode_flashinfer(",
                "        decode_fn = gdp_decode_triton if self._use_triton else gdp_decode_flashinfer\n        out = decode_fn(",
                "mistral5_gdp_backend.forward_decode_fused",
            )
            txt_m5g = _replace_once(
                txt_m5g,
                "        out = gdp_verify_flashinfer(",
                "        verify_fn = gdp_verify_triton if self._use_triton else gdp_verify_flashinfer\n        out = verify_fn(",
                "mistral5_gdp_backend.forward_verify_fused",
            )
            results["mistral5_gdp_backend"] = _backup_and_write(m5gb, txt_m5g, marker)

    # 2d. Patch mistral5_dsa_backend.py (disable SM100-only TllmGenFmhaRunner on SM120)
    dsa = root / "python/sglang/srt/layers/attention/mistral5_dsa_backend.py"
    if dsa.exists():
        txt_dsa = dsa.read_text(encoding="utf-8")
        if marker in txt_dsa:
            results["mistral5_dsa_backend"] = "already_patched"
        else:
            old_flag = "    _use_trtllm_sparse: bool = True"
            if txt_dsa.count(old_flag) >= 1:
                new_dsa = txt_dsa.replace(
                    old_flag,
                    "    _use_trtllm_sparse: bool = False  # " + marker + " (SM120 Triton sparse MQA)",
                )
                results["mistral5_dsa_backend"] = _backup_and_write(dsa, new_dsa, marker)
            else:
                results["mistral5_dsa_backend"] = "anchor_not_found"

    return results


def verify_cache_report_flag(root: pathlib.Path) -> Dict[str, str]:
    srv = root / "python/sglang/srt/arg_groups/fields/serving.py"
    if not srv.exists():
        return {"status": "missing_serving_py"}
    txt = srv.read_text(encoding="utf-8")
    present = "enable_cache_report" in txt
    return {
        "status": "present_default_false_pass_cli_flag" if present else "missing",
        "cli_flag": "--enable-cache-report",
    }


def revert_all(root: pathlib.Path) -> List[str]:
    reverted: List[str] = []
    for bak in sorted(root.rglob("*.sm120.bak")):
        orig = pathlib.Path(str(bak)[: -len(".sm120.bak")])
        shutil.move(str(bak), str(orig))
        reverted.append(str(orig))
    return reverted


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang-root", default="/sgl-workspace/sglang")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--only-check-anchors", action="store_true")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.sglang_root)
    if not root.exists():
        raise FileNotFoundError(f"SGLang root not found: {root}")
    if args.revert:
        print(json.dumps({"reverted": revert_all(root)}, indent=2))
        return 0
    from patch_sglang_mistral5_lora import apply_mistral5_lora_patch

    report = {
        "sglang_root": str(root),
        "patch_1_marlin_clamped_relu2": patch_clamped_relu2_marlin(root),
        "patch_2_gdp_triton_sm120": patch_gdp_triton_sm120(root),
        "patch_3_cache_report": verify_cache_report_flag(root),
        "patch_4_mistral5_lora": apply_mistral5_lora_patch(root),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
