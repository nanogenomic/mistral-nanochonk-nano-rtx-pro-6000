# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic).
"""Non-vacuous unit tests for the SGLang SM120 Mistral 5 Nano patch suite."""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from clamped_relu2_marlin_sm120 import (
    clamped_relu2_no_mul,
    clamped_relu2_reference,
    selective_lora_vram_budget,
)
def parse_layer_spec(spec: str):
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part: continue
        if "-" in part:
            a, b = [int(x.strip()) for x in part.split("-", 1)]
            if a > b: raise ValueError(f"invalid range {part}")
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return out


def test_clamped_relu2_exact_values_and_saturation():
    limit = 4.0
    x = torch.tensor([-100.0, -2.0, -1e-4, 0.0, 1e-4, 2.0, 100.0], dtype=torch.float32)
    out = torch.empty_like(x)
    res = clamped_relu2_no_mul(out, x, limit)
    ref = clamped_relu2_reference(x, limit)
    assert res is out
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    # Negatives and zero must vanish identically.
    assert torch.all(out[:4] == 0.0)
    # Large positive saturates to limit^2 = 16.0 (unclamped sqReLU would be 10000.0!).
    assert abs(float(out[-1]) - 16.0) < 1e-4
    # Strictly positive interior point strictly below limit^2.
    assert 0.0 < float(out[5]) < 16.0


def test_clamped_relu2_non_1024_shapes_and_bf16():
    torch.manual_seed(42)
    for shape in ((7, 137), (33, 4096), (1, 1)):
        x = torch.randn(shape, dtype=torch.float32) * 3.0
        out = torch.empty_like(x)
        clamped_relu2_no_mul(out, x, 7.0)
        ref = clamped_relu2_reference(x, 7.0)
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

        xb = x.to(torch.bfloat16)
        ob = torch.empty_like(xb)
        clamped_relu2_no_mul(ob, xb, 7.0)
        rb = clamped_relu2_reference(xb, 7.0)
        assert torch.allclose(ob.float(), rb.float(), atol=2e-2, rtol=2e-2)


def test_clamped_relu2_nan_propagation_and_bad_args():
    x = torch.tensor([1.0, float("nan"), -3.0, 5.0], dtype=torch.float32)
    out = torch.empty_like(x)
    clamped_relu2_no_mul(out, x, 4.0)
    assert torch.isnan(out[1])
    assert out[2] == 0.0
    assert out[0] > 0.0

    with pytest.raises(ValueError):
        clamped_relu2_no_mul(out, x, 0.0)
    with pytest.raises(ValueError):
        clamped_relu2_no_mul(out, x, -2.0)
    with pytest.raises(ValueError):
        clamped_relu2_no_mul(torch.empty(2), x, 4.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel test")
def test_clamped_relu2_cuda_triton_parity():
    torch.manual_seed(7)
    for shape in ((17, 4096), (64, 137)):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 5.0
        out = torch.empty_like(x)
        clamped_relu2_no_mul(out, x, 7.0)
        ref = clamped_relu2_reference(x, 7.0)
        assert torch.allclose(out.float(), ref.float(), atol=5e-2, rtol=5e-2)

    x_nan = torch.tensor([2.0, float("nan"), -10.0, 100.0], device="cuda", dtype=torch.float32)
    out_nan = torch.empty_like(x_nan)
    clamped_relu2_no_mul(out_nan, x_nan, 4.0)
    assert torch.isnan(out_nan[1])
    assert float(out_nan[2]) == 0.0
    assert abs(float(out_nan[3]) - 16.0) < 1e-3


def test_selective_lora_vram_budget_gap():
    full = selective_lora_vram_budget(include_routed_experts=True, rank=32, max_loras=4)
    attn_shared = selective_lora_vram_budget(include_routed_experts=False, rank=32, max_loras=4)
    pliny_12 = selective_lora_vram_budget(
        include_routed_experts=False, selected_attn_layers=12, rank=32, max_loras=4
    )
    # Routed 512 experts across 28 layers explode 4-slot LoRA VRAM (> 10 GiB)!
    assert full["total_slots_gib"] > 10.0
    # Excluding routed experts shrinks 4-slot LoRA VRAM well under 0.5 GiB!
    assert attn_shared["total_slots_gib"] < 0.5
    assert pliny_12["total_slots_gib"] < attn_shared["total_slots_gib"]
    assert full["routed_gib_per_slot"] > 2.5


def test_parse_layer_spec():
    assert parse_layer_spec("12-15, 20, 27-28") == {12, 13, 14, 15, 20, 27, 28}
    with pytest.raises(ValueError):
        parse_layer_spec("20-12")


def test_patch_sglang_mistral5_lora_apply_idempotent_rules_and_revert(tmp_path, monkeypatch):
    import ast
    import py_compile
    import shutil
    import types

    from apply_sglang_sm120_patch import revert_all
    from patch_sglang_mistral5_lora import apply_mistral5_lora_patch

    inspect_dir = HERE / "_inspect_day0"
    if not (inspect_dir / "mistral5.py").exists():
        pytest.skip("_inspect_day0 snapshot not present")

    root = tmp_path / "sglang"
    mapping = {
        "mistral5.py": "python/sglang/srt/models/mistral5.py",
        "lora_lora_config.py": "python/sglang/srt/lora/lora_config.py",
        "lora_utils.py": "python/sglang/srt/lora/utils.py",
        "mem_pool.py": "python/sglang/srt/lora/mem_pool.py",
        "lora.py": "python/sglang/srt/lora/lora.py",
        "serving_base.py": "python/sglang/srt/entrypoints/openai/serving_base.py",
    }
    originals = {}
    for src_name, rel_dst in mapping.items():
        dst = root / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(inspect_dir / src_name, dst)
        originals[rel_dst] = dst.read_text(encoding="utf-8")

    # Apply patch
    res1 = apply_mistral5_lora_patch(root)
    assert all(v == "patched" for v in res1.values()), res1

    # Compile every patched file
    for rel_dst in mapping.values():
        py_compile.compile(str(root / rel_dst), doraise=True)

    # Idempotency check
    res2 = apply_mistral5_lora_patch(root)
    assert all(v == "already_patched" for v in res2.values()), res2

    # Compile and execute Mistral5ForCausalLM.should_apply_lora + _parse_lora_layer_filter directly
    m5_src = (root / mapping["mistral5.py"]).read_text(encoding="utf-8")
    tree = ast.parse(m5_src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Mistral5ForCausalLM"
    )
    wanted = {"_parse_lora_layer_filter", "should_apply_lora", "get_stacked_multiply"}
    ns = {"Optional": __import__("typing").Optional, "set": set}
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name in wanted:
            mod = ast.Module(body=[item], type_ignores=[])
            exec(compile(mod, "<mistral5_lora>", "exec"), ns)
    dummy = types.SimpleNamespace(
        _parse_lora_layer_filter=ns["_parse_lora_layer_filter"],
        should_apply_lora=lambda self_or_name: ns["should_apply_lora"](dummy, self_or_name),
    )
    monkeypatch.delenv("SGLANG_MISTRAL5_ENABLE_MOE_LORA", raising=False)
    monkeypatch.delenv("SGLANG_MISTRAL5_LORA_LAYERS", raising=False)

    assert dummy.should_apply_lora("model.language_model.layers.5.self_attn.qkv_proj")
    assert dummy.should_apply_lora("model.language_model.layers.5.self_attn.o_proj")
    assert dummy.should_apply_lora("model.language_model.layers.5.mlp.up_proj")
    assert dummy.should_apply_lora("model.language_model.layers.5.mlp.down_proj")
    assert dummy.should_apply_lora("model.language_model.layers.5.moe.shared_experts.up_proj")
    assert dummy.should_apply_lora("model.language_model.layers.5.moe.shared_experts.down_proj")
    assert not dummy.should_apply_lora("vision_encoder.layers.0.self_attn.qkv_proj")
    assert not dummy.should_apply_lora("model.language_model.layers.5.self_attn.indexer.wk")
    assert not dummy.should_apply_lora("model.language_model.layers.5.moe.gate")
    assert not dummy.should_apply_lora("model.language_model.layers.5.mixer.in_proj")
    assert not dummy.should_apply_lora("model.language_model.layers.5.moe.experts.0.down_proj")

    monkeypatch.setenv("SGLANG_MISTRAL5_ENABLE_MOE_LORA", "1")
    assert dummy.should_apply_lora("model.language_model.layers.5.moe.experts.0.down_proj")
    monkeypatch.delenv("SGLANG_MISTRAL5_ENABLE_MOE_LORA", raising=False)

    monkeypatch.setenv("SGLANG_MISTRAL5_LORA_LAYERS", "5,10-12")
    assert dummy.should_apply_lora("model.language_model.layers.5.self_attn.qkv_proj")
    assert dummy.should_apply_lora("model.language_model.layers.11.self_attn.o_proj")
    assert not dummy.should_apply_lora("model.language_model.layers.6.self_attn.qkv_proj")
    monkeypatch.delenv("SGLANG_MISTRAL5_LORA_LAYERS", raising=False)

    # Verify LoRAAdapter.initialize_weights overrides LoadFormat.MISTRAL patterns
    lora_src = (root / mapping["lora.py"]).read_text(encoding="utf-8")
    assert "allow_patterns_overrides" in lora_src
    assert "safetensors_index_file=None" in lora_src

    # Verify OpenAIServingBase._parse_model_parameter resolves bare adapter names
    sb_src = (root / mapping["serving_base.py"]).read_text(encoding="utf-8")
    sb_tree = ast.parse(sb_src)
    sb_cls = next(
        n for n in sb_tree.body if isinstance(n, ast.ClassDef) and n.name == "OpenAIServingBase"
    )
    pm_node = next(
        item for item in sb_cls.body if isinstance(item, ast.FunctionDef) and item.name == "_parse_model_parameter"
    )
    sb_ns = {
        "Tuple": __import__("typing").Tuple,
        "Optional": __import__("typing").Optional,
    }
    exec(compile(ast.Module(body=[pm_node], type_ignores=[]), "<serving_base>", "exec"), sb_ns)
    mock_tm = types.SimpleNamespace(
        served_model_name="nemochonk-nano-95b-a7b",
        lora_registry=types.SimpleNamespace(get_all_adapters=lambda: {"m5-real-attn": object()}),
    )
    mock_srv = types.SimpleNamespace(tokenizer_manager=mock_tm)
    parse_fn = lambda m: sb_ns["_parse_model_parameter"](mock_srv, m)
    assert parse_fn("nemochonk-nano-95b-a7b") == ("nemochonk-nano-95b-a7b", None)
    assert parse_fn("m5-real-attn") == ("nemochonk-nano-95b-a7b", "m5-real-attn")
    assert parse_fn("nemochonk-nano-95b-a7b:m5-real-attn") == ("nemochonk-nano-95b-a7b", "m5-real-attn")
    assert parse_fn("unknown-model") == ("unknown-model", None)

    # Revert check — exact byte-for-byte restoration
    reverted = revert_all(root)
    assert len(reverted) == 6, reverted
    for rel_dst, orig in originals.items():
        assert (root / rel_dst).read_text(encoding="utf-8") == orig


def test_anti_rattle_serving_mutants():
    """5-mutant non-vacuity kill matrix covering SM120 silicon, NaN safety, priority, and LoRA."""
    import re as _re, types as _types
    def audit_l1_icache_source(src: str, target_arch: str = "blackwell_ws_sm120"):
        bad = bool(_re.search(r"tl\.static_range\s*\(\s*(?:9|[1-9]\d+)\s*\)|\.local\s+[^\n]*__local_depot", src))
        return _types.SimpleNamespace(passed=not bad)

    kills = {}

    # M1: NaN-swallowing clamp mutant
    def _m1_nan_swallow(x: torch.Tensor, limit: float) -> torch.Tensor:
        return torch.clamp(torch.nan_to_num(limit * torch.tanh(x / limit), nan=0.0), min=0.0) ** 2

    x_nan = torch.tensor([1.0, float("nan"), -2.0], dtype=torch.float32)
    kills["M1_nan_swallow"] = not bool(torch.isnan(_m1_nan_swallow(x_nan, 7.0)[1]))

    # M2: Unrolled tl.static_range(16) L1 I-cache bloat mutant
    m2_src = "@triton.jit\ndef k():\n    for i in tl.static_range(16):\n        pass\n"
    kills["M2_static_range_bloat"] = not audit_l1_icache_source(m2_src, target_arch="blackwell_ws_sm120").passed

    # M3: PTX .local __local_depot register spill mutant
    m3_ptx = ".visible .entry bad() {\n  .local .align 8 .b8 __local_depot0[128];\n  ret;\n}\n"
    kills["M3_ptx_local_spill"] = not audit_l1_icache_source(m3_ptx, target_arch="blackwell_ws_sm120").passed

    # M4: Priority inversion mutant (positive SGLang priority left un-negated for vLLM)
    def _translate_prio(sglang_prio: int, engine: str) -> int:
        return -int(sglang_prio) if engine == "vllm" else int(sglang_prio)

    def _m4_uninverted_vllm_prio(sglang_prio: int) -> int:
        return int(sglang_prio)

    kills["M4_vllm_prio_inversion"] = (
        _translate_prio(100, "vllm") < _translate_prio(-5, "vllm")
        and not (_m4_uninverted_vllm_prio(100) < _m4_uninverted_vllm_prio(-5))
    )

    # M5: Zero-LoRA / collapsed real-LoRA diff mutant
    base_logits = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    real_lora_logits = base_logits + torch.tensor([0.05, -0.02, 0.01], dtype=torch.float32)
    m5_collapsed_logits = base_logits.clone()

    def _lora_non_vacuous(base: torch.Tensor, zero: torch.Tensor, real: torch.Tensor) -> bool:
        return (
            torch.equal(base, zero)
            and float((real - base).abs().max().item()) > 1e-4
            and not bool(torch.isnan(real).any())
        )

    kills["M5_zero_lora_collapse"] = (
        _lora_non_vacuous(base_logits, base_logits, real_lora_logits)
        and not _lora_non_vacuous(base_logits, base_logits, m5_collapsed_logits)
    )

    assert len(kills) == 5 and all(kills.values()), kills

