# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic).
"""Reversible, anchor-checked LoRA enablement patch for SGLang Mistral 5 Nano
(``lmsysorg/sglang:mistral5``, ``Mistral5ForCausalLM`` / ``Mistral5ForConditionalGeneration``).

Enables TP=1 multi-tenant Triton LoRA on:
  - ``Mistral5Attention``: ``qkv_proj`` (from ``q_proj``, ``k_proj``, ``v_proj``) & ``o_proj``
  - ``Mistral5MLP`` (dense & ``shared_experts``): non-gated ``up_proj`` & ``down_proj``

Safety defaults for TP=1 RTX PRO 6000 (96 GiB):
  - Excludes the 512 routed MXFP4 MoE experts (``.experts.``) unless
    ``SGLANG_MISTRAL5_ENABLE_MOE_LORA=1`` is explicitly set.
  - Excludes vision tower (``vision_encoder.``, ``patch_merger.``,
    ``vision_language_adapter.``), DSA indexer (``.indexer.``), router gate
    (``.gate.``), and GDP mixer (``.mixer.``).
  - Supports selective layer filtering via ``SGLANG_MISTRAL5_LORA_LAYERS="12-27,30"``.
  - Disables MXFP8 swizzled fast-path inputs on LoRA-wrapped ``Mistral5MLP`` layers.
  - Preserves ``up_proj`` as a standalone non-gated target on Mistral 5 instead of
    normalizing it into gated ``gate_up_proj``.

All edits back up originals to ``<file>.sm120.bak`` so ``apply_sglang_sm120_patch.py --revert``
restores the stock tree cleanly.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from typing import Dict

MARKER = "MISTRAL5_LORA_SM120_PATCH"


def _backup_and_write(path: pathlib.Path, new_text: str, marker: str = MARKER) -> str:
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


def parse_layer_spec(spec: str) -> set[int]:
    """Parse layer spec like ``'12-27,30,35'`` into a set of integer indices."""
    out: set[int] = set()
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            if lo > hi:
                raise ValueError(f"Invalid layer range: {p}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(p))
    return out


def _is_mistral5_config_check_src() -> str:
    return (
        "def is_mistral5_lora_config(config) -> bool:\n"
        '    mt = str(getattr(config, "model_type", "") or "").lower()\n'
        '    if "mistral5" in mt:\n'
        "        return True\n"
        '    archs = getattr(config, "architectures", None) or []\n'
        '    if any("Mistral5" in str(a) for a in archs):\n'
        "        return True\n"
        '    tc = config.get_text_config() if hasattr(config, "get_text_config") else None\n'
        "    if tc is not None and tc is not config:\n"
        '        tmt = str(getattr(tc, "model_type", "") or "").lower()\n'
        '        if "mistral5" in tmt:\n'
        "            return True\n"
        '    return hasattr(config, "hybrid_layer_pattern") or (\n'
        '        tc is not None and hasattr(tc, "hybrid_layer_pattern")\n'
        "    )\n"
    )


def patch_mistral5_model(root: pathlib.Path) -> str:
    m5 = root / "python/sglang/srt/models/mistral5.py"
    txt = m5.read_text(encoding="utf-8")
    if MARKER in txt:
        return "already_patched"

    # 1. Guard accepts_mxfp8_swizzled_input against LoRA-wrapped linear modules.
    for old_acc, new_acc, label in [
        (
            "            and accepts_mxfp8_swizzled_input(self.down_proj)",
            f"            and not hasattr(self.down_proj, 'lora_backend')  # {MARKER}\n"
            "            and accepts_mxfp8_swizzled_input(self.down_proj)",
            "mistral5.mlp_activate_mxfp8",
        ),
        (
            "            and accepts_mxfp8_swizzled_input(self.moe.shared_experts.up_proj)",
            f"            and not hasattr(self.moe.shared_experts.up_proj, 'lora_backend')  # {MARKER}\n"
            "            and accepts_mxfp8_swizzled_input(self.moe.shared_experts.up_proj)",
            "mistral5.shortcut_shared_mxfp8",
        ),
        (
            "            and accepts_mxfp8_swizzled_input(layer.mlp.up_proj)",
            f"            and not hasattr(layer.mlp.up_proj, 'lora_backend')  # {MARKER}\n"
            "            and accepts_mxfp8_swizzled_input(layer.mlp.up_proj)",
            "mistral5.single_branch_mxfp8",
        ),
    ]:
        txt = _replace_once(txt, old_acc, new_acc, label)

    # 2. Add supported_lora_modules, should_apply_lora, get_hidden_dim, and get_stacked_multiply
    #    on Mistral5ForCausalLM (inherited by Mistral5ForConditionalGeneration).
    old_cls = (
        "class Mistral5ForCausalLM(nn.Module):\n"
        '    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}'
    )
    new_cls = (
        f"class Mistral5ForCausalLM(nn.Module):  # {MARKER}\n"
        '    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}\n'
        '    supported_lora_modules = ["qkv_proj", "o_proj", "up_proj", "down_proj"]\n'
        "\n"
        "    @staticmethod\n"
        "    def _parse_lora_layer_filter() -> Optional[set[int]]:\n"
        "        import os\n"
        "\n"
        '        raw = os.environ.get("SGLANG_MISTRAL5_LORA_LAYERS", "").strip()\n'
        "        if not raw:\n"
        "            return None\n"
        "        out: set[int] = set()\n"
        '        for part in raw.split(","):\n'
        "            p = part.strip()\n"
        "            if not p:\n"
        "                continue\n"
        '            if "-" in p:\n'
        '                a, b = p.split("-", 1)\n'
        "                lo, hi = int(a.strip()), int(b.strip())\n"
        "                if lo > hi:\n"
        '                    raise ValueError(f"Invalid SGLANG_MISTRAL5_LORA_LAYERS range: {p}")\n'
        "                out.update(range(lo, hi + 1))\n"
        "            else:\n"
        "                out.add(int(p))\n"
        "        return out\n"
        "\n"
        "    def should_apply_lora(self, module_name: str) -> bool:\n"
        "        import os\n"
        "\n"
        '        if not module_name.startswith("model.language_model.layers."):\n'
        "            return False\n"
        "        if any(\n"
        "            bad in module_name\n"
        "            for bad in (\n"
        '                "vision_encoder.",\n'
        '                "patch_merger.",\n'
        '                "vision_language_adapter.",\n'
        '                ".indexer.",\n'
        '                ".gate.",\n'
        '                ".mixer.",\n'
        "            )\n"
        "        ):\n"
        "            return False\n"
        '        enable_moe = os.environ.get("SGLANG_MISTRAL5_ENABLE_MOE_LORA", "0") == "1"\n'
        '        if ".experts." in module_name and not enable_moe:\n'
        "            return False\n"
        "        allowed_layers = self._parse_lora_layer_filter()\n"
        "        if allowed_layers is not None:\n"
        "            parts = module_name.split(\".\")\n"
        "            try:\n"
        '                idx_pos = parts.index("layers") + 1\n'
        "                layer_id = int(parts[idx_pos])\n"
        "            except (ValueError, IndexError):\n"
        "                return False\n"
        "            if layer_id not in allowed_layers:\n"
        "                return False\n"
        "        return module_name.endswith(\n"
        "            (\n"
        '                ".self_attn.qkv_proj",\n'
        '                ".self_attn.o_proj",\n'
        '                ".mlp.up_proj",\n'
        '                ".mlp.down_proj",\n'
        '                ".shared_experts.up_proj",\n'
        '                ".shared_experts.down_proj",\n'
        "            )\n"
        "        ) or (enable_moe and \".experts.\" in module_name)\n"
        "\n"
        "    def get_stacked_multiply(self, module_name: str) -> int:\n"
        '        if module_name == "qkv_proj":\n'
        "            return 3\n"
        "        return 1\n"
        "\n"
        "    def get_hidden_dim(self, module_name: str, layer_idx: int) -> tuple[int, int]:\n"
        "        cfg = self.text_config\n"
        "        hidden = int(cfg.hidden_size)\n"
        "        head_dim = int(cfg.head_dim)\n"
        "        n_heads = int(cfg.num_attention_heads)\n"
        "        n_kv = int(cfg.num_key_value_heads)\n"
        '        if module_name == "qkv_proj":\n'
        "            return hidden, head_dim * (n_heads + 2 * n_kv)\n"
        '        if module_name == "o_proj":\n'
        "            return head_dim * n_heads, hidden\n"
        '        if module_name in ("up_proj", "down_proj"):\n'
        "            inter = int(getattr(cfg, \"intermediate_size\", 0) or 0)\n"
        "            layers = self.model.language_model.layers\n"
        "            if 0 <= layer_idx < len(layers):\n"
        "                blk = layers[layer_idx]\n"
        '                if hasattr(blk, "mlp") and hasattr(blk.mlp, "up_proj"):\n'
        "                    mod = blk.mlp.up_proj\n"
        '                    base = getattr(mod, "base_layer", mod)\n'
        "                    inter = int(getattr(base, \"output_size\", inter) or inter)\n"
        '                elif hasattr(blk, "moe") and hasattr(blk.moe, "shared_experts"):\n'
        "                    mod = blk.moe.shared_experts.up_proj\n"
        '                    base = getattr(mod, "base_layer", mod)\n'
        "                    inter = int(getattr(base, \"output_size\", inter) or inter)\n"
        '            if module_name == "up_proj":\n'
        "                return hidden, inter\n"
        "            return inter, hidden\n"
        '        if module_name == "embed_tokens":\n'
        "            return int(cfg.vocab_size), hidden\n"
        '        if module_name == "lm_head":\n'
        "            return hidden, int(cfg.vocab_size)\n"
        "        from sglang.srt.lora.utils import get_default_hidden_dim\n"
        "\n"
        "        return get_default_hidden_dim(module_name, cfg, layer_idx)\n"
    )
    txt = _replace_once(txt, old_cls, new_cls, "mistral5.Mistral5ForCausalLM_lora")

    return _backup_and_write(m5, txt)


def patch_lora_config(root: pathlib.Path) -> str:
    lc = root / "python/sglang/srt/lora/lora_config.py"
    txt = lc.read_text(encoding="utf-8")
    if MARKER in txt:
        return "already_patched"

    old_fn = (
        "def is_dsv41_lora_config(config) -> bool:\n"
        '    return getattr(config, "model_type", None) == "deepseek_v41"'
    )
    new_fn = old_fn + f"\n\n\n# {MARKER}\n" + _is_mistral5_config_check_src()
    txt = _replace_once(txt, old_fn, new_fn, "lora_config.is_dsv41_lora_config")

    old_norm = (
        "    dsv41 = is_dsv41_lora_config(base_hf_config)\n"
        "    for name in target_modules:"
    )
    new_norm = (
        "    dsv41 = is_dsv41_lora_config(base_hf_config)\n"
        f"    m5 = is_mistral5_lora_config(base_hf_config)  # {MARKER}\n"
        "    for name in target_modules:\n"
        "        if m5 and name.split(\".\")[-1] == \"up_proj\":\n"
        "            result.add(\"up_proj\")\n"
        "            continue"
    )
    txt = _replace_once(txt, old_norm, new_norm, "lora_config.up_proj_mistral5")
    return _backup_and_write(lc, txt)


def patch_lora_utils(root: pathlib.Path) -> str:
    lu = root / "python/sglang/srt/lora/utils.py"
    txt = lu.read_text(encoding="utf-8")
    if MARKER in txt:
        return "already_patched"

    old_imp = "    is_dsv41_lora_config,\n)"
    new_imp = f"    is_dsv41_lora_config,\n    is_mistral5_lora_config,  # {MARKER}\n)"
    txt = _replace_once(txt, old_imp, new_imp, "lora_utils.import")

    old_moe = (
        "        if isinstance(module, FusedMoE):\n"
        '            raw_names.add("gate_up_proj")\n'
        '            raw_names.add("down_proj")'
    )
    new_moe = (
        f"        if isinstance(module, FusedMoE):  # {MARKER}\n"
        '            import os as _m5_os\n'
        '            if is_mistral5_lora_config(config) and _m5_os.environ.get("SGLANG_MISTRAL5_ENABLE_MOE_LORA", "0") != "1":\n'
        "                continue\n"
        '            raw_names.add("gate_up_proj")\n'
        '            raw_names.add("down_proj")'
    )
    txt = _replace_once(txt, old_moe, new_moe, "lora_utils.auto_detect_moe")

    old_dsv = "    dsv41 = is_dsv41_lora_config(config)"
    new_dsv = (
        "    dsv41 = is_dsv41_lora_config(config)\n"
        f"    m5 = is_mistral5_lora_config(config)  # {MARKER}"
    )
    txt = _replace_once(txt, old_dsv, new_dsv, "lora_utils.m5_flag")

    old_skip = '        if dsv41 and name.startswith(("vision.", "aligner.")):\n            continue'
    new_skip = (
        old_skip
        + '\n        if m5 and not name.startswith("model.language_model.layers."):\n'
        "            continue\n"
        '        if m5 and any(b in name for b in (".indexer.", ".gate.", ".mixer.", ".experts.")):\n'
        "            continue"
    )
    txt = _replace_once(txt, old_skip, new_skip, "lora_utils.m5_skip")
    return _backup_and_write(lu, txt)


def patch_lora_mem_pool(root: pathlib.Path) -> str:
    mp = root / "python/sglang/srt/lora/mem_pool.py"
    txt = mp.read_text(encoding="utf-8")
    if MARKER in txt:
        return "already_patched"

    old_has_moe = "            has_moe = self._has_moe_module(base_model)"
    new_has_moe = (
        f"            import os as _m5_os  # {MARKER}\n"
        "            from sglang.srt.lora.lora_config import is_mistral5_lora_config\n"
        "            _m5_skip_moe = (\n"
        "                is_mistral5_lora_config(cfg)\n"
        '                and _m5_os.environ.get("SGLANG_MISTRAL5_ENABLE_MOE_LORA", "0") != "1"\n'
        "            )\n"
        "            has_moe = False if _m5_skip_moe else self._has_moe_module(base_model)"
    )
    txt = _replace_once(txt, old_has_moe, new_has_moe, "mem_pool.has_moe_guard")
    return _backup_and_write(mp, txt)


def patch_lora_adapter_loader(root: pathlib.Path) -> str:
    lp = root / "python/sglang/srt/lora/lora.py"
    txt = lp.read_text(encoding="utf-8")
    if MARKER in txt:
        return "already_patched"

    old_src = (
        "        for name, loaded_weight in loader._get_weights_iterator(\n"
        "            DefaultModelLoader.Source(\n"
        "                model_path, revision=revision, fall_back_to_pt=True\n"
        "            )\n"
        "        ):"
    )
    new_src = (
        "        for name, loaded_weight in loader._get_weights_iterator(\n"
        "            DefaultModelLoader.Source(\n"
        "                model_path,\n"
        "                revision=revision,\n"
        "                fall_back_to_pt=True,\n"
        '                allow_patterns_overrides=["*.safetensors", "*.bin", "*.pt"],\n'
        "                safetensors_index_file=None,\n"
        f"            )  # {MARKER}\n"
        "        ):"
    )
    txt = _replace_once(txt, old_src, new_src, "lora.initialize_weights_source")
    return _backup_and_write(lp, txt)


def patch_openai_bare_lora_name(root: pathlib.Path) -> str:
    sb = root / "python/sglang/srt/entrypoints/openai/serving_base.py"
    txt = sb.read_text(encoding="utf-8")
    if MARKER in txt:
        return "already_patched"

    old_parse = (
        '        if ":" not in model:\n'
        "            return model, None"
    )
    new_parse = (
        f'        if ":" not in model:  # {MARKER}\n'
        "            served_model_name = self.tokenizer_manager.served_model_name\n"
        "            if model != served_model_name:\n"
        '                registry = getattr(self.tokenizer_manager, "lora_registry", None)\n'
        "                if registry is not None and model in registry.get_all_adapters():\n"
        "                    return served_model_name, model\n"
        "            return model, None"
    )
    txt = _replace_once(txt, old_parse, new_parse, "serving_base.bare_lora_name")
    return _backup_and_write(sb, txt)


def apply_mistral5_lora_patch(root: pathlib.Path) -> Dict[str, str]:
    return {
        "mistral5_py": patch_mistral5_model(root),
        "lora_config_py": patch_lora_config(root),
        "lora_utils_py": patch_lora_utils(root),
        "lora_mem_pool_py": patch_lora_mem_pool(root),
        "lora_py": patch_lora_adapter_loader(root),
        "serving_base_py": patch_openai_bare_lora_name(root),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang-root", default="/sgl-workspace/sglang")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.sglang_root)
    print(json.dumps(apply_mistral5_lora_patch(root), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
