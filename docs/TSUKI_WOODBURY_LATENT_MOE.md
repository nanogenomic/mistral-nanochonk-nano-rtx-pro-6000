<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->
# Tsuki Woodbury Continual LoRA on Mistral 5 Nano's 768-Dim Latent MoE Bottleneck

Mistral 5 Nano (`95.2B` total / `6.7B` active, `72` layers) packs `57,344` `MXFP4` routed-expert tensors (`28` MoE layers × `512` experts) **inside a dense 768-dim latent bottleneck** (`routed_expert_down_proj` `[768, 3072]` and `routed_expert_up_proj` `[3072, 768]`).

That geometry makes NemoChonk uniquely suited for **zero-decompression Tsuki Woodbury continual LoRA overlays**:

| Dense BF16/FP8 Target Family | Count | Shape / Precision | What Adapting It Controls |
| :--- | ---: | :--- | :--- |
| `layers.<L>.routed_expert_down_proj.weight` | `28` | `[768, 3072]` BF16/FP8 | Steers ALL `512` packed MXFP4 routed experts' input subspace jointly |
| `layers.<L>.routed_expert_up_proj.weight` | `28` | `[3072, 768]` BF16/FP8 | Steers ALL `512` packed MXFP4 routed experts' residual write jointly |
| `layers.<L>.shared_experts.{w1,w2}.weight` | `56` | `[12288, 3072]` FP8 | Always-on dense shared MLP across all `28` MoE layers |
| `layers.<L>.attention.{wq,wk,wv,wo}.weight` | `160` | `dim=3072` FP8/BF16 | All `40` attention layers (`32` GDP linear + `8` Sparse-MQA) |
| `mtp_layers.0.{attention,shared_experts,routed_expert_{down,up}_proj}` | `10` | FP8/BF16 | Native MTP-3 speculative drafter co-adaptation (preserves `>=47%` acceptance) |

- **Core Tsuki Woodbury target set (`124` dense tensors, rank 32–64):** `40× wo` + `28× shared_experts.w2` + `28× routed_expert_up_proj` + `28× routed_expert_down_proj` (`~18–34 MiB` safetensors overlay).
- **Zero MXFP4 decompression:** Setting `moe_config.is_lora_enabled = False` in `moe.py` keeps all `512` routed experts on native SM120 Humming MXFP4 kernels while hot-loading per-request LoRA/Tsuki overlays on the dense bottleneck & attention projections.

## Upstream Reference

- Original **Tsuki** Woodbury continual-learning & LoRA overlay architecture: [`https://github.com/raspy135/Tsuki`](https://github.com/raspy135/Tsuki).
