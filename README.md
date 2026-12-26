# LFM2.5-8B-A1B-Base 2D Looped MoE (Interleaved Hybrid)

[![Hugging Face](https://img.shields.io/badge/HuggingFace-mittel%2Flfm2.5--8b--a1b--2d--loop--moe-yellow)](https://huggingface.co/mittel/lfm2.5-8b-a1b-2d-loop-moe)
[![Base Model](https://img.shields.io/badge/Base-LiquidAI%2FLFM2.5--8B--A1B--Base-purple)](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base)
[![License](https://img.shields.io/badge/License-LFM%20Open%20License%20v1.0-blue)](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base/blob/main/LICENSE)

Experimental **2D Dynamic Looped MoE (Interleaved Hybrid)** built on [`LiquidAI/LFM2.5-8B-A1B-Base`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base) (8.3B total / 1.5B active, 24 layers: 18 Gated ShortConv + 6 GQA, 22 MoE layers × 32 experts Top-4) without LoRA.

> **日本語概要**: `LiquidAI/LFM2.5-8B-A1B-Base` の既存 704 エキスパート（22 層 × 32 個）を 4-bit NF4 凍結ライブラリとして保持したうえで、GQA 直後 6 層（`[2, 6, 10, 14, 18, 21]`）の MoE ブロック内垂直ループ（$K$）、連続思考ベクトル × 1 行離散メモの交互型水平軸（$T_{\text{vec}}$）、および 2D 動的停止ヘッドを学習した実験モデル・コード・評価ログ一式です。

---

## Architecture

```text
Prompt ─► [LAT] ─► Continuous Latent Thought (t = 1 .. T_vec) ─► [/LAT] ─► Terse 1-line Memo ─► [LAT] ─► ... ─► Answer
                          │
                          ▼ (on GQA layers [2, 6, 10, 14, 18, 21])
                    [GQA (trainable, low-LR)]
                          │
                          ▼
                    ┌─────────────────────────────────────────────────────┐
                    │ Vertical Intra-MoE Loop (k = 0 .. K-1)              │
                    │  k = 0: Frozen base router + 4-bit frozen experts   │
                    │  k >= 1: u_norm = ffn_norm(h) -> 4-bit experts      │
                    │          + optional LoopSharedExpert (dim=512, v2)  │
                    │          u_ctrl = u_norm + e_k -> delta_gate & g_k  │
                    │          VerticalHaltingHead -> stop when CDF >= 0.5│
                    └─────────────────────────────────────────────────────┘
```

- **Streaming 4-bit Frozen Base**: Streams `model.safetensors` layer-by-layer into `bnb.nn.Linear4bit` (NF4 + double quant) with `0` FP/BF16 expert slips (`4.90 GB` base VRAM, `< 7.4 GB` peak training VRAM on T4).
- **No LoRA**: Trains only the 6 GQA layers (62.9M, low-LR + weight anchor + Top-32 base KL cache), vertical loop controllers (`depth_emb`, `delta_gate`, `delta_expert_bias`, bottleneck `res_gates`), `[2, 2048]` out-of-place tied `[LAT]`/`[/LAT]` embedding patch, `ThoughtProjector`, optional $k \ge 1$-only `LoopSharedExpert` (v2), and decoupled PonderNet-2D halting heads (Stage 2, with all Stage 1 weights 100% frozen).
- **Decoupled Checkpoints**: Checkpoints (`*.pt`, ~175–251 MB on Hugging Face) store only the trained modules and load on top of `LiquidAI/LFM2.5-8B-A1B-Base`.

---

## Benchmarks

### 1. Industry-Standard 7 Benchmarks (Same Harness vs. Vanilla `LFM2.5-8B-A1B-Base`)

Evaluated in `scripts/eval_standard_7bench.py` on the same 4-bit base:
- **Part 1 (`MMLU`, `ARC-Challenge`, `WinoGrande`, `HellaSwag`)**: 0-shot conditional log-likelihood (`lm-eval` style, 1-pass `K=1`).
- **Part 2 (`BBH`, `GSM8K`, `MATH-500`)**: Generative (`max_new_tokens=160`), Vanilla 1-shot CoT vs. `v2 Stage 1-B` (fixed `K=2, T=2`) vs. `v2 Stage 2-K2` (2D dynamic `max_k=2, max_t=3`).

| Benchmark | Split / N | Vanilla `LFM2.5-8B-A1B-Base` | `v2 Stage 1-B` (Fixed 2D) | `v2 Stage 2-K2` (2D Dynamic) | Delta (Best v2 vs Base) |
|---|---|---:|---:|---:|---:|
| **MMLU** (57 subjects) | test (`n=570`) | 59.47% | **61.40%** | **61.40%** | **+1.93 pt** |
| **ARC-Challenge** | test (`n=500`) | 56.00% | **60.60%** | **60.60%** | **+4.60 pt** |
| **WinoGrande** | FULL val (`n=1,267`) | 63.93% | **66.14%** | **66.14%** | **+2.21 pt** |
| **HellaSwag** (`acc_norm`) | val (`n=500`) | 71.40% | **74.00%** | **74.00%** | **+2.60 pt** |
| **BBH** (10 subtasks) | test (`n=200`) | **58.50%** | 56.00% (`T=2.00, K=2.00`) | 54.00% (`T=1.00, K=1.10`) | -2.50 pt |
| **GSM8K** | official test (`n=200`) | **64.00%** | 50.50% (`T=7.12, K=2.00`) | 48.50% (`T=3.65, K=1.31`) | -13.50 pt |
| **MATH-500** | Lv 1–5 (`n=100`) | **46.00%** | 26.00% (`T=5.62, K=2.00`) | 29.00% (`T=2.78, K=1.50`) | -17.00 pt |

### 2. 4-Condition Ablation & Zero-Ablation Verification (`v2`, Validation Suite)

Replacing continuous thought vectors with zeros (`v2 Zero-Ablation`) verifies whether the continuous latent vectors are actively used rather than bypassed by discrete memos:

| Task | 1. Baseline (1-pass) | 2. `v2 Stage 1-B` (Fixed 2D) | 3. `v2` Zero-Ablation | 4. `v2 Stage 2-K2` (2D Dynamic) | Zero-Ablation Drop | Stage 2-K2 `T` / `K` / `ov` |
|---|---:|---:|---:|---:|---:|---|
| `synth_chain_id` (`d=2..5, n=40`) | 12.5% | 72.5% | 7.5% | **77.5%** | **-65.0 pt** | `T=1.00 / K=2.00 / ov=0.318` |
| `synth_chain_ood` (`d=6..7, n=20`) | 0.0% | 70.0% | 20.0% | **75.0%** | **-50.0 pt** | `T=1.05 / K=1.99 / ov=0.307` |
| `synth_var_id` (`d=2..5, n=40`) | 0.0% | 17.5% | 10.0% | **25.0%** | **-7.5 pt** | `T=3.73 / K=1.41 / ov=0.214` |
| `gsm8k` (`n=50`, 96/160 tok) | 50.0% | **62.0%** | 42.0% | 60.0% | **-20.0 pt** | `T=3.70 / K=1.28 / ov=0.225` |
| `bbh` (4 subtasks, `n=40`) | 32.5% | 35.0% | 12.5% | 35.0% | **-22.5 pt** | `T=1.18 / K=1.12 / ov=0.204` |
| `hellaswag` (`n=120`) | 75.8% | 74.2% | — | 74.2% | — | `K=1.00` |

*(Note: `v1` without `LoopSharedExpert` achieved `90.0%` ID / `100.0%` OOD on `synth_chain`, saved as `stage2_loop_modules.pt` on Hugging Face.)*

---

## Quickstart

```bash
git clone https://github.com/mittel-miteru/lfm2.5-8b-a1b-2d-loop-moe.git
cd lfm2.5-8b-a1b-2d-loop-moe
pip install -r requirements.txt
python demo.py
```

Or load directly in Python:

```python
from huggingface_hub import hf_hub_download
from lfm25_2d_model import DEFAULT_LOOP_LAYERS, LFM25LoopedMoEModel
from inference_and_eval import generate_unified

ckpt = hf_hub_download(
    repo_id="mittel/lfm2.5-8b-a1b-2d-loop-moe",
    filename="v2_stage2_k2_loop_modules.pt",
)
model = LFM25LoopedMoEModel.load_quantized_base(
    loop_layers=DEFAULT_LOOP_LAYERS,
    use_shared_expert=True,
    shared_expert_dim=512,
)
model.load_checkpoint(ckpt)

res = generate_unified(model, "Problem: ...", mode="interleaved", dynamic_2d=True, max_k=2, max_t_vec=3)
print(res["trace"], res["total_t_vec"], res["avg_k"])
```

---

## Repository Structure

- `loop_components.py` — `SpecialTokenEmbeddingPatch`, `ThoughtProjector`, `VerticalLoopControl`, `LoopSharedExpert`, `VerticalHaltingHead`, `HorizontalHaltingHead`, `GQAAnchor`.
- `lfm25_2d_model.py` — Streaming 4-bit NF4 frozen MoE loader & `LoopedLfm2DecoderLayer`.
- `inference_and_eval.py` — Cached inference & 4-condition ablation harness.
- `datasets_lfm25.py`, `datasets_lfm25_v2.py` — Synthetic multi-hop generators & interleaved dataset builders.
- `eval_benchmarks.py` — Answer normalization & log-likelihood utilities.
- `demo.py` — Quickstart inference demo.
- `scripts/` — Full training & evaluation pipeline (`stage0` -> `stage1a` -> `stage1b` -> `stage2` -> `v2` -> `eval_standard_7bench`).
- `reports/` — Raw JSON/Markdown reports for all stages and standard benchmarks.

## License

Model weights and derivatives follow the base model's **LFM Open License v1.0** (`LiquidAI/LFM2.5-8B-A1B-Base`). Code in this repository is provided under Apache 2.0 unless otherwise noted.
