"""Standalone Quickstart Demo for LFM2.5-8B-A1B-Base 2D Looped MoE (v2).

Streams `LiquidAI/LFM2.5-8B-A1B-Base` into 4-bit NF4 frozen experts (~4.9 GB VRAM),
loads the trained control/GQA/SharedExpert/halting weights from Hugging Face
(`mittel/lfm2.5-8b-a1b-2d-loop-moe`) or a local `.pt` file, and demonstrates:
  1. Direct 1-pass QA (K=1)
  2. Multi-hop directed graph traversal (2D Dynamic Looped MoE)
  3. Interleaved hybrid reasoning (GSM8K word problem)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from inference_and_eval import generate_unified
from lfm25_2d_model import DEFAULT_LOOP_LAYERS, LFM25LoopedMoEModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=str,
        default="mittel/lfm2.5-8b-a1b-2d-loop-moe",
        help="HF repo ID or local path to v2_stage2_k2_loop_modules.pt",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default="v2_stage2_k2_loop_modules.pt",
        help="Checkpoint filename when loading from Hugging Face",
    )
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"[demo] Downloading {args.filename} from {args.ckpt}...")
        ckpt_path = Path(hf_hub_download(repo_id=args.ckpt, filename=args.filename))

    model = LFM25LoopedMoEModel.load_quantized_base(
        loop_layers=DEFAULT_LOOP_LAYERS,
        max_extra_loops=2,
        gate_init_bias=-2.2,
        use_shared_expert=True,
        shared_expert_dim=512,
    )
    meta = model.load_checkpoint(str(ckpt_path))
    print(f"[demo] Loaded checkpoint: {ckpt_path.name} | meta={meta}")
    print("[demo] Memory:", model.inspect_memory_and_dtypes()["allocated_vram_gb"], "GB VRAM")

    # 1. Direct 1-pass QA (K=1)
    p1 = "Question: What is the capital of Japan?\nAnswer:"
    r1 = generate_unified(model, p1, mode="baseline", active_k=1, t_vec=0, max_new_tokens=24)
    print("\n--- [1] 1-Pass Direct QA ---")
    print("Trace:", repr(r1["trace"]))

    # 2. Multi-hop graph traversal (2D Dynamic Halting)
    p2 = (
        "Problem: Graph edges: N01-red->N05, N01-blue->N09, N05-red->N12, N05-green->N02, "
        "N12-red->N08, N08-red->N19, N19-blue->N03. "
        "Start at N01 and follow ONLY 'red' edges for exactly 4 steps. What node do you reach?"
    )
    r2 = generate_unified(model, p2, mode="interleaved", dynamic_2d=True, max_k=2, max_t_vec=3, max_new_tokens=48)
    print("\n--- [2] Multi-Hop Graph Traversal (2D Dynamic) ---")
    print(f"T_vec={r2['total_t_vec']} | avg_K={r2['avg_k']} | overlap={r2['overlap_k0_k1']} | lat={r2['latency_ms']}ms")
    print("Trace:", r2["trace"])

    # 3. Interleaved Hybrid Math (Fixed 2D K=2, T=2)
    p3 = (
        "Problem: Maya buys 14 cupcakes at $3 each and 23 cookies at $2 each. "
        "She pays with $100. How much change does she receive?"
    )
    r3 = generate_unified(model, p3, mode="interleaved", dynamic_2d=False, active_k=2, t_vec=2, max_new_tokens=160)
    print("\n--- [3] Interleaved Hybrid Reasoning (Fixed K=2, T=2) ---")
    print(f"T_vec={r3['total_t_vec']} | avg_K={r3['avg_k']} | overlap={r3['overlap_k0_k1']} | lat={r3['latency_ms']}ms")
    print("Trace:", r3["trace"])


if __name__ == "__main__":
    main()
