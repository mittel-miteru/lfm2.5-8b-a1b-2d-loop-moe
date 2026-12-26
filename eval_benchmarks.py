"""Unified evaluation harness for 4-condition ablation of LFM2.5-8B-A1B-Base 2D Looped MoE.

Conditions:
  1. baseline       : 1-pass base behavior (no [LAT], K=1 fixed)
  2. stage1         : Fixed 2D loop (T_vec, K) + terse 1-line memos
  3. stage1_zero    : Same as stage1, but continuous thought vectors replaced with zeros
  4. stage2_dynamic : Decoupled 2D dynamic halting (Vertical + Horizontal halting heads)

Metrics logged per task:
  - accuracy
  - avg_T_vec, avg_K, avg_memo_tokens
  - expert_overlap_k0_k1 (fraction of Top-4 experts shared between k=0 and k=1)
  - peak_vram_gb, avg_latency_ms
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from typing import Any

import torch
import torch.nn.functional as F


def normalize_num_answer(text: str) -> str:
    """Extract & normalize numeric or short symbolic answer."""
    if not text:
        return ""
    s = text.strip()
    # Check explicit Answer: line first
    m = re.search(r"Answer:\s*([^\n]+)", s, flags=re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    else:
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        s = lines[-1] if lines else s
    # Extract \boxed{...} if present
    mb = re.search(r"\\boxed\{([^}]+)\}", s)
    if mb:
        s = mb.group(1).strip()
    s = s.replace("$", "").replace(",", "").strip().rstrip(".")
    # If numeric answer exists, extract last number
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
    if nums:
        val = nums[-1]
        if "." in val:
            try:
                f = float(val)
                if abs(f - round(f)) < 1e-6:
                    return str(int(round(f)))
                return f"{f:.6g}"
            except Exception:
                return val
        return val
    return s.lower()


def normalize_token_answer(text: str) -> str:
    """Normalize node / choice / short token answer (e.g., N14, True, (A))."""
    if not text or not text.strip():
        return ""
    m = re.search(r"Answer:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    else:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        s = lines[-1] if lines else ""
    s = s.strip().rstrip(".,;:")
    return s


def eval_hellaswag_loglik(
    model_wrapper,
    tokenizer,
    n_samples: int = 200,
    seed: int = 42,
    use_loop: bool = False,
) -> dict[str, Any]:
    """0-shot conditional log-likelihood (acc_norm) on HellaSwag val split (1-pass K=1)."""
    from datasets import load_dataset

    ds = load_dataset("Rowan/hellaswag", split="validation")
    rng = random.Random(seed)
    idxs = rng.sample(range(len(ds)), min(n_samples, len(ds)))

    correct = 0
    total = 0
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    for idx in idxs:
        row = ds[idx]
        ctx = row["ctx"].strip()
        endings = row["endings"]
        gold = int(row["label"])

        ctx_ids = tokenizer.encode(ctx, add_special_tokens=True)
        scores = []
        for end in endings:
            full_ids = tokenizer.encode(ctx + " " + end.strip(), add_special_tokens=True)
            end_start = len(ctx_ids)
            if end_start >= len(full_ids):
                scores.append(-1e9)
                continue
            inp = torch.tensor([full_ids], dtype=torch.long, device=model_wrapper.device)
            with torch.no_grad():
                logits = model_wrapper.forward_plain_logits(inp, force_k=1 if not use_loop else None)
            # Score continuation tokens
            shift_logits = logits[0, end_start - 1 : -1, :].float()
            shift_labels = inp[0, end_start:]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            tok_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
            # acc_norm: normalized by character length of ending (lm-eval standard)
            scores.append(float(tok_lp.sum().item()) / max(1, len(end.strip())))

        pred = max(range(len(scores)), key=lambda i: scores[i])
        if pred == gold:
            correct += 1
        total += 1

    elapsed_ms = (time.time() - t0) * 1000.0 / max(1, total)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    return {
        "task": "hellaswag_val",
        "n": total,
        "acc": correct / max(1, total),
        "avg_latency_ms": round(elapsed_ms, 1),
        "peak_vram_gb": round(peak_gb, 2),
    }


def load_math500_subset(n: int = 60, seed: int = 42) -> list[dict[str, str]]:
    from datasets import load_dataset

    for repo in ["HuggingFaceH4/MATH-500", "hendrycks/competition_math"]:
        try:
            ds = load_dataset(repo, split="test")
            rows = list(ds)
            rng = random.Random(seed)
            rng.shuffle(rows)
            out = []
            for r in rows[:n]:
                ans = r.get("answer", "")
                if not ans and "solution" in r:
                    mb = re.search(r"\\boxed\{([^}]+)\}", r["solution"])
                    ans = mb.group(1) if mb else ""
                if ans:
                    out.append({"problem": r["problem"].strip(), "answer": str(ans).strip()})
            if out:
                return out
        except Exception:
            continue
    return []


def load_bbh_subset(n_per_task: int = 20, seed: int = 42) -> list[dict[str, str]]:
    from datasets import load_dataset

    subtasks = ["boolean_expressions", "date_understanding", "logical_deduction_three_objects", "navigate"]
    rng = random.Random(seed)
    out = []
    for st in subtasks:
        try:
            ds = load_dataset("lukaemon/bbh", st, split="test")
            rows = list(ds)
            rng.shuffle(rows)
            for r in rows[:n_per_task]:
                out.append({
                    "subtask": st,
                    "problem": r["input"].strip(),
                    "answer": r["target"].strip(),
                })
        except Exception:
            continue
    return out
