"""Industry-Standard 7-Benchmark Evaluation Harness (Same Harness: Vanilla LFM2.5-8B-A1B-Base vs v2 2D-Looped MoE).

Matches the 7 standard benchmarks from Lollipop-0.6B:
  Part 1 (0-shot conditional log-likelihood, lm-eval style, K=1):
    1. MMLU          (57 subjects stratified, 10/subj -> n=570)
    2. ARC-Challenge (official test, n=500)
    3. WinoGrande    (official val, FULL n=1,267)
    4. HellaSwag     (official val, acc_norm, n=500)
  Part 2 (Generative reasoning: Vanilla 1-pass CoT vs v2 Stage 2-K2 2D Dynamic vs v2 Stage 1-B Fixed):
    5. BBH           (10 diverse subtasks x 20 -> n=200)
    6. GSM8K         (official test, n=200)
    7. MATH-500      (official test, n=100)

Saves incremental JSON after EVERY benchmark so nothing is ever lost.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import random
import re
import sys
import time
from typing import Any

sys.path.insert(0, "/content")
for mod_name in ["loop_components", "lfm25_2d_model", "eval_benchmarks", "inference_and_eval"]:
    if mod_name in sys.modules:
        importlib.reload(sys.modules[mod_name])

import torch
import torch.nn.functional as F
from datasets import load_dataset

from eval_benchmarks import normalize_num_answer, normalize_token_answer
import inference_and_eval as iev
from lfm25_2d_model import DEFAULT_LOOP_LAYERS, LFM25LoopedMoEModel

os.makedirs("/content/eval_results", exist_ok=True)
REPORT_PATH = "/content/eval_results/standard_7bench_report.json"


def load_or_init_report() -> dict[str, Any]:
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH) as f:
            return json.load(f)
    return {"hardware": {}, "part1_loglik": {}, "part2_generative": {}}


def save_report(rep: dict[str, Any]) -> None:
    with open(REPORT_PATH, "w") as f:
        json.dump(rep, f, indent=2)


@torch.no_grad()
def score_choices_loglik(
    model: LFM25LoopedMoEModel,
    context: str,
    choices: list[str],
    norm_by_char: bool = False,
) -> int:
    """lm-eval style 0-shot conditional log-likelihood over candidate continuations (K=1)."""
    tok = model.tokenizer
    ctx_ids = tok.encode(context, add_special_tokens=True)
    scores = []
    for ch in choices:
        full_ids = tok.encode(context + ch, add_special_tokens=True)
        start = len(ctx_ids)
        if start >= len(full_ids):
            # Fallback: tokenize continuation separately if BPE merged boundary
            ch_ids = tok.encode(ch, add_special_tokens=False)
            if not ch_ids:
                scores.append(-1e9)
                continue
            full_ids = ctx_ids + ch_ids
            start = len(ctx_ids)
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        logits = model.forward_plain_logits(inp, force_k=1)
        shift_logits = logits[0, start - 1 : -1, :].float()
        shift_labels = inp[0, start:]
        lp = F.log_softmax(shift_logits, dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        s = float(lp.sum().item())
        if norm_by_char:
            s = s / max(1, len(ch.strip()))
        scores.append(s)
    return max(range(len(scores)), key=lambda i: scores[i])


# ---------------------------------------------------------------------------
# Part 1: 4 Standard 0-Shot Log-Likelihood Benchmarks
# ---------------------------------------------------------------------------
def build_part1_datasets(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    out: dict[str, list[dict[str, Any]]] = {}

    # 1. MMLU (57 subjects x 10 = 570)
    print("[Data] Loading MMLU (cais/mmlu, all, test)...")
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[dict]] = {}
    for r in mmlu_ds:
        by_subj.setdefault(r["subject"], []).append(r)
    mmlu_items = []
    letters = ["A", "B", "C", "D"]
    for subj in sorted(by_subj.keys()):
        rows = by_subj[subj]
        rng.shuffle(rows)
        for r in rows[:10]:
            opts = "\n".join(f"{letters[i]}. {r['choices'][i]}" for i in range(4))
            ctx = f"Question: {r['question'].strip()}\n{opts}\nAnswer:"
            mmlu_items.append({"ctx": ctx, "choices": [f" {l}" for l in letters], "gold": int(r["answer"]), "norm": False})
    out["mmlu"] = mmlu_items

    # 2. ARC-Challenge (test, n=500)
    print("[Data] Loading ARC-Challenge (test)...")
    arc_ds = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    rng.shuffle(arc_ds)
    arc_items = []
    for r in arc_ds[:500]:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        gold = labels.index(r["answerKey"])
        ctx = f"Question: {r['question'].strip()}\nAnswer:"
        arc_items.append({"ctx": ctx, "choices": [" " + t.strip() for t in texts], "gold": gold, "norm": True})
    out["arc_challenge"] = arc_items

    # 3. WinoGrande (xl val, FULL n=1,267)
    print("[Data] Loading WinoGrande (winogrande_xl, validation)...")
    wg_ds = list(load_dataset("allenai/winogrande", "winogrande_xl", split="validation"))
    wg_items = []
    for r in wg_ds:
        sent = r["sentence"]
        if "_" not in sent:
            continue
        idx_u = sent.index("_")
        # lm-eval standard: score suffix conditioned on prefix + option1 vs prefix + option2
        # Approximated via comparing full sentence loglik of option1 vs option2 (exact for equal-prefix)
        prefix = sent[:idx_u]
        suffix = sent[idx_u + 1 :]
        c1 = r["option1"] + suffix
        c2 = r["option2"] + suffix
        gold = 0 if str(r["answer"]).strip() == "1" else 1
        wg_items.append({"ctx": prefix, "choices": [c1, c2], "gold": gold, "norm": False})
    out["winogrande"] = wg_items

    # 4. HellaSwag (val, n=500, acc_norm)
    print("[Data] Loading HellaSwag (validation)...")
    hs_ds = list(load_dataset("Rowan/hellaswag", split="validation"))
    rng.shuffle(hs_ds)
    hs_items = []
    for r in hs_ds[:500]:
        hs_items.append({
            "ctx": r["ctx"].strip(),
            "choices": [" " + e.strip() for e in r["endings"]],
            "gold": int(r["label"]),
            "norm": True,
        })
    out["hellaswag"] = hs_items
    print("[Data] Part 1 sizes:", {k: len(v) for k, v in out.items()})
    return out


def eval_part1_model(model: LFM25LoopedMoEModel, datasets: dict[str, list[dict[str, Any]]], model_tag: str, rep: dict[str, Any]) -> None:
    model.eval()
    rep["part1_loglik"].setdefault(model_tag, {})
    for bname, items in datasets.items():
        if bname in rep["part1_loglik"][model_tag]:
            print(f"[Part 1] Skipping already-completed {model_tag}/{bname}")
            continue
        t0 = time.time()
        correct = 0
        for idx, it in enumerate(items):
            pred = score_choices_loglik(model, it["ctx"], it["choices"], norm_by_char=it["norm"])
            if pred == it["gold"]:
                correct += 1
            if (idx + 1) % 200 == 0:
                print(f"  [{model_tag}] {bname} {idx+1}/{len(items)} acc={correct/(idx+1)*100:.1f}% ({time.time()-t0:.0f}s)")
        acc = round(correct / max(1, len(items)), 4)
        elapsed = round(time.time() - t0, 1)
        rep["part1_loglik"][model_tag][bname] = {"n": len(items), "acc": acc, "sec": elapsed}
        save_report(rep)
        print(f"[Part 1 DONE] {model_tag:14s} | {bname:14s} | acc={acc*100:5.2f}% (n={len(items)}) [{elapsed:.0f}s]")


# ---------------------------------------------------------------------------
# Part 2: 3 Standard Generative Benchmarks (BBH 10 tasks n=200, GSM8K n=200, MATH-500 n=100)
# ---------------------------------------------------------------------------
BBH_10_SUBTASKS = [
    "boolean_expressions",
    "date_understanding",
    "logical_deduction_three_objects",
    "navigate",
    "causal_judgement",
    "disambiguation_qa",
    "formal_fallacies",
    "movie_recommendation",
    "sports_understanding",
    "web_of_lies",
]

FEWSHOT_GSM8K = (
    "Problem: Sam has 4 boxes with 6 apples each. He gives 5 apples away. How many apples are left?\n"
    "Step: Apples in boxes = 4 * 6 = 24\n"
    "Step: Apples left = 24 - 5 = 19\n"
    "Answer: 19\n\n"
)

FEWSHOT_MATH = (
    "Problem: What is the value of $3^2 + 4^2$?\n"
    "Step: 3^2 = 9 and 4^2 = 16, so 9 + 16 = 25.\n"
    "Answer: 25\n\n"
)


def build_part2_datasets(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    out: dict[str, list[dict[str, Any]]] = {}

    # 5. BBH (10 subtasks x 20 = 200; hold out 1 fixed example per subtask as format anchor for BOTH models!)
    bbh_items = []
    for st in BBH_10_SUBTASKS:
        try:
            ds = list(load_dataset("lukaemon/bbh", st, split="test"))
            rng.shuffle(ds)
            ex = ds[0]
            fmt_prefix = f"Problem: {ex['input'].strip()}\nAnswer: {ex['target'].strip()}\n\n"
            for r in ds[1:21]:
                bbh_items.append({
                    "subtask": st,
                    "prompt": f"Problem: {r['input'].strip()}",
                    "fewshot_prefix": fmt_prefix,
                    "answer": r["target"].strip(),
                    "kind": "token",
                })
        except Exception as e:
            print(f"[warn] BBH {st} skipped: {e}")
    out["bbh"] = bbh_items

    # 6. GSM8K (official test, n=200)
    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="test"))
    rng.shuffle(gsm_ds)
    gsm_items = []
    for r in gsm_ds[:200]:
        m = re.search(r"####\s*([^\n]+)", r["answer"])
        ans = m.group(1).strip().replace(",", "") if m else ""
        if ans:
            gsm_items.append({
                "prompt": f"Problem: {r['question'].strip()}",
                "fewshot_prefix": FEWSHOT_GSM8K,
                "answer": ans,
                "kind": "num",
            })
    out["gsm8k"] = gsm_items

    # 7. MATH-500 (official test, n=100)
    math_ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    rng.shuffle(math_ds)
    math_items = []
    for r in math_ds[:100]:
        ans = str(r.get("answer", "")).strip()
        if ans:
            math_items.append({
                "prompt": f"Problem: {r['problem'].strip()}",
                "fewshot_prefix": FEWSHOT_MATH,
                "answer": ans,
                "kind": "num",
            })
    out["math500"] = math_items
    print("[Data] Part 2 sizes:", {k: len(v) for k, v in out.items()})
    return out


def match_answer(pred_trace: str, gold_raw: str, kind: str) -> tuple[bool, str, str]:
    if kind == "num":
        p = normalize_num_answer(pred_trace)
        g = normalize_num_answer(gold_raw)
        ok = (p == g)
        return ok, p, g
    p = normalize_token_answer(pred_trace).lower()
    g = normalize_token_answer(gold_raw).lower()
    # Handle (A) vs A matching cleanly for BBH multiple-choice
    p_clean = p.strip("()")
    g_clean = g.strip("()")
    ok = (p == g) or (p_clean == g_clean and len(g_clean) <= 3) or (g in p and len(p) <= len(g) + 4)
    return ok, p, g


def eval_part2_model(
    model: LFM25LoopedMoEModel,
    datasets: dict[str, list[dict[str, Any]]],
    model_tag: str,
    mode: str,
    dynamic_2d: bool,
    active_k: int,
    t_vec: int,
    use_fewshot_on_all: bool,
    use_fewshot_on_bbh: bool,
    rep: dict[str, Any],
) -> None:
    model.eval()
    rep["part2_generative"].setdefault(model_tag, {})
    for bname, items in datasets.items():
        if bname in rep["part2_generative"][model_tag]:
            print(f"[Part 2] Skipping already-completed {model_tag}/{bname}")
            continue
        t0 = time.time()
        correct = 0
        t_vecs, ks, memos, ovs, lats = [], [], [], [], []
        for idx, it in enumerate(items):
            use_fs = use_fewshot_on_all or (use_fewshot_on_bbh and bname == "bbh")
            p = (it["fewshot_prefix"] + it["prompt"]) if use_fs else it["prompt"]
            if mode == "baseline":
                p = p + "\n"
            res = iev.generate_unified(
                model,
                p,
                mode=mode,
                t_vec=t_vec,
                active_k=active_k,
                zero_ablation=False,
                dynamic_2d=dynamic_2d,
                max_k=2,
                max_t_vec=3,
                max_new_tokens=160 if bname in ("gsm8k", "math500") else 64,
            )
            ok, _, _ = match_answer(res["trace"], it["answer"], it["kind"])
            if ok:
                correct += 1
            t_vecs.append(res["total_t_vec"])
            ks.append(res["avg_k"])
            memos.append(res["memo_tokens"])
            if res["overlap_k0_k1"] is not None:
                ovs.append(res["overlap_k0_k1"])
            lats.append(res["latency_ms"])
            if (idx + 1) % 50 == 0:
                print(f"  [{model_tag}] {bname} {idx+1}/{len(items)} acc={correct/(idx+1)*100:.1f}% ({time.time()-t0:.0f}s)")

        n = len(items)
        entry = {
            "n": n,
            "acc": round(correct / max(1, n), 4),
            "avg_T_vec": round(sum(t_vecs) / max(1, n), 2),
            "avg_K": round(sum(ks) / max(1, n), 2),
            "avg_memo_tokens": round(sum(memos) / max(1, n), 1),
            "overlap_k0_k1": round(sum(ovs) / len(ovs), 4) if ovs else None,
            "avg_latency_ms": round(sum(lats) / max(1, n), 1),
            "sec": round(time.time() - t0, 1),
        }
        rep["part2_generative"][model_tag][bname] = entry
        save_report(rep)
        print(
            f"[Part 2 DONE] {model_tag:16s} | {bname:8s} | acc={entry['acc']*100:5.2f}% (n={n}) | "
            f"T={entry['avg_T_vec']:.2f} K={entry['avg_K']:.2f} memo={entry['avg_memo_tokens']:.1f} "
            f"ov={entry['overlap_k0_k1']} [{entry['sec']:.0f}s]"
        )


def main():
    part = os.environ.get("EVAL_PART", "all")
    print(f"[7bench] Running part={part}")

    props = torch.cuda.get_device_properties(0)
    rep = load_or_init_report()
    rep["hardware"] = {"gpu": props.name, "vram_gb": round(props.total_memory / (1024**3), 2)}
    save_report(rep)

    # Load clean 4-bit base once (reused in kernel if already loaded)
    global model
    if "model" not in globals() or not isinstance(globals()["model"], LFM25LoopedMoEModel):
        model = LFM25LoopedMoEModel.load_quantized_base(
            loop_layers=DEFAULT_LOOP_LAYERS,
            max_extra_loops=2,
            gate_init_bias=-2.2,
            use_shared_expert=True,
            shared_expert_dim=512,
        )
    # Save Step-0 vanilla weights snapshot to swap cleanly without reloading 4-bit experts!
    VANILLA_CKPT = "/content/eval_results/vanilla_step0.pt"
    if not os.path.exists(VANILLA_CKPT):
        model.save_checkpoint(VANILLA_CKPT, extra_meta={"tag": "vanilla"})

    V2_S2_K2_CKPT = "/content/v2_stage2_k2_loop_modules.pt"
    V2_S1B_CKPT = "/content/v2_stage2_k2_loop_modules.pt"  # Stage 2 froze 100% of Stage 1-B weights!

    if part in ("part1", "all"):
        p1_data = build_part1_datasets(seed=42)
        print("\n================ PART 1: VANILLA LFM2.5-8B-A1B-Base ================")
        model.load_checkpoint(VANILLA_CKPT)
        eval_part1_model(model, p1_data, "vanilla_base", rep)

        print("\n================ PART 1: LFM2.5-2D-Looped-MoE v2 ================")
        model.load_checkpoint(V2_S2_K2_CKPT)
        eval_part1_model(model, p1_data, "v2_2d_loop_moe", rep)

    if part in ("part2", "all"):
        p2_data = build_part2_datasets(seed=42)
        print("\n================ PART 2: VANILLA LFM2.5-8B-A1B-Base (1-pass CoT) ================")
        model.load_checkpoint(VANILLA_CKPT)
        eval_part2_model(
            model, p2_data, "vanilla_base", mode="baseline", dynamic_2d=False,
            active_k=1, t_vec=0, use_fewshot_on_all=True, use_fewshot_on_bbh=True, rep=rep,
        )

        print("\n================ PART 2: v2 Stage 2-K2 (2D Dynamic Halting) ================")
        model.load_checkpoint(V2_S2_K2_CKPT)
        eval_part2_model(
            model, p2_data, "v2_stage2_k2", mode="interleaved", dynamic_2d=True,
            active_k=2, t_vec=3, use_fewshot_on_all=False, use_fewshot_on_bbh=True, rep=rep,
        )

        if os.path.exists(V2_S1B_CKPT):
            print("\n================ PART 2: v2 Stage 1-B (Fixed 2D K=2, T=2) ================")
            model.load_checkpoint(V2_S1B_CKPT)
            eval_part2_model(
                model, p2_data, "v2_stage1b", mode="interleaved", dynamic_2d=False,
                active_k=2, t_vec=2, use_fewshot_on_all=False, use_fewshot_on_bbh=True, rep=rep,
            )

    print("\n=== STANDARD 7-BENCHMARK EVAL COMPLETE! ===")


if __name__ == "__main__":
    main()
