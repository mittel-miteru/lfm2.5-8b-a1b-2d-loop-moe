"""Fast cached inference & unified 4-condition evaluation for LFM2.5-8B-A1B-Base 2D Looped MoE."""
from __future__ import annotations

import json
import math
import random
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

from datasets_lfm25 import (
    InterleavedSample,
    gen_synth_chain_sample,
    gen_synth_var_sample,
    load_gsm8k_samples,
)
from eval_benchmarks import (
    eval_hellaswag_loglik,
    load_bbh_subset,
    load_math500_subset,
    normalize_num_answer,
    normalize_token_answer,
)
from lfm25_2d_model import END_LAT_TOKEN_ID, LAT_TOKEN_ID, LFM25LoopedMoEModel


# Few-shot prompt prefixes for -Base model baseline & unified comparison
FEWSHOT_SYNTH_CHAIN = (
    "Problem: Graph edges: N01-red->N04, N01-blue->N02, N04-red->N09, N09-green->N03. "
    "Start at N01 and follow ONLY 'red' edges for exactly 2 steps. What node do you reach?\n"
    "Answer: N09\n\n"
)

FEWSHOT_SYNTH_VAR = (
    "Problem: Given v2 = v1 + 3; v1 = 5; v3 = v2 - 2. Compute the exact integer value of v3.\n"
    "Answer: 6\n\n"
)

FEWSHOT_GSM8K = (
    "Problem: Sam has 4 boxes with 6 apples each. He gives 5 apples away. How many apples are left?\n"
    "Step: 4*6=24\n"
    "Step: 24-5=19\n"
    "Answer: 19\n\n"
)

FEWSHOT_MATH = (
    "Problem: What is the value of 3^2 + 4^2?\n"
    "Step: 9+16=25\n"
    "Answer: 25\n\n"
)

FEWSHOT_BBH = (
    "Problem: Evaluate the boolean expression: ( True and False ) or True\n"
    "Answer: True\n\n"
)


@torch.no_grad()
def _forward_step_cached(
    model: LFM25LoopedMoEModel,
    inputs_embeds: torch.Tensor,
    cache: Any,
    active_k: int = 1,
    dynamic_vertical: bool = False,
    max_k: int = 3,
    is_lat_step: bool = False,
):
    bypass_mask = None
    if is_lat_step and model.bypass_conv_at_lat:
        bypass_mask = torch.ones((inputs_embeds.shape[0], inputs_embeds.shape[1]), dtype=torch.bool, device=model.device)
    model.rt_state.reset(
        active_k=active_k,
        loop_token_mask=None,
        bypass_conv_mask=bypass_mask,
        dynamic_vertical=dynamic_vertical,
        max_k=max_k,
    )
    with torch.amp.autocast("cuda", dtype=model.compute_dtype):
        out = model.lm.model(
            inputs_embeds=inputs_embeds.to(model.compute_dtype),
            cache=cache,
            use_cache=True,
        )
    return out.last_hidden_state, out.cache


@torch.no_grad()
def generate_unified(
    model: LFM25LoopedMoEModel,
    prompt: str,
    mode: str = "baseline",  # "baseline" | "single_lat" | "interleaved"
    t_vec: int = 2,
    active_k: int = 2,
    zero_ablation: bool = False,
    dynamic_2d: bool = False,
    max_k: int = 3,
    max_t_vec: int = 4,
    max_blocks: int = 4,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    """Unified cached greedy generator covering all 4 ablation conditions."""
    model.eval()
    t0 = time.time()
    eos_id = model.tokenizer.eos_token_id

    total_t_vec = 0
    k_samples: list[int] = []
    overlaps: list[float] = []
    memo_tokens = 0
    n_blocks = 0

    def run_lat_block(last_h: torch.Tensor, cache: Any) -> tuple[torch.Tensor, Any, int]:
        nonlocal total_t_vec, n_blocks
        n_blocks += 1
        steps_used = 0
        h_stay, h_cdf = 1.0, 0.0
        n_steps = max_t_vec if (dynamic_2d and model.h_head is not None) else t_vec

        for _ in range(n_steps):
            v = model.thought_proj(last_h)
            if zero_ablation:
                v = torch.zeros_like(v)
            h_out, cache = _forward_step_cached(
                model,
                v,
                cache=cache,
                active_k=active_k,
                dynamic_vertical=dynamic_2d,
                max_k=max_k,
                is_lat_step=True,
            )
            last_h = h_out[:, -1:, :]
            steps_used += 1
            total_t_vec += 1
            if model.rt_state.overlaps:
                overlaps.extend(model.rt_state.overlaps)
            if dynamic_2d and model.rt_state.chosen_ks:
                k_samples.extend(model.rt_state.chosen_ks)
            else:
                k_samples.append(active_k)

            if dynamic_2d and model.h_head is not None:
                lam_h = float(model.h_head(last_h).item())
                h_cdf += h_stay * lam_h
                h_stay *= 1.0 - lam_h
                if h_cdf >= 0.5:
                    break

        # Feed [/LAT] token to close latent block
        end_t = torch.tensor([[END_LAT_TOKEN_ID]], dtype=torch.long, device=model.device)
        end_emb = model.embed_ids(end_t)
        h_out, cache = _forward_step_cached(model, end_emb, cache=cache, active_k=1)
        return h_out[:, -1:, :], cache, steps_used

    # Prefill prompt (always K=1 for fast & clean prompt encoding)
    p_ids = model.tokenizer.encode(prompt, add_special_tokens=True)[:640]
    if mode in ("single_lat", "interleaved"):
        # Start with \n + [LAT]
        nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)
        init_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
    else:
        init_ids = p_ids

    inp = torch.tensor([init_ids], dtype=torch.long, device=model.device)
    emb = model.embed_ids(inp)
    h_out, cache = _forward_step_cached(model, emb, cache=None, active_k=1)
    last_h = h_out[:, -1:, :]

    if mode in ("single_lat", "interleaved"):
        last_h, cache, _ = run_lat_block(last_h, cache)
    else:
        k_samples.append(1)

    gen_ids: list[int] = []
    seen_answer = False
    after_ans_tokens = 0

    for _ in range(max_new_tokens):
        logits = model.compute_logits(last_h)[:, -1, :]
        # Suppress [LAT] in baseline or single_lat or once max_blocks reached
        if mode != "interleaved" or n_blocks >= max_blocks or seen_answer:
            logits[:, LAT_TOKEN_ID] = -1e9
        logits[:, END_LAT_TOKEN_ID] = -1e9
        nxt_id = int(logits.argmax(dim=-1).item())
        if nxt_id == eos_id:
            break

        if nxt_id == LAT_TOKEN_ID and mode == "interleaved" and n_blocks < max_blocks and not seen_answer:
            # Feed [LAT] and execute another latent block!
            lat_t = torch.tensor([[LAT_TOKEN_ID]], dtype=torch.long, device=model.device)
            h_out, cache = _forward_step_cached(model, model.embed_ids(lat_t), cache=cache, active_k=1)
            last_h, cache, _ = run_lat_block(h_out[:, -1:, :], cache)
            continue

        gen_ids.append(nxt_id)
        if not seen_answer:
            memo_tokens += 1
        else:
            after_ans_tokens += 1

        # Advance cache by 1 token (use K=1 on ordinary text decoding)
        tok_t = torch.tensor([[nxt_id]], dtype=torch.long, device=model.device)
        h_out, cache = _forward_step_cached(model, model.embed_ids(tok_t), cache=cache, active_k=1)
        last_h = h_out[:, -1:, :]

        # Check stop condition cleanly
        txt_now = model.tokenizer.decode(gen_ids, skip_special_tokens=True)
        if not seen_answer and "Answer:" in txt_now:
            seen_answer = True
            # Subtract the "Answer:" prefix tokens from memo count roughly
            memo_tokens = max(0, memo_tokens - 2)
        if seen_answer:
            after = txt_now.split("Answer:", 1)[1]
            if ("\n" in after and after.strip()) or after_ans_tokens >= 20:
                break
        elif mode == "baseline" and "\n\n" in txt_now:
            break

    trace = model.tokenizer.decode(gen_ids, skip_special_tokens=True)
    latency_ms = (time.time() - t0) * 1000.0
    return {
        "trace": trace,
        "n_blocks": n_blocks,
        "total_t_vec": total_t_vec,
        "avg_k": round(sum(k_samples) / max(1, len(k_samples)), 3),
        "memo_tokens": memo_tokens,
        "overlap_k0_k1": round(sum(overlaps) / max(1, len(overlaps)), 4) if overlaps else None,
        "latency_ms": round(latency_ms, 1),
    }


def build_eval_suite(seed: int = 2026) -> dict[str, list[dict[str, Any]]]:
    """Fixed deterministic evaluation suite shared across all 4 ablation conditions."""
    rng = random.Random(seed)
    suite: dict[str, list[dict[str, Any]]] = {}

    suite["synth_chain_id"] = [
        {"prompt": s.prompt, "answer": s.answer, "depth": s.depth, "kind": "token", "fewshot": FEWSHOT_SYNTH_CHAIN}
        for d in [2, 3, 4, 5]
        for s in [gen_synth_chain_sample(rng, depth=d, mode="single_lat") for _ in range(10)]
    ]
    suite["synth_chain_ood"] = [
        {"prompt": s.prompt, "answer": s.answer, "depth": s.depth, "kind": "token", "fewshot": FEWSHOT_SYNTH_CHAIN}
        for d in [6, 7]
        for s in [gen_synth_chain_sample(rng, depth=d, mode="single_lat") for _ in range(10)]
    ]
    suite["synth_var_id"] = [
        {"prompt": s.prompt, "answer": s.answer, "depth": s.depth, "kind": "num", "fewshot": FEWSHOT_SYNTH_VAR}
        for d in [2, 3, 4, 5]
        for s in [gen_synth_var_sample(rng, depth=d, mode="single_lat") for _ in range(10)]
    ]
    suite["synth_var_ood"] = [
        {"prompt": s.prompt, "answer": s.answer, "depth": s.depth, "kind": "num", "fewshot": FEWSHOT_SYNTH_VAR}
        for d in [6, 7]
        for s in [gen_synth_var_sample(rng, depth=d, mode="single_lat") for _ in range(10)]
    ]
    gsm = load_gsm8k_samples(split="test", mode="interleaved", max_n=50, seed=seed)
    suite["gsm8k"] = [
        {"prompt": s.prompt, "answer": s.answer, "depth": s.depth, "kind": "num", "fewshot": FEWSHOT_GSM8K}
        for s in gsm
    ]
    math_sub = load_math500_subset(n=30, seed=seed)
    suite["math500"] = [
        {"prompt": f"Problem: {r['problem']}", "answer": r["answer"], "depth": 3, "kind": "num", "fewshot": FEWSHOT_MATH}
        for r in math_sub
    ]
    bbh_sub = load_bbh_subset(n_per_task=10, seed=seed)
    suite["bbh"] = [
        {"prompt": f"Problem: {r['problem']}", "answer": r["answer"], "depth": 2, "kind": "token", "fewshot": FEWSHOT_BBH}
        for r in bbh_sub
    ]
    return suite


def evaluate_condition(
    model: LFM25LoopedMoEModel,
    suite: dict[str, list[dict[str, Any]]],
    condition_name: str,
    mode: str,
    t_vec: int = 2,
    active_k: int = 2,
    zero_ablation: bool = False,
    dynamic_2d: bool = False,
    use_fewshot: bool = False,
    eval_hellaswag: bool = True,
    hellaswag_n: int = 120,
    tasks_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Run full evaluation suite for one condition and return structured report."""
    torch.cuda.reset_peak_memory_stats()
    results: dict[str, Any] = {"condition": condition_name, "mode": mode, "tasks": {}}

    for tname, items in suite.items():
        if tasks_filter is not None and tname not in tasks_filter:
            continue
        correct = 0
        t_vecs, ks, memos, ovs, lats = [], [], [], [], []
        examples = []
        for idx, item in enumerate(items):
            p = (item["fewshot"] + item["prompt"]) if use_fewshot else item["prompt"]
            if mode == "baseline":
                p = p + "\n"
            res = generate_unified(
                model,
                p,
                mode=mode,
                t_vec=t_vec,
                active_k=active_k,
                zero_ablation=zero_ablation,
                dynamic_2d=dynamic_2d,
                max_new_tokens=96 if tname in ("gsm8k", "math500") else 48,
            )
            if item["kind"] == "num":
                pred = normalize_num_answer(res["trace"])
                gold = normalize_num_answer(item["answer"])
            else:
                pred = normalize_token_answer(res["trace"]).lower()
                gold = normalize_token_answer(item["answer"]).lower()
            ok = (pred == gold) or (gold in pred and len(pred) <= len(gold) + 4)
            if ok:
                correct += 1
            t_vecs.append(res["total_t_vec"])
            ks.append(res["avg_k"])
            memos.append(res["memo_tokens"])
            if res["overlap_k0_k1"] is not None:
                ovs.append(res["overlap_k0_k1"])
            lats.append(res["latency_ms"])
            if idx < 2:
                examples.append({"gold": gold, "pred": pred, "ok": ok, "trace": res["trace"][:160]})

        n = len(items)
        t_res = {
            "n": n,
            "acc": round(correct / max(1, n), 4),
            "avg_T_vec": round(sum(t_vecs) / max(1, n), 2),
            "avg_K": round(sum(ks) / max(1, n), 2),
            "avg_memo_tokens": round(sum(memos) / max(1, n), 2),
            "overlap_k0_k1": round(sum(ovs) / len(ovs), 4) if ovs else None,
            "avg_latency_ms": round(sum(lats) / max(1, n), 1),
            "examples": examples,
        }
        results["tasks"][tname] = t_res
        print(
            f"[{condition_name}] {tname:16s} | acc={t_res['acc']*100:5.1f}% (n={n:2d}) | "
            f"T={t_res['avg_T_vec']:.2f} K={t_res['avg_K']:.2f} memo={t_res['avg_memo_tokens']:.1f} "
            f"ov={t_res['overlap_k0_k1']} lat={t_res['avg_latency_ms']:.0f}ms"
        )

    if eval_hellaswag:
        hs = eval_hellaswag_loglik(model, model.tokenizer, n_samples=hellaswag_n, seed=42, use_loop=False)
        results["tasks"]["hellaswag"] = hs
        print(f"[{condition_name}] {'hellaswag':16s} | acc={hs['acc']*100:5.1f}% (n={hs['n']}) | lat={hs['avg_latency_ms']:.0f}ms")

    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    return results
