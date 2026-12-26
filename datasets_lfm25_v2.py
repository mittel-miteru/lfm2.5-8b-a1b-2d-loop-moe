"""v2 Improved Dataset Builders for LFM2.5-8B-A1B-Base 2D Looped MoE.

Key upgrades over v1:
  1. Context-preserving terse 1-line memos for GSM8K (keeps short semantic labels + equations,
     capped at ~36 tokens per memo instead of stripping all nouns/units).
  2. Adds MATH competition training split (train ONLY — zero overlap with MATH-500 test!).
  3. Upgrades `synth_var` interleaved memos to step every 1-2 hops with explicit `v_k=val`
     checkpoints + d=1..6 scaffolding so arithmetic state tracking scales cleanly.
  4. Adds BBH-style boolean / logical multi-step synthetic samples.
  5. Enriches `plain_lm` 1-pass replay (K=1 fixed, no [LAT]) for strict KL + HellaSwag lock.
"""
from __future__ import annotations

import random
import re
from typing import Any

from datasets_lfm25 import (
    InterleavedSample,
    gen_synth_chain_sample,
    gen_synth_var_sample,
)


def gen_synth_var_v2(rng: random.Random, depth: int) -> InterleavedSample:
    """Improved variable-chain arithmetic with explicit checkpoint memos every 1-2 hops."""
    vars_pool = [f"v{i}" for i in range(1, 14)]
    used = rng.sample(vars_pool, depth + 4)
    chain = used[: depth + 1]
    distractors = used[depth + 1 :]

    vals: dict[str, int] = {}
    stmts: list[str] = []
    v0 = rng.randint(2, 19)
    vals[chain[0]] = v0
    stmts.append(f"{chain[0]} = {v0}")

    ops_log: list[str] = []
    for i in range(1, depth + 1):
        prev = chain[i - 1]
        cur = chain[i]
        op = rng.choice(["+", "-"])
        k = rng.randint(1, 9)
        vals[cur] = vals[prev] + k if op == "+" else vals[prev] - k
        stmts.append(f"{cur} = {prev} {op} {k}")
        ops_log.append(f"{cur}={vals[prev]}{op}{k}={vals[cur]}")

    for d_var in distractors:
        ref = rng.choice(chain)
        k = rng.randint(1, 9)
        stmts.append(f"{d_var} = {ref} + {k}")

    rng.shuffle(stmts)
    prompt = f"Problem: Given {'; '.join(stmts)}. Compute the exact integer value of {chain[-1]}."

    # Emit terse equation memos: skip first anchor (resolved in [LAT]) and emit intermediate updates
    memos: list[str] = []
    if depth >= 2:
        # Emit at most 3 intermediate steps (combining or spacing evenly)
        step_indices = list(range(0, depth - 1))
        if len(step_indices) > 3:
            step_indices = [step_indices[0], step_indices[len(step_indices) // 2], step_indices[-1]]
        memos = [ops_log[idx] for idx in step_indices]

    return InterleavedSample(
        task="synth_var",
        mode="interleaved",
        prompt=prompt,
        memos=memos,
        answer=str(vals[chain[-1]]),
        depth=depth,
        allow_loop=True,
    )


def gen_synth_bool_sample(rng: random.Random, depth: int = 3) -> InterleavedSample:
    """Multi-step nested boolean evaluation (helps BBH boolean_expressions / logic)."""
    def make_atom():
        return rng.choice(["True", "False"])

    def eval_expr(e: str) -> bool:
        return bool(eval(e, {"__builtins__": {}}, {}))

    expr = f"( {make_atom()} {rng.choice(['and', 'or'])} {make_atom()} )"
    memos = []
    for i in range(depth - 1):
        val = eval_expr(expr)
        if i == 0:
            memos.append(f"inner={val}")
        op = rng.choice(["and", "or"])
        if rng.random() < 0.35:
            expr = f"( not {expr} {op} {make_atom()} )"
        else:
            expr = f"( {expr} {op} {make_atom()} )"
    ans = str(eval_expr(expr))
    prompt = f"Problem: Evaluate the boolean expression: {expr}"
    return InterleavedSample(
        task="synth_bool",
        mode="interleaved",
        prompt=prompt,
        memos=memos[:2],
        answer=ans,
        depth=depth,
        allow_loop=True,
    )


def parse_gsm8k_context_memos(ans_text: str) -> tuple[list[str], str]:
    """Keep concise, context-labeled 1-line memos from GSM8K instead of bare unlabeled equations."""
    m = re.search(r"####\s*([^\n]+)", ans_text)
    final_ans = m.group(1).strip().replace(",", "") if m else ""
    body = ans_text.split("####")[0].strip()
    # Clean <<expr=val>> tags into readable `expr=val`
    body_clean = re.sub(r"<<[^<>]+>>", "", body)
    raw_lines = [ln.strip() for ln in re.split(r"[\n]+", body_clean) if ln.strip()]

    memos: list[str] = []
    for ln in raw_lines:
        # Shorten overly long prose sentences to <= 120 chars while keeping equation + subject
        ln = re.sub(r"\s+", " ", ln).strip()
        if len(ln) > 110:
            # Prefer clause containing '='
            parts = [p.strip() for p in re.split(r"[.;]", ln) if p.strip()]
            eq_parts = [p for p in parts if "=" in p]
            ln = (eq_parts[0] if eq_parts else parts[0])[:110]
        if ln:
            memos.append(ln)

    # Compress to at most 3 concise checkpoints so [LAT] must bridge steps
    if len(memos) > 3:
        memos = [memos[0], memos[len(memos) // 2], memos[-1]]
    return memos, final_ans


def load_gsm8k_v2(max_n: int = 3200, seed: int = 42) -> list[InterleavedSample]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    out: list[InterleavedSample] = []
    for row in ds:
        memos, ans = parse_gsm8k_context_memos(row["answer"])
        if not ans:
            continue
        out.append(
            InterleavedSample(
                task="gsm8k",
                mode="interleaved",
                prompt=f"Problem: {row['question'].strip()}",
                memos=memos,
                answer=ans,
                depth=max(1, len(memos) + 1),
                allow_loop=True,
            )
        )
    rng = random.Random(seed)
    rng.shuffle(out)
    return out[:max_n]


def load_math_train_v2(max_n: int = 1000, seed: int = 42) -> list[InterleavedSample]:
    """Load competition MATH train split ONLY (zero overlap with MATH-500 test!)."""
    from datasets import load_dataset

    rows = []
    for repo, cfg in [
        ("DigitalLearningGmbH/MATH-lighteval", None),
        ("hendrycks/competition_math", None),
        ("EleutherAI/hendrycks_math", "algebra"),
    ]:
        try:
            ds = load_dataset(repo, cfg, split="train") if cfg else load_dataset(repo, split="train")
            rows = list(ds)
            if rows:
                print(f"[v2 data] Loaded {len(rows)} MATH train rows from {repo}")
                break
        except Exception as e:
            print(f"[v2 data] MATH repo {repo} skipped: {e}")

    out: list[InterleavedSample] = []
    for r in rows:
        sol = r.get("solution", "")
        prob = r.get("problem", "").strip()
        if not prob or len(prob) > 650:
            continue
        mb = re.findall(r"\\boxed\{([^{}]+)\}", sol)
        if not mb:
            continue
        ans = mb[-1].strip()
        if len(ans) > 24:
            continue
        # Extract 1-3 short key sentences from solution before final boxed answer
        sents = [s.strip() for s in re.split(r"(?<=[.\n])\s+", sol) if len(s.strip()) >= 8]
        memos = []
        for s in sents:
            if "\\boxed" in s and len(memos) >= 1:
                break
            s_clean = re.sub(r"\s+", " ", s)[:115]
            memos.append(s_clean)
            if len(memos) >= 3:
                break
        out.append(
            InterleavedSample(
                task="math_train",
                mode="interleaved",
                prompt=f"Problem: {prob}",
                memos=memos,
                answer=ans,
                depth=max(2, len(memos) + 1),
                allow_loop=True,
            )
        )
    rng = random.Random(seed)
    rng.shuffle(out)
    return out[:max_n]


def load_plain_lm_and_direct_replay_v2(max_plain: int = 900, max_qa: int = 400, seed: int = 42) -> tuple[list[InterleavedSample], list[InterleavedSample]]:
    """Return (plain_lm_samples_for_KL, direct_qa_samples) — ALL K=1 fixed, no [LAT]."""
    from datasets import load_dataset

    rng = random.Random(seed)
    plain_samples: list[InterleavedSample] = []
    qa_samples: list[InterleavedSample] = []

    try:
        hs = load_dataset("Rowan/hellaswag", split="train")
        for idx in rng.sample(range(len(hs)), min(max_plain, len(hs))):
            row = hs[idx]
            lbl = int(row["label"])
            plain_samples.append(
                InterleavedSample(
                    task="replay_plain_lm",
                    mode="plain_lm",
                    prompt=row["ctx"].strip(),
                    memos=[],
                    answer=" " + row["endings"][lbl].strip(),
                    depth=1,
                    allow_loop=False,
                )
            )
    except Exception as e:
        print(f"[v2 data] plain_lm load warn: {e}")

    try:
        arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
        arc_list = list(arc)
        rng.shuffle(arc_list)
        for row in arc_list[: max_qa // 2]:
            opts = "\n".join(f"{l}. {t}" for l, t in zip(row["choices"]["label"], row["choices"]["text"]))
            qa_samples.append(
                InterleavedSample(
                    task="replay_arc",
                    mode="direct",
                    prompt=f"Question: {row['question'].strip()}\n{opts}",
                    memos=[],
                    answer=row["answerKey"].strip(),
                    depth=1,
                    allow_loop=False,
                )
            )
    except Exception:
        pass

    try:
        bq = load_dataset("google/boolq", split="train")
        bq_list = list(bq)
        rng.shuffle(bq_list)
        for row in bq_list[: max_qa // 2]:
            qa_samples.append(
                InterleavedSample(
                    task="replay_boolq",
                    mode="direct",
                    prompt=f"Passage: {row['passage'].strip()[:500]}\nQuestion: {row['question'].strip()} (Yes or No)",
                    memos=[],
                    answer="Yes" if row["answer"] else "No",
                    depth=1,
                    allow_loop=False,
                )
            )
    except Exception:
        pass

    return plain_samples, qa_samples


def build_v2_dataset(seed: int = 2026) -> tuple[list[InterleavedSample], list[InterleavedSample]]:
    """Build v2 balanced dataset: returns (all_train_samples, plain_lm_samples_for_kl_cache)."""
    rng = random.Random(seed)
    train: list[InterleavedSample] = []

    # 1. GSM8K context-preserving interleaved (~35%)
    train.extend(load_gsm8k_v2(max_n=2200, seed=seed))
    # 2. MATH competition train interleaved (~14%)
    train.extend(load_math_train_v2(max_n=900, seed=seed))
    # 3. Synthetic multi-hop chain + improved synth_var + synth_bool (~21%)
    for d, cnt in [(2, 90), (3, 100), (4, 100), (5, 90), (6, 80)]:
        for _ in range(cnt):
            train.append(gen_synth_chain_sample(rng, depth=d, mode="interleaved"))
    for d, cnt in [(1, 80), (2, 140), (3, 140), (4, 120), (5, 100), (6, 80)]:
        for _ in range(cnt):
            train.append(gen_synth_var_v2(rng, depth=d))
    for d in [2, 3, 4]:
        for _ in range(90):
            train.append(gen_synth_bool_sample(rng, depth=d))

    # 4. Plain LM + Direct QA replay (~30%, K=1 fixed, no [LAT], with Top-32 KL cache on plain_lm!)
    plain_lm, qa_replay = load_plain_lm_and_direct_replay_v2(max_plain=1100, max_qa=500, seed=seed)
    train.extend(plain_lm)
    train.extend(qa_replay)
    rng.shuffle(train)
    return train, plain_lm
