"""Dataset builders & unified formatting for LFM2.5-8B-A1B-Base 2D Looped MoE experiments.

Supports 3 training formats:
  1. `direct`      : Normal 1-pass text/QA (NO [LAT], K=1 fixed) to protect base knowledge.
  2. `single_lat`  : Stage 1-A format -> `Problem: ...\n<LAT>[T_vec]</LAT>\nAnswer: ...`
  3. `interleaved` : Stage 1-B format -> `Problem: ...\n<LAT>[T_vec]</LAT>\nMemo 1\n<LAT>[T_vec]</LAT>\n...\nAnswer: ...`

Also provides deterministic synthetic multi-hop diagnostic tasks (`synth_chain`, `synth_var`)
and unified evaluation loaders (GSM8K, MATH-500, HellaSwag, BBH, synth OOD).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class InterleavedSample:
    task: str
    mode: str  # "direct" | "single_lat" | "interleaved"
    prompt: str
    memos: list[str]  # empty for direct / single_lat
    answer: str
    depth: int = 1  # difficulty / hop count for diagnostics
    allow_loop: bool = True  # False for direct replay (K=1 fixed)


# ---------------------------------------------------------------------------
# 1. Synthetic Multi-Hop Diagnostic Tasks (Zero-leakage, depth-controlled)
# ---------------------------------------------------------------------------
_NODE_NAMES = [f"N{i:02d}" for i in range(24)]
_COLORS = ["red", "blue", "green"]


def gen_synth_chain_sample(
    rng: random.Random,
    depth: int,
    mode: str = "single_lat",
    n_nodes: int = 18,
) -> InterleavedSample:
    """Directed typed-edge graph traversal with distractors.

    Follow ONLY 'red' edges from start node for `depth` hops.
    In `single_lat`: zero intermediate text -> forces latent+loop computation.
    In `interleaved`: emit a terse 1-line memo every 2 hops (`h2: N07`), so each
    latent block must still resolve 2 hops wordlessly (strong zero-ablation signal).
    """
    nodes = rng.sample(_NODE_NAMES, n_nodes)
    chain = nodes[: depth + 1]
    edges: list[tuple[str, str, str]] = []
    # True red path
    for i in range(depth):
        edges.append((chain[i], "red", chain[i + 1]))
    # Distractor non-red edges from chain nodes
    for u in chain[:-1]:
        for col in ("blue", "green"):
            v = rng.choice([x for x in nodes if x != u])
            edges.append((u, col, v))
    # Extra distractor red edges from non-chain nodes
    non_chain = nodes[depth + 1 :]
    for u in non_chain:
        v = rng.choice([x for x in nodes if x != u])
        edges.append((u, "red", v))
        v2 = rng.choice([x for x in nodes if x != u])
        edges.append((u, rng.choice(("blue", "green")), v2))
    rng.shuffle(edges)

    edge_str = ", ".join(f"{u}-{c}->{v}" for u, c, v in edges)
    prompt = (
        f"Problem: Graph edges: {edge_str}. "
        f"Start at {chain[0]} and follow ONLY 'red' edges for exactly {depth} steps. "
        f"What node do you reach?"
    )
    memos: list[str] = []
    if mode == "interleaved" and depth >= 3:
        # Checkpoint every 2 hops (excluding final node which is Answer)
        for h in range(2, depth, 2):
            memos.append(f"s{h}={chain[h]}")
    return InterleavedSample(
        task="synth_chain",
        mode=mode,
        prompt=prompt,
        memos=memos,
        answer=chain[-1],
        depth=depth,
        allow_loop=True,
    )


def gen_synth_var_sample(
    rng: random.Random,
    depth: int,
    mode: str = "single_lat",
) -> InterleavedSample:
    """Multi-step shuffled variable dependency arithmetic with distractors.

    Variables are given in shuffled order; each step adds/subtracts a small int
    from the previous variable. Requires multi-hop resolution.
    """
    vars_pool = [f"v{i}" for i in range(1, 14)]
    used = rng.sample(vars_pool, depth + 4)
    chain = used[: depth + 1]
    distractors = used[depth + 1 :]

    vals: dict[str, int] = {}
    stmts: list[str] = []
    v0 = rng.randint(2, 19)
    vals[chain[0]] = v0
    stmts.append(f"{chain[0]} = {v0}")

    for i in range(1, depth + 1):
        prev = chain[i - 1]
        cur = chain[i]
        op = rng.choice(["+", "-"])
        k = rng.randint(1, 9)
        if op == "+":
            vals[cur] = vals[prev] + k
        else:
            vals[cur] = vals[prev] - k
        stmts.append(f"{cur} = {prev} {op} {k}")

    for d_var in distractors:
        ref = rng.choice(chain)
        k = rng.randint(1, 9)
        stmts.append(f"{d_var} = {ref} + {k}")

    rng.shuffle(stmts)
    stmt_str = "; ".join(stmts)
    target = chain[-1]
    prompt = f"Problem: Given {stmt_str}. Compute the exact integer value of {target}."

    memos: list[str] = []
    if mode == "interleaved" and depth >= 3:
        for h in range(2, depth, 2):
            memos.append(f"{chain[h]}={vals[chain[h]]}")

    return InterleavedSample(
        task="synth_var",
        mode=mode,
        prompt=prompt,
        memos=memos,
        answer=str(vals[target]),
        depth=depth,
        allow_loop=True,
    )


# ---------------------------------------------------------------------------
# 2. GSM8K Parser -> Terse 1-line equation memos (strips prose to prevent shortcut)
# ---------------------------------------------------------------------------
_CALC_RE = re.compile(r"<<([^<>]+)>>")


def parse_gsm8k_answer(ans_text: str) -> tuple[list[str], str]:
    """Extract terse equation memos from `<<expr=val>>` tags and final number after `####`."""
    m = re.search(r"####\s*([^\n]+)", ans_text)
    final_ans = m.group(1).strip().replace(",", "") if m else ""
    calcs = [c.strip() for c in _CALC_RE.findall(ans_text)]
    # Keep at most 4 concise intermediate memos (exclude trivial duplicate of final if >1)
    memos: list[str] = []
    for c in calcs:
        if len(c) <= 40:
            memos.append(c)
    if len(memos) > 4:
        # Keep evenly spaced + last intermediate
        idxs = sorted(set([0, len(memos) // 2, len(memos) - 2, len(memos) - 1]))
        memos = [memos[i] for i in idxs if 0 <= i < len(memos)]
    # Drop final memo if it just repeats the final answer right before Answer:
    if len(memos) >= 2 and memos[-1].split("=")[-1].strip().replace(",", "") == final_ans:
        memos = memos[:-1]
    return memos, final_ans


def load_gsm8k_samples(
    split: str = "train",
    mode: str = "interleaved",
    max_n: int | None = None,
    seed: int = 42,
) -> list[InterleavedSample]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    out: list[InterleavedSample] = []
    for row in ds:
        memos, ans = parse_gsm8k_answer(row["answer"])
        if not ans:
            continue
        out.append(
            InterleavedSample(
                task="gsm8k",
                mode=mode,
                prompt=f"Problem: {row['question'].strip()}",
                memos=memos if mode == "interleaved" else [],
                answer=ans,
                depth=max(1, len(memos) + 1),
                allow_loop=True,
            )
        )
    if max_n is not None and len(out) > max_n:
        rng = random.Random(seed)
        rng.shuffle(out)
        out = out[:max_n]
    return out


# ---------------------------------------------------------------------------
# 3. Direct 1-Pass Replay Samples (NO [LAT], K=1 fixed) -> Protects base knowledge
# ---------------------------------------------------------------------------
def load_direct_replay_samples(max_n: int = 1200, seed: int = 42) -> list[InterleavedSample]:
    """Build direct 1-pass English + Japanese knowledge/commonsense replay samples."""
    from datasets import load_dataset

    rng = random.Random(seed)
    out: list[InterleavedSample] = []

    # (a) ARC-Challenge / ARC-Easy train (multiple choice QA)
    try:
        arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
        for row in arc:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            out.append(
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
    except Exception as e:
        print(f"[warn] replay_arc load failed: {e}")

    # (b) BoolQ train (reading comprehension)
    try:
        bq = load_dataset("google/boolq", split="train")
        bq_list = list(bq)
        rng.shuffle(bq_list)
        for row in bq_list[:400]:
            passage = row["passage"].strip()[:600]
            ans = "Yes" if row["answer"] else "No"
            out.append(
                InterleavedSample(
                    task="replay_boolq",
                    mode="direct",
                    prompt=f"Passage: {passage}\nQuestion: {row['question'].strip()} (Yes or No)",
                    memos=[],
                    answer=ans,
                    depth=1,
                    allow_loop=False,
                )
            )
    except Exception as e:
        print(f"[warn] replay_boolq load failed: {e}")

    # (c) HellaSwag train subset: PLAIN continuation LM replay (no A/B/C wrapper!)
    # Directly preserves base conditional log-likelihood distribution for HellaSwag & general fluency!
    try:
        hs = load_dataset("Rowan/hellaswag", split="train")
        hs_idxs = rng.sample(range(len(hs)), min(500, len(hs)))
        for idx in hs_idxs:
            row = hs[idx]
            ctx = row["ctx"].strip()
            endings = row["endings"]
            lbl = int(row["label"])
            out.append(
                InterleavedSample(
                    task="replay_plain_lm",
                    mode="plain_lm",
                    prompt=ctx,
                    memos=[],
                    answer=" " + endings[lbl].strip(),
                    depth=1,
                    allow_loop=False,
                )
            )
    except Exception as e:
        print(f"[warn] replay_hellaswag load failed: {e}")

    # (d) Japanese general QA / math-free short QA (lightweight curated + dataset if available)
    ja_loaded = 0
    for ds_name, cfg_name, split_name in [
        ("shunk031/JGLUE", "JSQuAD", "train"),
        ("llm-jp/jaster", None, "train"),
    ]:
        if ja_loaded >= 200:
            break
        try:
            ds = load_dataset(ds_name, cfg_name, split=split_name) if cfg_name else load_dataset(ds_name, split=split_name)
            idxs = rng.sample(range(len(ds)), min(250, len(ds)))
            for idx in idxs:
                row = ds[idx]
                if "context" in row and "question" in row and "answers" in row:
                    ans_list = row["answers"].get("text", [])
                    if not ans_list:
                        continue
                    out.append(
                        InterleavedSample(
                            task="replay_ja",
                            mode="direct",
                            prompt=f"文脈: {row['context'][:500]}\n質問: {row['question']}",
                            memos=[],
                            answer=ans_list[0].strip(),
                            depth=1,
                            allow_loop=False,
                        )
                    )
                    ja_loaded += 1
        except Exception:
            continue

    rng.shuffle(out)
    return out[:max_n]


def build_stage1a_dataset(seed: int = 42) -> tuple[list[InterleavedSample], dict[str, list[InterleavedSample]]]:
    """Stage 1-A dataset: single_lat (1 block before Answer) + direct replay.
    Includes d=1 scaffolding alongside d=2..5 so continuous vectors acquire hop-tracking rapidly."""
    rng = random.Random(seed)
    train: list[InterleavedSample] = []
    # Synthetic multi-hop (depth 1..5 train, emphasizing d=1..3 for rapid latent-state acquisition)
    for d, cnt in [(1, 140), (2, 220), (3, 220), (4, 160), (5, 120)]:
        for _ in range(cnt):
            train.append(gen_synth_chain_sample(rng, depth=d, mode="single_lat"))
        for _ in range(cnt):
            train.append(gen_synth_var_sample(rng, depth=d, mode="single_lat"))
    # GSM8K single_lat subset
    train.extend(load_gsm8k_samples(split="train", mode="single_lat", max_n=600, seed=seed))
    # Direct replay (K=1, no [LAT]) ~25%
    train.extend(load_direct_replay_samples(max_n=750, seed=seed))
    rng.shuffle(train)

    val_rng = random.Random(seed + 999)
    val = {
        "synth_chain_id": [gen_synth_chain_sample(val_rng, depth=d, mode="single_lat") for d in [2, 3, 4, 5] for _ in range(25)],
        "synth_chain_ood": [gen_synth_chain_sample(val_rng, depth=d, mode="single_lat") for d in [6, 7] for _ in range(25)],
        "synth_var_id": [gen_synth_var_sample(val_rng, depth=d, mode="single_lat") for d in [2, 3, 4, 5] for _ in range(25)],
        "synth_var_ood": [gen_synth_var_sample(val_rng, depth=d, mode="single_lat") for d in [6, 7] for _ in range(25)],
        "gsm8k_val": load_gsm8k_samples(split="test", mode="single_lat", max_n=100, seed=seed + 1),
    }
    return train, val


def build_stage1b_dataset(seed: int = 101) -> tuple[list[InterleavedSample], dict[str, list[InterleavedSample]]]:
    """Stage 1-B dataset: interleaved ([LAT] + terse 1-line memos) + plain LM & QA direct replay."""
    rng = random.Random(seed)
    train: list[InterleavedSample] = []
    # Synthetic multi-hop (depth 2..6 interleaved; slightly richer on synth_var since arithmetic needs memos!)
    for d in [2, 3, 4, 5, 6]:
        for _ in range(130):
            train.append(gen_synth_chain_sample(rng, depth=d, mode="interleaved"))
        for _ in range(200):
            train.append(gen_synth_var_sample(rng, depth=d, mode="interleaved"))
    # GSM8K interleaved (terse <<expr=val>> memos)
    train.extend(load_gsm8k_samples(split="train", mode="interleaved", max_n=2200, seed=seed))
    # Direct + plain LM continuation replay (K=1 fixed, no [LAT]) ~30% to recover & lock HellaSwag!
    train.extend(load_direct_replay_samples(max_n=1400, seed=seed))
    rng.shuffle(train)

    val_rng = random.Random(seed + 999)
    val = {
        "synth_chain_id": [gen_synth_chain_sample(val_rng, depth=d, mode="interleaved") for d in [2, 3, 4, 5, 6] for _ in range(20)],
        "synth_chain_ood": [gen_synth_chain_sample(val_rng, depth=d, mode="interleaved") for d in [7, 8] for _ in range(25)],
        "synth_var_id": [gen_synth_var_sample(val_rng, depth=d, mode="interleaved") for d in [2, 3, 4, 5, 6] for _ in range(20)],
        "synth_var_ood": [gen_synth_var_sample(val_rng, depth=d, mode="interleaved") for d in [7, 8] for _ in range(25)],
        "gsm8k_val": load_gsm8k_samples(split="test", mode="interleaved", max_n=150, seed=seed + 1),
    }
    return train, val
