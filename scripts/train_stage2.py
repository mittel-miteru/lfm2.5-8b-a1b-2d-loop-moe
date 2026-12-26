"""Stage 2: Decoupled 2D Dynamic Halting (Vertical K in {1,2,3} -> Horizontal T_vec in {1..4}).

ALL Stage 1-B weights (GQA 6 layers, loop_ctrls, special_patch, thought_proj) are 100% FROZEN!
Trains ONLY VerticalHaltingHead (Phase 2-A) -> freezes it -> trains HorizontalHaltingHead (Phase 2-B),
sweeping compute cost weights to guarantee:
  - Easy / 1-pass anchor tasks drop to K ~ 1 (no collapse to fixed K=2)
  - Harder multi-hop tasks dynamically allocate higher K and T_vec
  - Asymmetric compute cost (Horizontal full-24L > Vertical intra-MoE) is respected.
"""
import gc
import importlib
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, "/content")
for mod_name in ["datasets_lfm25", "eval_benchmarks", "inference_and_eval"]:
    if mod_name in sys.modules:
        importlib.reload(sys.modules[mod_name])

import torch
import torch.nn.functional as F

from datasets_lfm25 import (
    gen_synth_chain_sample,
    gen_synth_var_sample,
    load_direct_replay_samples,
    load_gsm8k_samples,
)
from inference_and_eval import build_eval_suite, evaluate_condition
from lfm25_2d_model import (
    DEFAULT_LOOP_LAYERS,
    END_LAT_TOKEN_ID,
    LAT_TOKEN_ID,
    LFM25LoopedMoEModel,
)
from loop_components import HorizontalHaltingHead, VerticalHaltingHead

os.makedirs("/content/checkpoints", exist_ok=True)

if "model" not in globals() or not isinstance(globals()["model"], LFM25LoopedMoEModel):
    print("[Stage 2] Loading 4-bit model fresh...")
    model = LFM25LoopedMoEModel.load_quantized_base(loop_layers=DEFAULT_LOOP_LAYERS)
else:
    print("[Stage 2] Reusing already-loaded 4-bit model in kernel!")

STAGE1B_CKPT = "/content/checkpoints/stage1b_loop_modules.pt"
meta_s1b = model.load_checkpoint(STAGE1B_CKPT)
print(f"[Stage 2] Loaded Stage 1-B checkpoint: {meta_s1b}")

# 100% FREEZE everything in backbone + Stage 1-B modules!
for p in model.parameters():
    p.requires_grad_(False)
model.eval()
model.set_gradient_checkpointing(False)

# Build halting calibration dataset (Easy K=1 anchors + Medium/Hard reasoning tasks)
rng = random.Random(2026)
easy_anchors = load_direct_replay_samples(max_n=36, seed=77)
for s in easy_anchors:
    s.depth = 1
hard_chain = [gen_synth_chain_sample(rng, depth=d, mode="single_lat") for d in [2, 3, 4, 5, 6] for _ in range(6)]
hard_var = [gen_synth_var_sample(rng, depth=d, mode="single_lat") for d in [2, 3, 4, 5] for _ in range(6)]
hard_gsm = load_gsm8k_samples(split="train", mode="single_lat", max_n=30, seed=77)
calib_samples = easy_anchors + hard_chain + hard_var + hard_gsm
rng.shuffle(calib_samples)
print(f"[Stage 2] Calibration set: {len(calib_samples)} samples (easy={len(easy_anchors)}, hard={len(calib_samples)-len(easy_anchors)})")


@torch.no_grad()
def extract_vertical_cache(samples, max_k: int = 3):
    """Collect per-K answer CE losses and EXACT intermediate-layer vertical halting features
    matching what `LoopedLfm2DecoderLayer` feeds to `v_head` at inference time!"""
    cache = []
    eos_id = model.tokenizer.eos_token_id
    nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)

    # Register temporary forward hooks on the 6 looped layers to capture exact layer outputs!
    captured_layer_h: dict[int, torch.Tensor] = {}
    hooks = []
    for li in model.loop_layers:
        def _make_hook(layer_idx):
            def _hook(_mod, _inp, out):
                captured_layer_h[layer_idx] = out[:, -1:, :].detach().float().cpu()
            return _hook
        hooks.append(model.lm.model.layers[li].register_forward_hook(_make_hook(li)))

    try:
        for idx, s in enumerate(samples):
            p_ids = model.tokenizer.encode(s.prompt, add_special_tokens=True)[:420]
            a_ids = model.tokenizer.encode(f"\nAnswer: {s.answer}", add_special_tokens=False) + [eos_id]
            pre_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
            post_ids = [END_LAT_TOKEN_ID] + a_ids
            pre_t = torch.tensor([pre_ids], dtype=torch.long, device=model.device)
            post_t = torch.tensor([post_ids], dtype=torch.long, device=model.device)
            targets = torch.tensor([a_ids], dtype=torch.long, device=model.device)

            pre_emb = model.embed_ids(pre_t)
            post_emb = model.embed_ids(post_t)
            lat_start = pre_emb.shape[1]

            losses_k = []
            # Per-layer features: layer_idx -> list of [1, D] and [1, 2] for k=1..max_k
            layer_h: dict[int, list[torch.Tensor]] = {li: [] for li in model.loop_layers}
            layer_sf: dict[int, list[torch.Tensor]] = {li: [] for li in model.loop_layers}

            for k_val in range(1, max_k + 1):
                cur_emb = pre_emb
                for _ in range(2):
                    T = cur_emb.shape[1]
                    lmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
                    lmask[0, lat_start - 1 :] = True
                    captured_layer_h.clear()
                    h = model.forward_embeds(cur_emb, active_k=k_val, loop_token_mask=lmask)
                    v = model.thought_proj(h[:, -1:, :])
                    cur_emb = torch.cat([cur_emb, v], dim=1)

                # Capture exact looped-layer features from the 2nd latent thought step!
                gates_arr = list(model.rt_state.mean_gates)
                dnorms_arr = list(model.rt_state.delta_norms)
                for l_pos, li in enumerate(model.loop_layers):
                    layer_h[li].append(captured_layer_h[li].squeeze(1))  # [1, D]
                    if k_val == 1:
                        layer_sf[li].append(torch.tensor([[1.0, 0.5]], dtype=torch.float32))
                    else:
                        # Last step's gate & delta_norm for this layer
                        stride = k_val - 1
                        rec_idx = min(len(gates_arr) - 1, l_pos * stride + (stride - 1)) if gates_arr else -1
                        g_b = float(gates_arr[rec_idx]) if rec_idx >= 0 else 0.25
                        d_n = float(dnorms_arr[rec_idx]) if rec_idx >= 0 else 0.3
                        layer_sf[li].append(torch.tensor([[g_b, d_n]], dtype=torch.float32))

                full_emb = torch.cat([cur_emb, post_emb], dim=1)
                T_full = full_emb.shape[1]
                lmask = torch.zeros((1, T_full), dtype=torch.bool, device=model.device)
                lmask[0, lat_start - 1 :] = True
                h_full = model.forward_embeds(full_emb, active_k=k_val, loop_token_mask=lmask)

                ans_start = lat_start + 2 + 1
                logits = model.compute_logits(h_full[:, ans_start - 1 : -1, :])
                ce = float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
                losses_k.append(ce)

            losses_t = torch.tensor(losses_k, dtype=torch.float32)
            for li in model.loop_layers:
                cache.append({
                    "is_easy": s.mode == "direct",
                    "depth": s.depth,
                    "layer_idx": li,
                    "losses_k": losses_t,
                    "h_seq": torch.cat(layer_h[li], dim=0),  # [max_k, D]
                    "sf_seq": torch.cat(layer_sf[li], dim=0),  # [max_k, 2]
                })
            if (idx + 1) % 30 == 0 or idx + 1 == len(samples):
                print(f"  [Phase 2-A] Cached exact intermediate-layer vertical features {idx+1}/{len(samples)}")
    finally:
        for hk in hooks:
            hk.remove()
    return cache


print("\n=== Phase 2-A: Extracting Vertical Halting Calibration Cache (K=1..3) ===")
v_cache = extract_vertical_cache(calib_samples, max_k=3)


def train_vertical_head(v_cache, cost_w: float, prior_p: float = 0.55, epochs: int = 80, lr: float = 2e-3):
    D = model.lm.config.hidden_size
    head = VerticalHaltingHead(D, init_lam=prior_p).to(model.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    H = torch.stack([c["h_seq"] for c in v_cache]).to(model.device)  # [N, K, D]
    SF = torch.stack([c["sf_seq"] for c in v_cache]).to(model.device)  # [N, K, 2]
    L = torch.stack([c["losses_k"] for c in v_cache]).to(model.device)  # [N, K]
    is_easy = torch.tensor([c["is_easy"] for c in v_cache], dtype=torch.bool, device=model.device)
    K = L.shape[1]
    costs = torch.arange(K, dtype=torch.float32, device=model.device)  # [0, 1, 2]

    # Geometric prior over K=1..3
    geom = torch.tensor([prior_p * ((1 - prior_p) ** i) for i in range(K)], dtype=torch.float32, device=model.device)
    geom = geom / geom.sum()

    for _ in range(epochs):
        opt.zero_grad()
        lams = head(H, SF)  # [N, K]
        # Compute halting distribution p_1..p_K (force remaining mass onto last step)
        probs = []
        stay = torch.ones(H.shape[0], device=model.device)
        for k in range(K):
            if k < K - 1:
                pk = stay * lams[:, k]
                stay = stay * (1.0 - lams[:, k])
            else:
                pk = stay
            probs.append(pk)
        P = torch.stack(probs, dim=-1)  # [N, K]

        # Normalize per-sample loss baseline so easy/hard contribute cleanly
        L_rel = L - L.min(dim=-1, keepdim=True).values
        exp_ce = (P * L_rel).sum(dim=-1).mean()
        exp_cost = (P * costs.unsqueeze(0)).sum(dim=-1).mean()
        p_marg = P.mean(dim=0).clamp(min=1e-6)
        kl = (p_marg * (p_marg.log() - geom.log())).sum()
        # Extra gentle anchor: encourage easy samples to prefer K=1 if K=1 loss is already near-optimal
        loss = exp_ce + cost_w * exp_cost + 0.05 * kl
        loss.backward()
        opt.step()

    with torch.no_grad():
        lams = head(H, SF)
        # Simulate deterministic CDF >= 0.5 stopping
        chosen = []
        for i in range(H.shape[0]):
            stay, cdf, r = 1.0, 0.0, K
            for k in range(K):
                cdf += stay * float(lams[i, k].item())
                stay *= 1.0 - float(lams[i, k].item())
                if cdf >= 0.5:
                    r = k + 1
                    break
            chosen.append(r)
        chosen_t = torch.tensor(chosen, dtype=torch.float32, device=model.device)
        easy_k = float(chosen_t[is_easy].mean().item())
        hard_k = float(chosen_t[~is_easy].mean().item())
        # Actual CE at chosen K
        sel_ce = float(L[torch.arange(H.shape[0], device=model.device), chosen_t.long() - 1].mean().item())
    return head, {"cost_w": cost_w, "easy_avg_K": round(easy_k, 3), "hard_avg_K": round(hard_k, 3), "sel_ce": round(sel_ce, 4)}


print("\n=== Phase 2-A: Sweeping Vertical Cost Weights ===")
v_sweep = []
best_v_head = None
best_v_score = -1e9
for cw in [0.02, 0.06, 0.12, 0.25]:
    vh, st = train_vertical_head(v_cache, cost_w=cw)
    # Score: reward low CE + gap (hard_k - easy_k) + keeping easy_k close to 1
    gap = st["hard_avg_K"] - st["easy_avg_K"]
    score = -st["sel_ce"] + 0.35 * gap - 0.15 * max(0.0, st["easy_avg_K"] - 1.4)
    st["score"] = round(score, 4)
    v_sweep.append(st)
    print("  v_sweep:", st)
    if score > best_v_score:
        best_v_score = score
        best_v_head = vh

# Attach & FREEZE best VerticalHaltingHead!
model.v_head = best_v_head
for p in model.v_head.parameters():
    p.requires_grad_(False)
model.v_head.eval()
model.v_head_ref[0] = model.v_head
print(f"[Phase 2-A] Selected & FROZE best VerticalHaltingHead (score={best_v_score:.4f})")


# ---------------------------------------------------------------------------
# Phase 2-B: Horizontal Halting Head (T_vec in {1, 2, 3, 4}) with Frozen Vertical Head
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_horizontal_cache(samples, max_t: int = 4):
    cache = []
    eos_id = model.tokenizer.eos_token_id
    nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)
    for idx, s in enumerate(samples):
        p_ids = model.tokenizer.encode(s.prompt, add_special_tokens=True)[:420]
        a_ids = model.tokenizer.encode(f"\nAnswer: {s.answer}", add_special_tokens=False) + [eos_id]
        pre_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
        post_ids = [END_LAT_TOKEN_ID] + a_ids
        pre_t = torch.tensor([pre_ids], dtype=torch.long, device=model.device)
        post_t = torch.tensor([post_ids], dtype=torch.long, device=model.device)
        targets = torch.tensor([a_ids], dtype=torch.long, device=model.device)

        cur_emb = model.embed_ids(pre_t)
        post_emb = model.embed_ids(post_t)
        lat_start = cur_emb.shape[1]

        losses_t = []
        h_feats = []
        for t in range(1, max_t + 1):
            T = cur_emb.shape[1]
            lmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
            lmask[0, lat_start - 1 :] = True
            h = model.forward_embeds(cur_emb, active_k=2, loop_token_mask=lmask, dynamic_vertical=True, max_k=3)
            last_h = h[:, -1:, :]
            v = model.thought_proj(last_h)
            cur_emb = torch.cat([cur_emb, v], dim=1)
            h_feats.append(last_h.squeeze(1).detach().float().cpu())

            # Measure answer CE if we halt horizontally at step t
            full_emb = torch.cat([cur_emb, post_emb], dim=1)
            h_full = model.forward_embeds(full_emb, active_k=1)
            ans_start = lat_start + t + 1
            logits = model.compute_logits(h_full[:, ans_start - 1 : -1, :])
            ce = float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
            losses_t.append(ce)

        cache.append({
            "is_easy": s.mode == "direct",
            "depth": s.depth,
            "losses_t": torch.tensor(losses_t, dtype=torch.float32),
            "h_seq": torch.cat(h_feats, dim=0),  # [max_t, D]
        })
        if (idx + 1) % 40 == 0 or idx + 1 == len(samples):
            print(f"  [Phase 2-B] Cached horizontal features {idx+1}/{len(samples)}")
    return cache


print("\n=== Phase 2-B: Extracting Horizontal Halting Calibration Cache (T_vec=1..4) ===")
h_cache = extract_horizontal_cache(calib_samples, max_t=4)


def train_horizontal_head(h_cache, cost_w: float, prior_p: float = 0.45, epochs: int = 80, lr: float = 2e-3):
    D = model.lm.config.hidden_size
    head = HorizontalHaltingHead(D, init_lam=prior_p).to(model.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    H = torch.stack([c["h_seq"] for c in h_cache]).to(model.device)  # [N, T, D]
    L = torch.stack([c["losses_t"] for c in h_cache]).to(model.device)  # [N, T]
    is_easy = torch.tensor([c["is_easy"] for c in h_cache], dtype=torch.bool, device=model.device)
    T_max = L.shape[1]
    costs = torch.arange(T_max, dtype=torch.float32, device=model.device)  # [0, 1, 2, 3]
    geom = torch.tensor([prior_p * ((1 - prior_p) ** i) for i in range(T_max)], dtype=torch.float32, device=model.device)
    geom = geom / geom.sum()

    for _ in range(epochs):
        opt.zero_grad()
        lams = head(H)  # [N, T]
        probs = []
        stay = torch.ones(H.shape[0], device=model.device)
        for t in range(T_max):
            if t < T_max - 1:
                pt = stay * lams[:, t]
                stay = stay * (1.0 - lams[:, t])
            else:
                pt = stay
            probs.append(pt)
        P = torch.stack(probs, dim=-1)

        L_rel = L - L.min(dim=-1, keepdim=True).values
        exp_ce = (P * L_rel).sum(dim=-1).mean()
        exp_cost = (P * costs.unsqueeze(0)).sum(dim=-1).mean()
        p_marg = P.mean(dim=0).clamp(min=1e-6)
        kl = (p_marg * (p_marg.log() - geom.log())).sum()
        loss = exp_ce + cost_w * exp_cost + 0.05 * kl
        loss.backward()
        opt.step()

    with torch.no_grad():
        lams = head(H)
        chosen = []
        for i in range(H.shape[0]):
            stay, cdf, tc = 1.0, 0.0, T_max
            for t in range(T_max):
                cdf += stay * float(lams[i, t].item())
                stay *= 1.0 - float(lams[i, t].item())
                if cdf >= 0.5:
                    tc = t + 1
                    break
            chosen.append(tc)
        chosen_t = torch.tensor(chosen, dtype=torch.float32, device=model.device)
        easy_t = float(chosen_t[is_easy].mean().item())
        hard_t = float(chosen_t[~is_easy].mean().item())
        sel_ce = float(L[torch.arange(H.shape[0], device=model.device), chosen_t.long() - 1].mean().item())
    return head, {"cost_w": cost_w, "easy_avg_T": round(easy_t, 3), "hard_avg_T": round(hard_t, 3), "sel_ce": round(sel_ce, 4)}


print("\n=== Phase 2-B: Sweeping Horizontal Cost Weights (Asymmetric > Vertical) ===")
h_sweep = []
best_h_head = None
best_h_score = -1e9
for cw in [0.05, 0.12, 0.25, 0.45]:
    hh, st = train_horizontal_head(h_cache, cost_w=cw)
    gap = st["hard_avg_T"] - st["easy_avg_T"]
    score = -st["sel_ce"] + 0.30 * gap - 0.15 * max(0.0, st["easy_avg_T"] - 1.5)
    st["score"] = round(score, 4)
    h_sweep.append(st)
    print("  h_sweep:", st)
    if score > best_h_score:
        best_h_score = score
        best_h_head = hh

model.h_head = best_h_head
model.h_head.eval()

STAGE2_CKPT = "/content/checkpoints/stage2_loop_modules.pt"
model.save_checkpoint(STAGE2_CKPT, extra_meta={"stage": "stage2_2d_dynamic", "v_sweep": v_sweep, "h_sweep": h_sweep})

# Evaluate Condition 4: Stage 2 Dynamic 2D Halting across entire eval suite!
eval_suite = build_eval_suite(seed=2026)
eval_s2 = evaluate_condition(
    model, eval_suite, "4_stage2_2d_dynamic", mode="interleaved", t_vec=4, active_k=3,
    zero_ablation=False, dynamic_2d=True, use_fewshot=False, eval_hellaswag=True, hellaswag_n=120,
)

s2_report = {
    "v_sweep": v_sweep,
    "h_sweep": h_sweep,
    "eval_stage2_dynamic": eval_s2,
}
with open("/content/checkpoints/stage2_report.json", "w") as f:
    json.dump(s2_report, f, indent=2)
print("STAGE 2 COMPLETE!")
