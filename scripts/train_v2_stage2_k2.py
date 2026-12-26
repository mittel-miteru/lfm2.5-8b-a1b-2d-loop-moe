"""v2 Stage 2-K2 Refinement: Calibrate Vertical Halting strictly within trained range K in {1, 2}
(eliminating untrained K=3 overshoot on synth_chain_ood and premature K=1 collapse on GSM8K),
then re-calibrate Horizontal Halting (T_vec in {1..3}) and run Condition 4 full evaluation."""
import importlib
import json
import os
import random
import sys

sys.path.insert(0, "/content")
for mod_name in ["datasets_lfm25", "datasets_lfm25_v2", "eval_benchmarks", "inference_and_eval"]:
    if mod_name in sys.modules:
        importlib.reload(sys.modules[mod_name])

import torch
import torch.nn.functional as F

from datasets_lfm25 import gen_synth_chain_sample, load_direct_replay_samples
from datasets_lfm25_v2 import gen_synth_var_v2, load_gsm8k_v2
import inference_and_eval as iev
from lfm25_2d_model import (
    DEFAULT_LOOP_LAYERS,
    END_LAT_TOKEN_ID,
    LAT_TOKEN_ID,
    LFM25LoopedMoEModel,
)
from loop_components import HorizontalHaltingHead, VerticalHaltingHead

os.makedirs("/content/checkpoints_v2", exist_ok=True)

if "model" not in globals() or not isinstance(globals()["model"], LFM25LoopedMoEModel):
    model = LFM25LoopedMoEModel.load_quantized_base(
        loop_layers=DEFAULT_LOOP_LAYERS,
        max_extra_loops=2,
        gate_init_bias=-2.2,
        use_shared_expert=True,
        shared_expert_dim=512,
    )

model.load_checkpoint("/content/checkpoints_v2/v2_stage1b_loop_modules.pt")
for p in model.parameters():
    p.requires_grad_(False)
model.eval()
model.set_gradient_checkpointing(False)

rng = random.Random(303)
easy_anchors = load_direct_replay_samples(max_n=36, seed=99)
for s in easy_anchors:
    s.depth = 1
hard_chain = [gen_synth_chain_sample(rng, depth=d, mode="single_lat") for d in [2, 3, 4, 5, 6] for _ in range(6)]
hard_var = [gen_synth_var_v2(rng, depth=d) for d in [2, 3, 4, 5] for _ in range(6)]
hard_gsm = load_gsm8k_v2(max_n=36, seed=99)
calib_samples = easy_anchors + hard_chain + hard_var + hard_gsm
rng.shuffle(calib_samples)
print(f"[v2 Stage 2-K2] Calibration set: {len(calib_samples)} (max_k=2 strictly within trained range!)")


@torch.no_grad()
def extract_vertical_cache_k2(samples):
    """Evaluate K in {1, 2} using the actual first target segment (first Step memo or Answer)
    so GSM8K / interleaved tasks measure the true K=2 benefit!"""
    cache = []
    eos_id = model.tokenizer.eos_token_id
    nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)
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
            # Target right after first [/LAT]: first memo if interleaved, else Answer!
            if s.memos:
                tgt_str = f"\nStep: {s.memos[0]}\n"
                t_ids = model.tokenizer.encode(tgt_str, add_special_tokens=False)[:36]
            else:
                t_ids = model.tokenizer.encode(f"\nAnswer: {s.answer}", add_special_tokens=False) + [eos_id]
            pre_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
            post_ids = [END_LAT_TOKEN_ID] + t_ids
            pre_emb = model.embed_ids(torch.tensor([pre_ids], dtype=torch.long, device=model.device))
            post_emb = model.embed_ids(torch.tensor([post_ids], dtype=torch.long, device=model.device))
            targets = torch.tensor([t_ids], dtype=torch.long, device=model.device)
            lat_start = pre_emb.shape[1]

            losses_k = []
            layer_h = {li: [] for li in model.loop_layers}
            layer_sf = {li: [] for li in model.loop_layers}

            for k_val in (1, 2):
                cur_emb = pre_emb
                for _ in range(2):
                    T = cur_emb.shape[1]
                    lmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
                    lmask[0, lat_start - 1 :] = True
                    captured_layer_h.clear()
                    h = model.forward_embeds(cur_emb, active_k=k_val, loop_token_mask=lmask)
                    v = model.thought_proj(h[:, -1:, :])
                    cur_emb = torch.cat([cur_emb, v], dim=1)

                gates_arr = list(model.rt_state.mean_gates)
                dnorms_arr = list(model.rt_state.delta_norms)
                for l_pos, li in enumerate(model.loop_layers):
                    layer_h[li].append(captured_layer_h[li].squeeze(1))
                    if k_val == 1:
                        layer_sf[li].append(torch.tensor([[1.0, 0.5]], dtype=torch.float32))
                    else:
                        g_b = float(gates_arr[l_pos]) if l_pos < len(gates_arr) else 0.15
                        d_n = float(dnorms_arr[l_pos]) if l_pos < len(dnorms_arr) else 0.25
                        layer_sf[li].append(torch.tensor([[g_b, d_n]], dtype=torch.float32))

                full_emb = torch.cat([cur_emb, post_emb], dim=1)
                T_full = full_emb.shape[1]
                lmask = torch.zeros((1, T_full), dtype=torch.bool, device=model.device)
                lmask[0, lat_start - 1 :] = True
                h_full = model.forward_embeds(full_emb, active_k=k_val, loop_token_mask=lmask)
                logits = model.compute_logits(h_full[:, lat_start + 2 : -1, :])
                ce = float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
                losses_k.append(ce)

            losses_t = torch.tensor(losses_k, dtype=torch.float32)
            for li in model.loop_layers:
                cache.append({
                    "is_easy": s.mode in ("direct", "plain_lm"),
                    "losses_k": losses_t,
                    "h_seq": torch.cat(layer_h[li], dim=0),
                    "sf_seq": torch.cat(layer_sf[li], dim=0),
                })
            if (idx + 1) % 30 == 0 or idx + 1 == len(samples):
                print(f"  [Phase 2-A K<=2] Cached {idx+1}/{len(samples)}")
    finally:
        for hk in hooks:
            hk.remove()
    return cache


v_cache = extract_vertical_cache_k2(calib_samples)


def train_v_head_k2(v_cache, cost_w: float, epochs: int = 90, lr: float = 2e-3):
    D = model.lm.config.hidden_size
    head = VerticalHaltingHead(D, init_lam=0.45).to(model.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    H = torch.stack([c["h_seq"] for c in v_cache]).to(model.device)   # [N, 2, D]
    SF = torch.stack([c["sf_seq"] for c in v_cache]).to(model.device) # [N, 2, 2]
    L = torch.stack([c["losses_k"] for c in v_cache]).to(model.device) # [N, 2]
    is_easy = torch.tensor([c["is_easy"] for c in v_cache], dtype=torch.bool, device=model.device)
    costs = torch.tensor([0.0, 1.0], device=model.device)
    # Give easy anchors a gentle K=1 target bias while hard tasks optimize true CE gain!
    L_adj = L - L.min(dim=-1, keepdim=True).values

    for _ in range(epochs):
        opt.zero_grad()
        lams = head(H, SF)  # [N, 2]
        p1 = lams[:, 0]
        p2 = 1.0 - p1
        P = torch.stack([p1, p2], dim=-1)
        exp_ce = (P * L_adj).sum(dim=-1).mean()
        # Easy samples get higher cost penalty so they drop to K=1; hard samples freely use K=2 when CE improves
        w_cost = torch.where(is_easy, torch.full_like(p1, cost_w * 3.0), torch.full_like(p1, cost_w))
        exp_cost = (w_cost * p2).mean()
        (exp_ce + exp_cost).backward()
        opt.step()

    with torch.no_grad():
        lams = head(H, SF)
        chosen = torch.where(lams[:, 0] >= 0.5, torch.ones_like(lams[:, 0]), torch.full_like(lams[:, 0], 2.0))
        sel_ce = float(L[torch.arange(H.shape[0], device=model.device), chosen.long() - 1].mean().item())
        return head, {
            "cost_w": cost_w,
            "easy_avg_K": round(float(chosen[is_easy].mean().item()), 3),
            "hard_avg_K": round(float(chosen[~is_easy].mean().item()), 3),
            "sel_ce": round(sel_ce, 4),
        }


v_sweep, best_v, best_vs = [], None, -1e9
for cw in [0.005, 0.015, 0.04, 0.08]:
    vh, st = train_v_head_k2(v_cache, cost_w=cw)
    score = -st["sel_ce"] + 0.50 * (st["hard_avg_K"] - st["easy_avg_K"])
    st["score"] = round(score, 4)
    v_sweep.append(st)
    print("  K<=2 v_sweep:", st)
    if score > best_vs:
        best_vs, best_v = score, vh

model.v_head = best_v
for p in model.v_head.parameters():
    p.requires_grad_(False)
model.v_head.eval()
model.v_head_ref[0] = model.v_head


@torch.no_grad()
def extract_h_cache_k2(samples, max_t: int = 3):
    cache = []
    eos_id = model.tokenizer.eos_token_id
    nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)
    for idx, s in enumerate(samples):
        p_ids = model.tokenizer.encode(s.prompt, add_special_tokens=True)[:420]
        if s.memos:
            t_ids = model.tokenizer.encode(f"\nStep: {s.memos[0]}\n", add_special_tokens=False)[:36]
        else:
            t_ids = model.tokenizer.encode(f"\nAnswer: {s.answer}", add_special_tokens=False) + [eos_id]
        pre_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
        post_ids = [END_LAT_TOKEN_ID] + t_ids
        cur_emb = model.embed_ids(torch.tensor([pre_ids], dtype=torch.long, device=model.device))
        post_emb = model.embed_ids(torch.tensor([post_ids], dtype=torch.long, device=model.device))
        targets = torch.tensor([t_ids], dtype=torch.long, device=model.device)
        lat_start = cur_emb.shape[1]

        losses_t, h_feats = [], []
        for t in range(1, max_t + 1):
            T = cur_emb.shape[1]
            lmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
            lmask[0, lat_start - 1 :] = True
            h = model.forward_embeds(cur_emb, active_k=2, loop_token_mask=lmask, dynamic_vertical=True, max_k=2)
            last_h = h[:, -1:, :]
            v = model.thought_proj(last_h)
            cur_emb = torch.cat([cur_emb, v], dim=1)
            h_feats.append(last_h.squeeze(1).detach().float().cpu())

            full_emb = torch.cat([cur_emb, post_emb], dim=1)
            h_full = model.forward_embeds(full_emb, active_k=1)
            logits = model.compute_logits(h_full[:, lat_start + t : -1, :])
            ce = float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
            losses_t.append(ce)

        cache.append({
            "is_easy": s.mode in ("direct", "plain_lm"),
            "losses_t": torch.tensor(losses_t, dtype=torch.float32),
            "h_seq": torch.cat(h_feats, dim=0),
        })
        if (idx + 1) % 30 == 0 or idx + 1 == len(samples):
            print(f"  [Phase 2-B T<=3] Cached {idx+1}/{len(samples)}")
    return cache


h_cache = extract_h_cache_k2(calib_samples, max_t=3)


def train_h_head_k2(h_cache, cost_w: float, epochs: int = 90, lr: float = 2e-3):
    D = model.lm.config.hidden_size
    head = HorizontalHaltingHead(D, init_lam=0.40).to(model.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    H = torch.stack([c["h_seq"] for c in h_cache]).to(model.device)
    L = torch.stack([c["losses_t"] for c in h_cache]).to(model.device)
    is_easy = torch.tensor([c["is_easy"] for c in h_cache], dtype=torch.bool, device=model.device)
    T_max = L.shape[1]
    costs = torch.arange(T_max, dtype=torch.float32, device=model.device)
    L_rel = L - L.min(dim=-1, keepdim=True).values

    for _ in range(epochs):
        opt.zero_grad()
        lams = head(H)
        probs, stay = [], torch.ones(H.shape[0], device=model.device)
        for t in range(T_max):
            pt = stay * lams[:, t] if t < T_max - 1 else stay
            if t < T_max - 1:
                stay = stay * (1.0 - lams[:, t])
            probs.append(pt)
        P = torch.stack(probs, dim=-1)
        exp_ce = (P * L_rel).sum(dim=-1).mean()
        w_cost = torch.where(is_easy, torch.full_like(costs[0:1].expand(H.shape[0]), cost_w * 2.5), torch.full_like(costs[0:1].expand(H.shape[0]), cost_w))
        exp_cost = (w_cost * (P * costs.unsqueeze(0)).sum(dim=-1)).mean()
        (exp_ce + exp_cost).backward()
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
        ct = torch.tensor(chosen, dtype=torch.float32, device=model.device)
        sel_ce = float(L[torch.arange(H.shape[0], device=model.device), ct.long() - 1].mean().item())
        return head, {
            "cost_w": cost_w,
            "easy_avg_T": round(float(ct[is_easy].mean().item()), 3),
            "hard_avg_T": round(float(ct[~is_easy].mean().item()), 3),
            "sel_ce": round(sel_ce, 4),
        }


h_sweep, best_h, best_hs = [], None, -1e9
for cw in [0.01, 0.03, 0.06, 0.12]:
    hh, st = train_h_head_k2(h_cache, cost_w=cw)
    score = -st["sel_ce"] + 0.35 * (st["hard_avg_T"] - st["easy_avg_T"])
    st["score"] = round(score, 4)
    h_sweep.append(st)
    print("  T<=3 h_sweep:", st)
    if score > best_hs:
        best_hs, best_h = score, hh

model.h_head = best_h
model.h_head.eval()

V2_S2_K2_CKPT = "/content/checkpoints_v2/v2_stage2_k2_loop_modules.pt"
model.save_checkpoint(V2_S2_K2_CKPT, extra_meta={"stage": "v2_stage2_k2", "max_k": 2, "max_t": 3, "use_shared_expert": True, "v_sweep": v_sweep, "h_sweep": h_sweep})

_orig_gen = iev.generate_unified
def _gen_v2_k2(*args, **kwargs):
    if kwargs.get("max_new_tokens", 96) >= 96:
        kwargs["max_new_tokens"] = 160
    kwargs["max_k"] = 2
    kwargs["max_t_vec"] = 3
    return _orig_gen(*args, **kwargs)
iev.generate_unified = _gen_v2_k2

eval_suite = iev.build_eval_suite(seed=2026)
eval_v2_s2_k2 = iev.evaluate_condition(
    model, eval_suite, "v2_4_stage2_k2_dynamic", mode="interleaved", t_vec=3, active_k=2,
    zero_ablation=False, dynamic_2d=True, use_fewshot=False, eval_hellaswag=True, hellaswag_n=120,
)

with open("/content/checkpoints_v2/v2_stage2_k2_report.json", "w") as f:
    json.dump({"v_sweep": v_sweep, "h_sweep": h_sweep, "eval_stage2_dynamic": eval_v2_s2_k2}, f, indent=2)
print("V2 STAGE 2-K2 COMPLETE!")
