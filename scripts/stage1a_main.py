"""Stage 1-A Part 2: Continue from A/B probe winner for full single-block Stage 1-A training + evaluation."""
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

from datasets_lfm25 import InterleavedSample, build_stage1a_dataset
from inference_and_eval import build_eval_suite, evaluate_condition
from lfm25_2d_model import (
    DEFAULT_LOOP_LAYERS,
    END_LAT_TOKEN_ID,
    LAT_TOKEN_ID,
    LFM25LoopedMoEModel,
)

os.makedirs("/content/checkpoints", exist_ok=True)

if "model" not in globals() or not isinstance(globals()["model"], LFM25LoopedMoEModel):
    print("[Stage 1-A Main] Loading 4-bit model fresh...")
    model = LFM25LoopedMoEModel.load_quantized_base(loop_layers=DEFAULT_LOOP_LAYERS)
else:
    print("[Stage 1-A Main] Reusing already-loaded 4-bit model in kernel!")

with open("/content/checkpoints/stage1a_probe_report.json") as f:
    probe_rep = json.load(f)

winner_tag = probe_rep["winner_tag"]
train_gqa = bool(probe_rep["results"][winner_tag]["train_gqa"])
print(f"[Stage 1-A Main] Resuming from probe winner: {winner_tag} (train_gqa={train_gqa})")
model.load_checkpoint(f"/content/checkpoints/{winner_tag}.pt")

train_samples, _ = build_stage1a_dataset(seed=142)
eval_suite = build_eval_suite(seed=2026)


def compute_s1a_loss(model, sample: InterleavedSample, rng: random.Random, t_vec=2, k_max=2, k1_dropout_prob=0.15, lambda_div=0.05, lambda_anchor=0.05, max_prompt_toks=440):
    eos_id = model.tokenizer.eos_token_id
    p_ids = model.tokenizer.encode(sample.prompt, add_special_tokens=True)[:max_prompt_toks]
    a_ids = model.tokenizer.encode(f"\nAnswer: {sample.answer}", add_special_tokens=False) + [eos_id]

    if sample.mode == "direct" or not sample.allow_loop:
        full_ids = p_ids + a_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        emb = model.embed_ids(inp)
        h = model.forward_embeds(emb, active_k=1)
        ans_start = len(p_ids)
        logits = model.compute_logits(h[:, ans_start - 1 : -1, :])
        targets = torch.tensor([a_ids], dtype=torch.long, device=model.device)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        anchor = model.compute_gqa_anchor_loss()
        return ce + lambda_anchor * anchor, {"ce": float(ce.item()), "div": 0.0, "ov": -1.0, "gate": -1.0}

    nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)
    pre_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
    post_ids = [END_LAT_TOKEN_ID] + a_ids
    pre_t = torch.tensor([pre_ids], dtype=torch.long, device=model.device)
    post_t = torch.tensor([post_ids], dtype=torch.long, device=model.device)

    active_k = 1 if rng.random() < k1_dropout_prob else k_max
    cur_emb = model.embed_ids(pre_t)
    lat_start = cur_emb.shape[1]
    div_terms, ov_vals, gate_vals = [], [], []

    for _ in range(t_vec):
        T = cur_emb.shape[1]
        lmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
        lmask[0, lat_start - 1 :] = True
        bmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
        bmask[0, lat_start:] = True
        h = model.forward_embeds(cur_emb, active_k=active_k, loop_token_mask=lmask, bypass_conv_mask=bmask)
        if active_k >= 2 and model.rt_state.div_losses:
            div_terms.append(model.get_div_loss())
            ov_vals.extend(model.rt_state.overlaps)
            gate_vals.extend(model.rt_state.mean_gates)
        v = model.thought_proj(h[:, -1:, :])
        cur_emb = torch.cat([cur_emb, v], dim=1)

    full_emb = torch.cat([cur_emb, model.embed_ids(post_t)], dim=1)
    T_full = full_emb.shape[1]
    lmask = torch.zeros((1, T_full), dtype=torch.bool, device=model.device)
    lmask[0, lat_start - 1 :] = True
    bmask = torch.zeros((1, T_full), dtype=torch.bool, device=model.device)
    bmask[0, lat_start : lat_start + t_vec] = True

    h_full = model.forward_embeds(full_emb, active_k=active_k, loop_token_mask=lmask, bypass_conv_mask=bmask)
    if active_k >= 2 and model.rt_state.div_losses:
        div_terms.append(model.get_div_loss())
        ov_vals.extend(model.rt_state.overlaps)
        gate_vals.extend(model.rt_state.mean_gates)

    ans_start = lat_start + t_vec + 1
    logits = model.compute_logits(h_full[:, ans_start - 1 : -1, :])
    targets = torch.tensor([a_ids], dtype=torch.long, device=model.device)
    ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
    div_l = torch.stack(div_terms).mean() if div_terms else torch.tensor(0.0, device=model.device)
    anchor = model.compute_gqa_anchor_loss()
    return ce + lambda_div * div_l + lambda_anchor * anchor, {
        "ce": float(ce.item()),
        "div": float(div_l.item()),
        "ov": sum(ov_vals) / len(ov_vals) if ov_vals else -1.0,
        "gate": sum(gate_vals) / len(gate_vals) if gate_vals else -1.0,
    }


opt_steps = 100
grad_accum = 4
model.set_gqa_trainable(train_gqa)
model.train()
model.set_gradient_checkpointing(True)

# Break exact-zero symmetry on res_gates fc2.weight so fc1 receives immediate gradients,
# and give res_gates a dedicated higher LR so vertical loop gate can actually open beyond 0.047!
gate_params = []
other_ctrl_params = []
with torch.no_grad():
    for ctrl in model.loop_ctrls.values():
        for rg in ctrl.res_gates:
            if float(rg.fc2.weight.abs().max().item()) < 1e-6:
                rg.fc2.weight.normal_(mean=0.0, std=1e-3)
            # Nudge bias gently from -3.0 (~0.047) to -2.2 (~0.10) so vertical signal has healthy gradient
            if float(rg.fc2.bias.mean().item()) < -2.5:
                rg.fc2.bias.fill_(-2.2)

gate_param_ids = set()
for ctrl in model.loop_ctrls.values():
    for rg in ctrl.res_gates:
        for p in rg.parameters():
            if p.requires_grad:
                gate_params.append(p)
                gate_param_ids.add(id(p))

for p in model.get_control_params():
    if id(p) not in gate_param_ids:
        other_ctrl_params.append(p)

pgs = [
    {"params": other_ctrl_params, "lr": 2.5e-4, "weight_decay": 0.0},
    {"params": gate_params, "lr": 1.5e-3, "weight_decay": 0.0},
]
if train_gqa:
    pgs.append({"params": model.get_gqa_params(), "lr": 2.0e-5, "weight_decay": 0.0})
all_p = [p for g in pgs for p in g["params"]]
opt = torch.optim.AdamW(pgs, betas=(0.9, 0.95), eps=1e-6)
use_scaler = model.compute_dtype == torch.float16
scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_scaler)

def lr_fn(step):
    w = 8
    if step < w:
        return float(step + 1) / float(w)
    p = (step - w) / max(1, opt_steps - w)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
rng = random.Random(142)
order = list(range(len(train_samples)))
rng.shuffle(order)
ptr = 0
hist = []
t0 = time.time()
torch.cuda.reset_peak_memory_stats()

for step in range(1, opt_steps + 1):
    opt.zero_grad(set_to_none=True)
    ces, divs, ovs, gates = [], [], [], []
    for _ in range(grad_accum):
        if ptr >= len(order):
            rng.shuffle(order)
            ptr = 0
        loss, info = compute_s1a_loss(model, train_samples[order[ptr]], rng)
        ptr += 1
        if use_scaler:
            scaler.scale(loss / grad_accum).backward()
        else:
            (loss / grad_accum).backward()
        ces.append(info["ce"])
        if info["ov"] >= 0:
            divs.append(info["div"])
            ovs.append(info["ov"])
            gates.append(info["gate"])
    if use_scaler:
        scaler.unscale_(opt)
    gn = float(torch.nn.utils.clip_grad_norm_(all_p, 1.0).item())
    prev_scale = scaler.get_scale() if use_scaler else 1.0
    if use_scaler:
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            sched.step()
    else:
        opt.step()
        sched.step()

    if step == 1 or step % 10 == 0 or step == opt_steps:
        rec = {
            "step": step,
            "ce": round(sum(ces) / len(ces), 4),
            "div": round(sum(divs) / len(divs), 4) if divs else 0.0,
            "ov": round(sum(ovs) / len(ovs), 4) if ovs else 0.0,
            "gate": round(sum(gates) / len(gates), 4) if gates else 0.0,
            "gnorm": round(gn, 3) if math.isfinite(gn) else -1.0,
            "elapsed_s": round(time.time() - t0, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }
        hist.append(rec)
        print(
            f"[stage1a_main] step {step:3d}/{opt_steps} | ce={rec['ce']:.4f} div={rec['div']:.3f} "
            f"ov={rec['ov']:.3f} gate={rec['gate']:.4f} gn={rec['gnorm']:.2f} "
            f"vram={rec['peak_gb']:.2f}GB ({rec['elapsed_s']:.0f}s)"
        )
    if step == 50:
        model.save_checkpoint("/content/checkpoints/stage1a_step50.pt", extra_meta={"stage": "stage1a", "step": 50, "train_gqa": train_gqa})

del opt, scaler, sched
gc.collect()
torch.cuda.empty_cache()

STAGE1A_CKPT = "/content/checkpoints/stage1a_loop_modules.pt"
model.save_checkpoint(STAGE1A_CKPT, extra_meta={"stage": "stage1a", "train_gqa": train_gqa})

eval_s1a_norm = evaluate_condition(
    model, eval_suite, "stage1a_normal", mode="single_lat", t_vec=2, active_k=2,
    zero_ablation=False, use_fewshot=False, eval_hellaswag=True, hellaswag_n=120,
    tasks_filter=["synth_chain_id", "synth_chain_ood", "synth_var_id", "synth_var_ood", "gsm8k"],
)
eval_s1a_zero = evaluate_condition(
    model, eval_suite, "stage1a_zero", mode="single_lat", t_vec=2, active_k=2,
    zero_ablation=True, use_fewshot=False, eval_hellaswag=False,
    tasks_filter=["synth_chain_id", "synth_chain_ood", "synth_var_id", "synth_var_ood", "gsm8k"],
)

with open("/content/checkpoints/stage1a_report.json", "w") as f:
    json.dump({
        "winner_tag": winner_tag,
        "train_gqa": train_gqa,
        "train_hist": hist,
        "eval_normal": eval_s1a_norm,
        "eval_zero_ablation": eval_s1a_zero,
    }, f, indent=2)
print("STAGE 1-A MAIN COMPLETE!")
