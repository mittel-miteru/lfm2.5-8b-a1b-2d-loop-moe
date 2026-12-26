"""Stage 1-A Part 1: Short A/B Probe (GQA Frozen vs GQA 6-Layer Low-LR) on persistent Colab model."""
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
    print("[Stage 1-A Probe] Loading 4-bit model fresh...")
    model = LFM25LoopedMoEModel.load_quantized_base(loop_layers=DEFAULT_LOOP_LAYERS)
else:
    print("[Stage 1-A Probe] Reusing already-loaded 4-bit model in kernel!")

INIT_CKPT = "/content/checkpoints/init_step0_modules.pt"
if not os.path.exists(INIT_CKPT):
    model.save_checkpoint(INIT_CKPT, extra_meta={"stage": "init_step0"})
    print(f"[Stage 1-A Probe] Saved Step-0 initial weights to {INIT_CKPT}")

train_samples, _ = build_stage1a_dataset(seed=42)
eval_suite = build_eval_suite(seed=2026)
print(f"[Stage 1-A Probe] Train samples: {len(train_samples)}")


def compute_s1a_loss(
    model: LFM25LoopedMoEModel,
    sample: InterleavedSample,
    rng: random.Random,
    t_vec: int = 2,
    k_max: int = 2,
    k1_dropout_prob: float = 0.15,
    lambda_div: float = 0.05,
    lambda_anchor: float = 0.05,
    max_prompt_toks: int = 440,
) -> tuple[torch.Tensor, dict[str, float]]:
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


def run_s1a_steps(phase_name, samples, train_gqa, opt_steps, grad_accum=4, lr_ctrl=3e-4, lr_gqa=2.5e-5, seed=42):
    model.set_gqa_trainable(train_gqa)
    model.train()
    model.set_gradient_checkpointing(True)
    pgs = [{"params": model.get_control_params(), "lr": lr_ctrl, "weight_decay": 0.0}]
    if train_gqa:
        pgs.append({"params": model.get_gqa_params(), "lr": lr_gqa, "weight_decay": 0.0})
    all_p = [p for g in pgs for p in g["params"]]
    opt = torch.optim.AdamW(pgs, betas=(0.9, 0.95), eps=1e-6)
    use_scaler = model.compute_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def lr_fn(step):
        w = max(6, int(0.1 * opt_steps))
        if step < w:
            return float(step + 1) / float(w)
        p = (step - w) / max(1, opt_steps - w)
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = random.Random(seed)
    order = list(range(len(samples)))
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
            loss, info = compute_s1a_loss(model, samples[order[ptr]], rng)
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
        if use_scaler:
            scaler.step(opt)
            scaler.update()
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
                "gnorm": round(gn, 3),
                "elapsed_s": round(time.time() - t0, 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            }
            hist.append(rec)
            print(
                f"[{phase_name}] step {step:3d}/{opt_steps} | ce={rec['ce']:.4f} div={rec['div']:.3f} "
                f"ov={rec['ov']:.3f} gate={rec['gate']:.4f} gn={rec['gnorm']:.2f} "
                f"vram={rec['peak_gb']:.2f}GB ({rec['elapsed_s']:.0f}s)"
            )
    del opt, scaler, sched
    gc.collect()
    torch.cuda.empty_cache()
    return hist


PROBE_TASKS = ["synth_chain_id", "synth_var_id"]
probe_results = {}

for tag, train_gqa in [("probe_gqa_frozen", False), ("probe_gqa_lowlr", True)]:
    print(f"\n================ {tag} (train_gqa={train_gqa}) ================")
    model.load_checkpoint(INIT_CKPT)
    hist = run_s1a_steps(tag, train_samples, train_gqa=train_gqa, opt_steps=40, grad_accum=4, seed=42)
    ev_norm = evaluate_condition(
        model, eval_suite, f"{tag}_normal", mode="single_lat", t_vec=2, active_k=2,
        zero_ablation=False, use_fewshot=False, eval_hellaswag=False, tasks_filter=PROBE_TASKS,
    )
    ev_zero = evaluate_condition(
        model, eval_suite, f"{tag}_zero", mode="single_lat", t_vec=2, active_k=2,
        zero_ablation=True, use_fewshot=False, eval_hellaswag=False, tasks_filter=PROBE_TASKS,
    )
    model.save_checkpoint(f"/content/checkpoints/{tag}.pt", extra_meta={"tag": tag, "train_gqa": train_gqa})
    norm_avg = sum(ev_norm["tasks"][t]["acc"] for t in PROBE_TASKS) / len(PROBE_TASKS)
    zero_avg = sum(ev_zero["tasks"][t]["acc"] for t in PROBE_TASKS) / len(PROBE_TASKS)
    probe_results[tag] = {
        "train_gqa": train_gqa,
        "norm_avg_acc": round(norm_avg, 4),
        "zero_avg_acc": round(zero_avg, 4),
        "zero_drop": round(norm_avg - zero_avg, 4),
        "eval_norm": ev_norm,
        "eval_zero": ev_zero,
        "train_hist": hist,
    }
    print(f"--> [{tag}] norm_acc={norm_avg*100:.1f}% | zero_acc={zero_avg*100:.1f}% | zero_drop={(norm_avg-zero_avg)*100:+.1f}pt")

best_tag = max(probe_results.keys(), key=lambda k: (probe_results[k]["norm_avg_acc"], probe_results[k]["zero_drop"]))
print(f"\n=== PROBE WINNER: {best_tag} (train_gqa={probe_results[best_tag]['train_gqa']}) ===")
with open("/content/checkpoints/stage1a_probe_report.json", "w") as f:
    json.dump({"winner_tag": best_tag, "results": probe_results}, f, indent=2)
print("STAGE 1-A PROBE COMPLETE!")
