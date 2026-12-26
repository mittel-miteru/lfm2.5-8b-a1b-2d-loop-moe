"""Stage 1-A: Single-block 2D Looped MoE training (T_vec=2, K=2 with 15% K=1 dropout)
+ short A/B probe (GQA frozen vs GQA 6-layer low-LR) + Zero-Ablation Pass Check.

Reuses already-loaded 4-bit `model` in persistent Colab kernel when available.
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
    print("[Stage 1-A] Loading 4-bit model fresh...")
    model = LFM25LoopedMoEModel.load_quantized_base(loop_layers=DEFAULT_LOOP_LAYERS)
else:
    print("[Stage 1-A] Reusing already-loaded 4-bit model in kernel!")

# Save pristine Step-0 checkpoint so A/B probe starts from identical weights!
INIT_CKPT = "/content/checkpoints/init_step0_modules.pt"
if not os.path.exists(INIT_CKPT):
    model.save_checkpoint(INIT_CKPT, extra_meta={"stage": "init_step0"})
    print(f"[Stage 1-A] Saved Step-0 initial weights to {INIT_CKPT}")

print("[Stage 1-A] Building dataset...")
train_samples, _ = build_stage1a_dataset(seed=42)
eval_suite = build_eval_suite(seed=2026)
print(f"[Stage 1-A] Train samples: {len(train_samples)} | task dist:", {
    t: sum(1 for s in train_samples if s.task == t) for t in sorted(set(s.task for s in train_samples))
})


def compute_sample_loss(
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
    """Compute loss for one direct or single_lat sample with gradient checkpointing."""
    eos_id = model.tokenizer.eos_token_id
    p_ids = model.tokenizer.encode(sample.prompt, add_special_tokens=True)[:max_prompt_toks]
    ans_str = f"\nAnswer: {sample.answer}"
    a_ids = model.tokenizer.encode(ans_str, add_special_tokens=False) + [eos_id]

    if sample.mode == "direct" or not sample.allow_loop:
        # Normal 1-pass replay: NO [LAT], K=1 FIXED!
        full_ids = p_ids + a_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        emb = model.embed_ids(inp)
        h = model.forward_embeds(emb, active_k=1)
        ans_start = len(p_ids)
        logits = model.compute_logits(h[:, ans_start - 1 : -1, :])
        targets = torch.tensor([a_ids], dtype=torch.long, device=model.device)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        anchor = model.compute_gqa_anchor_loss()
        loss = ce + lambda_anchor * anchor
        return loss, {"ce": float(ce.item()), "div": 0.0, "ov": -1.0, "gate": -1.0, "k": 1.0}

    # single_lat mode: Prompt + \n + [LAT] + T_vec + [/LAT] + \nAnswer: ...
    nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)
    pre_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
    post_ids = [END_LAT_TOKEN_ID] + a_ids

    pre_t = torch.tensor([pre_ids], dtype=torch.long, device=model.device)
    post_t = torch.tensor([post_ids], dtype=torch.long, device=model.device)

    active_k = 1 if rng.random() < k1_dropout_prob else k_max
    cur_emb = model.embed_ids(pre_t)
    lat_start = cur_emb.shape[1]

    div_terms = []
    ov_vals = []
    gate_vals = []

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

    post_emb = model.embed_ids(post_t)
    full_emb = torch.cat([cur_emb, post_emb], dim=1)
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
    loss = ce + lambda_div * div_l + lambda_anchor * anchor
    return loss, {
        "ce": float(ce.item()),
        "div": float(div_l.item()),
        "ov": sum(ov_vals) / len(ov_vals) if ov_vals else -1.0,
        "gate": sum(gate_vals) / len(gate_vals) if gate_vals else -1.0,
        "k": float(active_k),
    }


def run_training_phase(
    phase_name: str,
    samples: list[InterleavedSample],
    train_gqa: bool,
    opt_steps: int,
    grad_accum: int = 4,
    lr_ctrl: float = 3e-4,
    lr_gqa: float = 2e-5,
    t_vec: int = 2,
    k_max: int = 2,
    seed: int = 42,
    save_every: int = 100,
    ckpt_prefix: str = "/content/checkpoints/stage1a",
) -> dict:
    model.set_gqa_trainable(train_gqa)
    model.train()
    model.set_gradient_checkpointing(True)

    param_groups = [{"params": model.get_control_params(), "lr": lr_ctrl, "weight_decay": 0.0}]
    if train_gqa:
        param_groups.append({"params": model.get_gqa_params(), "lr": lr_gqa, "weight_decay": 0.0})
    all_trainable = [p for g in param_groups for p in g["params"]]

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-6)
    use_scaler = model.compute_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def lr_lambda(step: int) -> float:
        warmup = max(8, int(0.08 * opt_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, opt_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)
    ptr = 0

    history = []
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, opt_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_ce, step_div, step_ov, step_gate = [], [], [], []
        for _ in range(grad_accum):
            if ptr >= len(order):
                rng.shuffle(order)
                ptr = 0
            s = samples[order[ptr]]
            ptr += 1
            loss, info = compute_sample_loss(model, s, rng, t_vec=t_vec, k_max=k_max)
            scaled_loss = loss / grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_ce.append(info["ce"])
            if info["ov"] >= 0:
                step_div.append(info["div"])
                step_ov.append(info["ov"])
                step_gate.append(info["gate"])

        if use_scaler:
            scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        if use_scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()

        if step == 1 or step % 20 == 0 or step == opt_steps:
            rec = {
                "step": step,
                "ce": round(sum(step_ce) / len(step_ce), 4),
                "div": round(sum(step_div) / len(step_div), 4) if step_div else 0.0,
                "ov": round(sum(step_ov) / len(step_ov), 4) if step_ov else 0.0,
                "gate": round(sum(step_gate) / len(step_gate), 4) if step_gate else 0.0,
                "gnorm": round(gnorm, 3),
                "lr_ctrl": round(opt.param_groups[0]["lr"], 6),
                "elapsed_s": round(time.time() - t0, 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            }
            history.append(rec)
            print(
                f"[{phase_name}] step {step:3d}/{opt_steps} | ce={rec['ce']:.4f} div={rec['div']:.3f} "
                f"ov={rec['ov']:.3f} gate={rec['gate']:.4f} gn={rec['gnorm']:.2f} "
                f"vram={rec['peak_gb']:.2f}GB ({rec['elapsed_s']:.0f}s)"
            )

        if save_every > 0 and step % save_every == 0 and step < opt_steps:
            model.save_checkpoint(f"{ckpt_prefix}_step{step}.pt", extra_meta={"phase": phase_name, "step": step})

    del opt, scaler, sched
    gc.collect()
    torch.cuda.empty_cache()
    return {"phase": phase_name, "train_gqa": train_gqa, "opt_steps": opt_steps, "history": history}


# ---------------------------------------------------------------------------
# Phase A: Short A/B Probe (GQA Frozen vs GQA 6-Layer Low-LR) - 45 opt steps each
# ---------------------------------------------------------------------------
PROBE_TASKS = ["synth_chain_id", "synth_var_id"]
probe_results = {}

for tag, train_gqa in [("probe_gqa_frozen", False), ("probe_gqa_lowlr", True)]:
    print(f"\n================ {tag} (train_gqa={train_gqa}) ================")
    model.load_checkpoint(INIT_CKPT)
    hist = run_training_phase(
        phase_name=tag,
        samples=train_samples,
        train_gqa=train_gqa,
        opt_steps=45,
        grad_accum=4,
        lr_ctrl=3e-4,
        lr_gqa=2e-5,
        t_vec=2,
        k_max=2,
        seed=42,
        save_every=0,
    )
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

# Pick winner (prefer higher normal acc, break ties by stronger zero-ablation drop)
best_tag = max(probe_results.keys(), key=lambda k: (probe_results[k]["norm_avg_acc"], probe_results[k]["zero_drop"]))
winner_train_gqa = probe_results[best_tag]["train_gqa"]
print(f"\n=== Probe Winner: {best_tag} (train_gqa={winner_train_gqa}) -> Continuing full Stage 1-A! ===")
model.load_checkpoint(f"/content/checkpoints/{best_tag}.pt")

# ---------------------------------------------------------------------------
# Phase B: Continue Stage 1-A full training (+135 opt steps -> total 180 opt steps = 720 samples)
# ---------------------------------------------------------------------------
full_hist = run_training_phase(
    phase_name="stage1a_main",
    samples=train_samples,
    train_gqa=winner_train_gqa,
    opt_steps=135,
    grad_accum=4,
    lr_ctrl=2.5e-4,
    lr_gqa=1.5e-5,
    t_vec=2,
    k_max=2,
    seed=123,
    save_every=70,
    ckpt_prefix="/content/checkpoints/stage1a",
)

STAGE1A_CKPT = "/content/checkpoints/stage1a_loop_modules.pt"
model.save_checkpoint(STAGE1A_CKPT, extra_meta={"stage": "stage1a", "train_gqa": winner_train_gqa})

# Full Stage 1-A evaluation (Normal vs Zero-Ablation + HellaSwag)
eval_s1a_norm = evaluate_condition(
    model, eval_suite, "stage1a_normal", mode="single_lat", t_vec=2, active_k=2,
    zero_ablation=False, use_fewshot=False, eval_hellaswag=True, hellaswag_n=120,
)
eval_s1a_zero = evaluate_condition(
    model, eval_suite, "stage1a_zero", mode="single_lat", t_vec=2, active_k=2,
    zero_ablation=True, use_fewshot=False, eval_hellaswag=False,
    tasks_filter=["synth_chain_id", "synth_chain_ood", "synth_var_id", "synth_var_ood", "gsm8k"],
)

s1a_report = {
    "probe_results": probe_results,
    "winner_tag": best_tag,
    "winner_train_gqa": winner_train_gqa,
    "main_train_hist": full_hist,
    "eval_normal": eval_s1a_norm,
    "eval_zero_ablation": eval_s1a_zero,
}
with open("/content/checkpoints/stage1a_report.json", "w") as f:
    json.dump(s1a_report, f, indent=2)
print("STAGE 1-A COMPLETE!")
