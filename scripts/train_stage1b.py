"""Stage 1-B: Interleaved Hybrid 2D Looped MoE Training.

Sequence format:
  Problem: ...
  [LAT][v_{1,1}..v_{1,T}][/LAT]
  Step: <terse memo 1 (<=24 tok)>
  [LAT][v_{2,1}..v_{2,T}][/LAT]
  ...
  [LAT][v_{B,1}..v_{B,T}][/LAT]
  Answer: <final><eos>

Key invariants:
  - Direct replay (~25%): NO [LAT], K=1 FIXED (protects HellaSwag & base knowledge).
  - Reasoning tasks: 15% K=1 dropout + varied T_vec in {1, 2, 3} for Stage 2 compatibility.
  - Truncated BPTT on last 2 latent blocks (full grad) while earlier blocks use no_grad
    to keep peak VRAM < 8GB even on T4 / L4.
  - Starts from Stage 1-A checkpoint (`stage1a_loop_modules.pt`).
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

from datasets_lfm25 import InterleavedSample, build_stage1b_dataset
from inference_and_eval import build_eval_suite, evaluate_condition
from lfm25_2d_model import (
    DEFAULT_LOOP_LAYERS,
    END_LAT_TOKEN_ID,
    LAT_TOKEN_ID,
    LFM25LoopedMoEModel,
)

os.makedirs("/content/checkpoints", exist_ok=True)

if "model" not in globals() or not isinstance(globals()["model"], LFM25LoopedMoEModel):
    print("[Stage 1-B] Loading 4-bit model fresh...")
    model = LFM25LoopedMoEModel.load_quantized_base(loop_layers=DEFAULT_LOOP_LAYERS)
else:
    print("[Stage 1-B] Reusing already-loaded 4-bit model in kernel!")

STAGE1A_CKPT = "/content/checkpoints/stage1a_loop_modules.pt"
meta_s1a = model.load_checkpoint(STAGE1A_CKPT)
train_gqa = bool(meta_s1a.get("train_gqa", True))
print(f"[Stage 1-B] Loaded Stage 1-A ckpt (train_gqa={train_gqa}, bypass_conv={model.bypass_conv_at_lat})")

train_samples, _ = build_stage1b_dataset(seed=101)
eval_suite = build_eval_suite(seed=2026)
print(f"[Stage 1-B] Train samples: {len(train_samples)} | task dist:", {
    t: sum(1 for s in train_samples if s.task == t) for t in sorted(set(s.task for s in train_samples))
})


def compute_interleaved_loss(
    model: LFM25LoopedMoEModel,
    sample: InterleavedSample,
    rng: random.Random,
    k_max: int = 2,
    k1_dropout_prob: float = 0.15,
    lambda_div: float = 0.05,
    lambda_anchor: float = 0.50,
    max_prompt_toks: int = 440,
    max_memo_toks: int = 24,
    bptt_last_blocks: int = 2,
) -> tuple[torch.Tensor, dict[str, float]]:
    eos_id = model.tokenizer.eos_token_id
    p_ids = model.tokenizer.encode(sample.prompt, add_special_tokens=True)[:max_prompt_toks]

    if sample.mode == "plain_lm":
        # Plain natural continuation replay (NO Answer: tag, NO [LAT], K=1 FIXED) -> protects HellaSwag!
        cont_ids = model.tokenizer.encode(sample.answer, add_special_tokens=False)
        if not cont_ids:
            cont_ids = [eos_id]
        full_ids = p_ids + cont_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        emb = model.embed_ids(inp)
        h = model.forward_embeds(emb, active_k=1)
        ans_start = len(p_ids)
        logits = model.compute_logits(h[:, ans_start - 1 : -1, :])
        targets = torch.tensor([cont_ids], dtype=torch.long, device=model.device)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        anchor = model.compute_gqa_anchor_loss()
        return ce + lambda_anchor * anchor, {"ce": float(ce.item()), "div": 0.0, "ov": -1.0, "gate": -1.0}

    if sample.mode == "direct" or not sample.allow_loop:
        a_ids = model.tokenizer.encode(f"\nAnswer: {sample.answer}", add_special_tokens=False) + [eos_id]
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

    # Build interleaved block segments:
    # Block b (0..B-1): [LAT] + T_vec continuous vectors + [/LAT] + text_after_b
    # where text_after_b is `\nStep: <memo_b>\n` + [LAT] (for b < B-1) or `\nAnswer: <ans><eos>` (for b == B-1)
    memos = sample.memos[:3]  # cap at 3 memos -> max 4 latent blocks
    num_blocks = len(memos) + 1
    active_k = 1 if rng.random() < k1_dropout_prob else k_max

    # Sample T_vec per block (mostly 2, sometimes 1 or 3 for Stage 2 robustness)
    t_vec_choices = [1, 2, 2, 2, 3]
    nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)

    # Start sequence with prompt + \n + [LAT]
    init_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
    cur_emb = model.embed_ids(torch.tensor([init_ids], dtype=torch.long, device=model.device))

    # Track target token IDs & loss weights aligned to full_emb positions
    # Position i predicts token at position i+1 (standard causal LM shift)
    labels: list[int] = [-100] * len(init_ids)
    weights: list[float] = [0.0] * len(init_ids)
    lat_positions: list[int] = [len(init_ids) - 1]  # positions eligible for vertical loop
    vec_positions: list[int] = []  # continuous vector positions (for optional conv bypass)

    div_terms: list[torch.Tensor] = []
    ov_vals: list[float] = []
    gate_vals: list[float] = []

    for b in range(num_blocks):
        t_vec_b = rng.choice(t_vec_choices)
        use_grad_b = b >= (num_blocks - bptt_last_blocks)

        # Generate T_vec continuous thought vectors for block b
        for _ in range(t_vec_b):
            T = cur_emb.shape[1]
            lmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
            lmask[0, lat_positions] = True
            bmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
            if vec_positions:
                bmask[0, vec_positions] = True

            if use_grad_b:
                h = model.forward_embeds(cur_emb, active_k=active_k, loop_token_mask=lmask, bypass_conv_mask=bmask)
                if active_k >= 2 and model.rt_state.div_losses:
                    div_terms.append(model.get_div_loss())
                    ov_vals.extend(model.rt_state.overlaps)
                    gate_vals.extend(model.rt_state.mean_gates)
                v = model.thought_proj(h[:, -1:, :])
            else:
                with torch.no_grad():
                    h = model.forward_embeds(cur_emb, active_k=active_k, loop_token_mask=lmask, bypass_conv_mask=bmask)
                    v = model.thought_proj(h[:, -1:, :]).detach()

            pos_v = cur_emb.shape[1]
            cur_emb = torch.cat([cur_emb, v], dim=1)
            labels.append(-100)
            weights.append(0.0)
            lat_positions.append(pos_v)
            vec_positions.append(pos_v)

        # Append [/LAT] + discrete memo (or final Answer)
        if b < num_blocks - 1:
            memo_toks = model.tokenizer.encode(f"\nStep: {memos[b]}\n", add_special_tokens=False)[:max_memo_toks]
            seg_ids = [END_LAT_TOKEN_ID] + memo_toks + [LAT_TOKEN_ID]
            seg_labels = [-100] + memo_toks + [LAT_TOKEN_ID]
            seg_weights = [0.0] + [1.0] * (len(memo_toks) + 1)
        else:
            ans_toks = model.tokenizer.encode(f"\nAnswer: {sample.answer}", add_special_tokens=False) + [eos_id]
            seg_ids = [END_LAT_TOKEN_ID] + ans_toks
            seg_labels = [-100] + ans_toks
            seg_weights = [0.0] + [2.0] * len(ans_toks)  # upweight final answer accuracy

        seg_t = torch.tensor([seg_ids], dtype=torch.long, device=model.device)
        seg_emb = model.embed_ids(seg_t)
        base_pos = cur_emb.shape[1]
        cur_emb = torch.cat([cur_emb, seg_emb], dim=1)
        labels.extend(seg_labels)
        weights.extend(seg_weights)
        # Mark [/LAT] and following tokens as eligible for vertical loop on final pass
        for off in range(len(seg_ids)):
            lat_positions.append(base_pos + off)

    # Final full-sequence pass to compute all memo + [LAT] transition + Answer logits
    T_full = cur_emb.shape[1]
    lmask = torch.zeros((1, T_full), dtype=torch.bool, device=model.device)
    lmask[0, lat_positions] = True
    bmask = torch.zeros((1, T_full), dtype=torch.bool, device=model.device)
    if vec_positions:
        bmask[0, vec_positions] = True

    h_full = model.forward_embeds(cur_emb, active_k=active_k, loop_token_mask=lmask, bypass_conv_mask=bmask)
    if active_k >= 2 and model.rt_state.div_losses:
        div_terms.append(model.get_div_loss())
        ov_vals.extend(model.rt_state.overlaps)
        gate_vals.extend(model.rt_state.mean_gates)

    shift_logits = model.compute_logits(h_full[:, :-1, :]).float().squeeze(0)  # [T-1, V]
    shift_labels = torch.tensor(labels[1:], dtype=torch.long, device=model.device)
    shift_weights = torch.tensor(weights[1:], dtype=torch.float32, device=model.device)

    valid = shift_labels != -100
    per_tok_ce = F.cross_entropy(shift_logits[valid], shift_labels[valid], reduction="none")
    w_valid = shift_weights[valid]
    ce = (per_tok_ce * w_valid).sum() / w_valid.sum().clamp(min=1e-6)

    div_l = torch.stack(div_terms).mean() if div_terms else torch.tensor(0.0, device=model.device)
    anchor = model.compute_gqa_anchor_loss()
    loss = ce + lambda_div * div_l + lambda_anchor * anchor
    return loss, {
        "ce": float(ce.item()),
        "div": float(div_l.item()),
        "ov": sum(ov_vals) / len(ov_vals) if ov_vals else -1.0,
        "gate": sum(gate_vals) / len(gate_vals) if gate_vals else -1.0,
    }


# Train Stage 1-B: 140 opt steps (grad_accum=4 -> 560 interleaved samples)
# With per-group gradient clipping so GQA grads never crush res_gates updates!
model.set_gqa_trainable(train_gqa)
model.train()
model.set_gradient_checkpointing(True)

opt_steps = 140
grad_accum = 4
gate_params, other_ctrl_params = [], []
gate_ids = set()
for ctrl in model.loop_ctrls.values():
    for rg in ctrl.res_gates:
        for p in rg.parameters():
            if p.requires_grad:
                gate_params.append(p)
                gate_ids.add(id(p))
for p in model.get_control_params():
    if id(p) not in gate_ids:
        other_ctrl_params.append(p)
gqa_params = model.get_gqa_params() if train_gqa else []

param_groups = [
    {"params": other_ctrl_params, "lr": 2.0e-4, "weight_decay": 0.0},
    {"params": gate_params, "lr": 1.5e-3, "weight_decay": 0.0},
]
if train_gqa:
    param_groups.append({"params": gqa_params, "lr": 8.0e-6, "weight_decay": 0.0})

opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-6)
use_scaler = model.compute_dtype == torch.float16
scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_scaler)

def lr_lambda(step: int) -> float:
    warmup = 10
    if step < warmup:
        return float(step + 1) / float(warmup)
    prog = (step - warmup) / max(1, opt_steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
rng = random.Random(101)
order = list(range(len(train_samples)))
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
        s = train_samples[order[ptr]]
        ptr += 1
        loss, info = compute_interleaved_loss(model, s, rng, k_max=2)
        scaled = loss / grad_accum
        if use_scaler:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        step_ce.append(info["ce"])
        if info["ov"] >= 0:
            step_div.append(info["div"])
            step_ov.append(info["ov"])
            step_gate.append(info["gate"])

    if use_scaler:
        scaler.unscale_(opt)
    # Per-group gradient clipping: keep gate & ctrl gradients independent of GQA grad scale!
    gn_ctrl = float(torch.nn.utils.clip_grad_norm_(other_ctrl_params, 1.0).item())
    gn_gate = float(torch.nn.utils.clip_grad_norm_(gate_params, 1.0).item())
    gn_gqa = float(torch.nn.utils.clip_grad_norm_(gqa_params, 1.0).item()) if gqa_params else 0.0
    gnorm = gn_gqa if math.isfinite(gn_gqa) else -1.0
    prev_scale = scaler.get_scale() if use_scaler else 1.0
    if use_scaler:
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            sched.step()
    else:
        opt.step()
        sched.step()

    if step == 1 or step % 15 == 0 or step == opt_steps:
        rec = {
            "step": step,
            "ce": round(sum(step_ce) / len(step_ce), 4),
            "div": round(sum(step_div) / len(step_div), 4) if step_div else 0.0,
            "ov": round(sum(step_ov) / len(step_ov), 4) if step_ov else 0.0,
            "gate": round(sum(step_gate) / len(step_gate), 4) if step_gate else 0.0,
            "gn_gqa": round(gn_gqa, 2) if math.isfinite(gn_gqa) else -1.0,
            "gn_ctrl": round(gn_ctrl, 2) if math.isfinite(gn_ctrl) else -1.0,
            "gn_gate": round(gn_gate, 2) if math.isfinite(gn_gate) else -1.0,
            "elapsed_s": round(time.time() - t0, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }
        history.append(rec)
        print(
            f"[stage1b] step {step:3d}/{opt_steps} | ce={rec['ce']:.4f} div={rec['div']:.3f} "
            f"ov={rec['ov']:.3f} gate={rec['gate']:.4f} gn(gqa/c/g)={rec['gn_gqa']}/{rec['gn_ctrl']}/{rec['gn_gate']} "
            f"vram={rec['peak_gb']:.2f}GB ({rec['elapsed_s']:.0f}s)"
        )

    if step == 70:
        model.save_checkpoint("/content/checkpoints/stage1b_step70.pt", extra_meta={"stage": "stage1b", "step": 70, "train_gqa": train_gqa})

del opt, scaler, sched
gc.collect()
torch.cuda.empty_cache()

STAGE1B_CKPT = "/content/checkpoints/stage1b_loop_modules.pt"
model.save_checkpoint(STAGE1B_CKPT, extra_meta={"stage": "stage1b", "train_gqa": train_gqa})

# Evaluate Condition 2 (Stage 1-B Normal) & Condition 3 (Stage 1-B Zero Ablation)
eval_s1b_norm = evaluate_condition(
    model, eval_suite, "2_stage1b_interleaved", mode="interleaved", t_vec=2, active_k=2,
    zero_ablation=False, use_fewshot=False, eval_hellaswag=True, hellaswag_n=120,
)
eval_s1b_zero = evaluate_condition(
    model, eval_suite, "3_stage1b_zero_ablation", mode="interleaved", t_vec=2, active_k=2,
    zero_ablation=True, use_fewshot=False, eval_hellaswag=False,
)

s1b_report = {
    "train_gqa": train_gqa,
    "train_hist": history,
    "eval_normal": eval_s1b_norm,
    "eval_zero_ablation": eval_s1b_zero,
}
with open("/content/checkpoints/stage1b_report.json", "w") as f:
    json.dump(s1b_report, f, indent=2)
print("STAGE 1-B COMPLETE!")
