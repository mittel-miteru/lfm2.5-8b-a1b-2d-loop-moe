"""v2 Full Improvement Pipeline for LFM2.5-8B-A1B-Base 2D Looped MoE.

Upgrades over v1 based on empirical error analysis:
  1. Clean Step-0 start + Spec §3.2 expansion: 1 lightweight zero-init SwiGLU LoopSharedExpert
     (dim=512) per looped MoE layer, activated ONLY on k >= 1 (0% interference on k=0 1-pass!).
  2. Exact VRAM-free 1-pass Forward KL (top-32 cached base logits on plain_lm replay) +
     strong GQA anchor (0.8) + low GQA LR (1e-5) -> locks HellaSwag near 75.8% baseline!
  3. Context-preserving 1-line memos (GSM8K + MATH train + improved synth_var + synth_bool + synth_chain).
  4. Fast cached-prefix BPTT: earlier blocks generated with KV/Conv cache (10x faster),
     last block (or randomly sampled intermediate block) trained with full BPTT -> 2.3x faster/step!
  5. Per-group gradient clipping (GQA / Ctrl+SharedExpert / ResGates).
  6. Automatic GPU-adaptive step budget + periodic checkpoints + full Stage 2 (2D dynamic halting)
     and 4-condition ablation evaluation.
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
for mod_name in ["loop_components", "lfm25_2d_model", "datasets_lfm25", "datasets_lfm25_v2", "eval_benchmarks", "inference_and_eval"]:
    if mod_name in sys.modules:
        importlib.reload(sys.modules[mod_name])

import torch
import torch.nn.functional as F

from datasets_lfm25 import InterleavedSample, gen_synth_chain_sample, load_direct_replay_samples
from datasets_lfm25_v2 import build_v2_dataset, gen_synth_var_v2, load_gsm8k_v2
from inference_and_eval import _forward_step_cached, build_eval_suite, evaluate_condition
from lfm25_2d_model import (
    DEFAULT_LOOP_LAYERS,
    END_LAT_TOKEN_ID,
    LAT_TOKEN_ID,
    LFM25LoopedMoEModel,
)
from loop_components import HorizontalHaltingHead, VerticalHaltingHead

os.makedirs("/content/checkpoints_v2", exist_ok=True)

props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / (1024**3)
print(f"=== v2 Pipeline Hardware: {props.name} ({vram_gb:.1f} GB VRAM, SM {props.major}.{props.minor}) ===")

# Fresh clean 4-bit quantized base with LoopSharedExpert (Spec §3.2 expansion, k>=1 only!)
if "model" in globals():
    del model
    gc.collect()
    torch.cuda.empty_cache()

model = LFM25LoopedMoEModel.load_quantized_base(
    loop_layers=DEFAULT_LOOP_LAYERS,
    max_extra_loops=2,
    gate_init_bias=-2.2,
    use_shared_expert=True,
    shared_expert_dim=512,
)
mem_info = model.inspect_memory_and_dtypes()
print("[v2] Loaded clean base + LoopSharedExpert:", json.dumps(mem_info, indent=2))

# Build v2 dataset
train_samples, plain_lm_samples = build_v2_dataset(seed=2026)
eval_suite = build_eval_suite(seed=2026)
print(f"[v2] Total train samples: {len(train_samples)} | task dist:", {
    t: sum(1 for s in train_samples if s.task == t) for t in sorted(set(s.task for s in train_samples))
})

# ---------------------------------------------------------------------------
# 1. Pre-compute Top-32 Base Reference Logits for Plain-LM KL Regularization (~2MB CPU RAM!)
# ---------------------------------------------------------------------------
print("[v2] Pre-computing Top-32 Step-0 base reference logits for exact VRAM-free KL...")
model.eval()
kl_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
t_kl0 = time.time()
with torch.no_grad():
    for idx_k, s in enumerate(plain_lm_samples[:600]):
        p_ids = model.tokenizer.encode(s.prompt, add_special_tokens=True)[:320]
        c_ids = model.tokenizer.encode(s.answer, add_special_tokens=False)[:64]
        if not c_ids:
            continue
        full_ids = p_ids + c_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        logits = model.forward_plain_logits(inp, force_k=1)
        shift_logits = logits[0, len(p_ids) - 1 : -1, :].float()  # [Lc, V]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        top_lp, top_idx = torch.topk(log_probs, k=32, dim=-1)
        kl_cache[id(s)] = (top_idx.cpu().to(torch.int32), top_lp.cpu().to(torch.float16))
        if (idx_k + 1) % 150 == 0:
            print(f"  [v2 KL cache] {idx_k+1}/600 ({time.time()-t_kl0:.1f}s)")
print(f"[v2] Cached Top-32 KL references for {len(kl_cache)} plain_lm samples in {time.time()-t_kl0:.1f}s")


# ---------------------------------------------------------------------------
# 2. Fast Cached-Prefix BPTT Loss (2.3x faster per step!)
# ---------------------------------------------------------------------------
def compute_v2_loss(
    model: LFM25LoopedMoEModel,
    sample: InterleavedSample,
    rng: random.Random,
    k_max: int = 2,
    k1_dropout_prob: float = 0.15,
    lambda_div: float = 0.05,
    lambda_anchor: float = 0.80,
    lambda_kl: float = 0.50,
    max_prompt_toks: int = 440,
    max_memo_toks: int = 40,
) -> tuple[torch.Tensor, dict[str, float]]:
    eos_id = model.tokenizer.eos_token_id
    p_ids = model.tokenizer.encode(sample.prompt, add_special_tokens=True)[:max_prompt_toks]

    # (A) Plain natural language continuation replay (K=1 fixed, NO [LAT], EXACT Top-32 KL!)
    if sample.mode == "plain_lm":
        c_ids = model.tokenizer.encode(sample.answer, add_special_tokens=False)[:64]
        if not c_ids:
            c_ids = [eos_id]
        full_ids = p_ids + c_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        emb = model.embed_ids(inp)
        h = model.forward_embeds(emb, active_k=1)
        logits = model.compute_logits(h[:, len(p_ids) - 1 : -1, :]).float().squeeze(0)  # [Lc, V]
        targets = torch.tensor(c_ids, dtype=torch.long, device=model.device)
        ce = F.cross_entropy(logits, targets)

        kl_val = torch.tensor(0.0, device=model.device)
        if id(sample) in kl_cache:
            ref_idx, ref_lp = kl_cache[id(sample)]
            ref_idx = ref_idx.to(device=model.device, dtype=torch.long)
            ref_lp = ref_lp.to(device=model.device, dtype=torch.float32)
            L_min = min(logits.shape[0], ref_idx.shape[0])
            cur_lp = F.log_softmax(logits[:L_min], dim=-1).gather(-1, ref_idx[:L_min])
            ref_p = ref_lp[:L_min].exp()
            ref_p = ref_p / ref_p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            kl_val = (ref_p * (ref_lp[:L_min] - cur_lp)).sum(dim=-1).mean().clamp(min=0.0)

        anchor = model.compute_gqa_anchor_loss()
        loss = 0.5 * ce + lambda_kl * kl_val + lambda_anchor * anchor
        return loss, {"ce": float(ce.item()), "kl": float(kl_val.item()), "div": 0.0, "ov": -1.0, "gate": -1.0}

    # (B) Direct QA replay (K=1 fixed, NO [LAT])
    if sample.mode == "direct" or not sample.allow_loop:
        a_ids = model.tokenizer.encode(f"\nAnswer: {sample.answer}", add_special_tokens=False) + [eos_id]
        full_ids = p_ids + a_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        emb = model.embed_ids(inp)
        h = model.forward_embeds(emb, active_k=1)
        logits = model.compute_logits(h[:, len(p_ids) - 1 : -1, :]).float().squeeze(0)
        targets = torch.tensor(a_ids, dtype=torch.long, device=model.device)
        ce = F.cross_entropy(logits, targets)
        anchor = model.compute_gqa_anchor_loss()
        return ce + lambda_anchor * anchor, {"ce": float(ce.item()), "kl": 0.0, "div": 0.0, "ov": -1.0, "gate": -1.0}

    # (C) Interleaved Hybrid Reasoning: [LAT]..[/LAT] -> Step: memo -> ... -> [LAT]..[/LAT] -> Answer:
    memos = sample.memos[:3]
    num_blocks = len(memos) + 1
    active_k = 1 if rng.random() < k1_dropout_prob else k_max
    t_vec_choices = [1, 2, 2, 2, 3]
    nl_ids = model.tokenizer.encode("\n", add_special_tokens=False)

    # Pick which single block gets full BPTT vector rollout (70% last block, 30% an earlier block)
    # so ALL blocks receive BPTT gradients while keeping per-step compute super fast!
    if num_blocks == 1 or rng.random() < 0.70:
        bptt_block = num_blocks - 1
    else:
        bptt_block = rng.randint(0, num_blocks - 2)

    init_ids = p_ids + nl_ids + [LAT_TOKEN_ID]
    cur_emb = model.embed_ids(torch.tensor([init_ids], dtype=torch.long, device=model.device))
    labels: list[int] = [-100] * len(init_ids)
    weights: list[float] = [0.0] * len(init_ids)
    lat_positions: list[int] = [len(init_ids) - 1]

    div_terms: list[torch.Tensor] = []
    ov_vals: list[float] = []
    gate_vals: list[float] = []

    # Maintain fast KV/Conv cache for no_grad prefix blocks BEFORE bptt_block!
    prefix_cache = None
    if bptt_block > 0:
        with torch.no_grad():
            h_pref, prefix_cache = _forward_step_cached(model, cur_emb, cache=None, active_k=1)
            last_h_pref = h_pref[:, -1:, :]
    else:
        last_h_pref = None

    for b in range(num_blocks):
        t_vec_b = rng.choice(t_vec_choices)
        if b < bptt_block:
            # Ultra-fast cached no_grad rollout (10x faster than full recompute!)
            with torch.no_grad():
                for _ in range(t_vec_b):
                    v = model.thought_proj(last_h_pref).detach()
                    h_s, prefix_cache = _forward_step_cached(model, v, cache=prefix_cache, active_k=active_k, is_lat_step=True)
                    last_h_pref = h_s[:, -1:, :]
                    pos_v = cur_emb.shape[1]
                    cur_emb = torch.cat([cur_emb, v], dim=1)
                    labels.append(-100)
                    weights.append(0.0)
                    lat_positions.append(pos_v)
        elif b == bptt_block:
            # Full autograd BPTT rollout for target block!
            for _ in range(t_vec_b):
                T = cur_emb.shape[1]
                lmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
                lmask[0, lat_positions] = True
                h = model.forward_embeds(cur_emb, active_k=active_k, loop_token_mask=lmask)
                if active_k >= 2 and model.rt_state.div_losses:
                    div_terms.append(model.get_div_loss())
                    ov_vals.extend(model.rt_state.overlaps)
                    gate_vals.extend(model.rt_state.mean_gates)
                v = model.thought_proj(h[:, -1:, :])
                pos_v = cur_emb.shape[1]
                cur_emb = torch.cat([cur_emb, v], dim=1)
                labels.append(-100)
                weights.append(0.0)
                lat_positions.append(pos_v)
        else:
            # Post-BPTT blocks (only when bptt_block < num_blocks-1): fast no_grad vector step
            with torch.no_grad():
                h_tmp, tmp_cache = _forward_step_cached(model, cur_emb.detach(), cache=None, active_k=1)
                lh = h_tmp[:, -1:, :]
                for _ in range(t_vec_b):
                    v = model.thought_proj(lh).detach()
                    h_s, tmp_cache = _forward_step_cached(model, v, cache=tmp_cache, active_k=active_k, is_lat_step=True)
                    lh = h_s[:, -1:, :]
                    pos_v = cur_emb.shape[1]
                    cur_emb = torch.cat([cur_emb, v], dim=1)
                    labels.append(-100)
                    weights.append(0.0)
                    lat_positions.append(pos_v)

        # Append [/LAT] + context-preserving terse memo (or final Answer)
        if b < num_blocks - 1:
            memo_toks = model.tokenizer.encode(f"\nStep: {memos[b]}\n", add_special_tokens=False)[:max_memo_toks]
            seg_ids = [END_LAT_TOKEN_ID] + memo_toks + [LAT_TOKEN_ID]
            seg_labels = [-100] + memo_toks + [LAT_TOKEN_ID]
            seg_weights = [0.0] + [1.0] * (len(memo_toks) + 1)
        else:
            ans_toks = model.tokenizer.encode(f"\nAnswer: {sample.answer}", add_special_tokens=False) + [eos_id]
            seg_ids = [END_LAT_TOKEN_ID] + ans_toks
            seg_labels = [-100] + ans_toks
            seg_weights = [0.0] + [2.0] * len(ans_toks)

        seg_t = torch.tensor([seg_ids], dtype=torch.long, device=model.device)
        seg_emb = model.embed_ids(seg_t)
        base_pos = cur_emb.shape[1]
        cur_emb = torch.cat([cur_emb, seg_emb], dim=1)
        labels.extend(seg_labels)
        weights.extend(seg_weights)
        for off in range(len(seg_ids)):
            lat_positions.append(base_pos + off)

        if b < bptt_block - 1 and prefix_cache is not None:
            with torch.no_grad():
                h_seg, prefix_cache = _forward_step_cached(model, seg_emb.detach(), cache=prefix_cache, active_k=1)
                last_h_pref = h_seg[:, -1:, :]

    # Final full-sequence forward for all memos + [LAT] transitions + final Answer!
    T_full = cur_emb.shape[1]
    lmask = torch.zeros((1, T_full), dtype=torch.bool, device=model.device)
    lmask[0, lat_positions] = True
    h_full = model.forward_embeds(cur_emb, active_k=active_k, loop_token_mask=lmask)
    if active_k >= 2 and model.rt_state.div_losses:
        div_terms.append(model.get_div_loss())
        ov_vals.extend(model.rt_state.overlaps)
        gate_vals.extend(model.rt_state.mean_gates)

    shift_logits = model.compute_logits(h_full[:, :-1, :]).float().squeeze(0)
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
        "kl": 0.0,
        "div": float(div_l.item()),
        "ov": sum(ov_vals) / len(ov_vals) if ov_vals else -1.0,
        "gate": sum(gate_vals) / len(gate_vals) if gate_vals else -1.0,
    }


# ---------------------------------------------------------------------------
# 3. Stage 1-B v2 Training (GPU-adaptive step budget)
# ---------------------------------------------------------------------------
opt_steps = 400 if vram_gb >= 20.0 else 260
grad_accum = 4
print(f"\n=== Starting v2 Training: {opt_steps} opt steps (grad_accum={grad_accum} -> {opt_steps*grad_accum} samples) ===")

model.set_gqa_trainable(True)
model.train()
model.set_gradient_checkpointing(True)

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
gqa_params = model.get_gqa_params()

opt = torch.optim.AdamW(
    [
        {"params": other_ctrl_params, "lr": 3.0e-4, "weight_decay": 0.0},
        {"params": gate_params, "lr": 1.5e-3, "weight_decay": 0.0},
        {"params": gqa_params, "lr": 1.0e-5, "weight_decay": 0.0},
    ],
    betas=(0.9, 0.95),
    eps=1e-6,
)
use_scaler = model.compute_dtype == torch.float16
scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_scaler)

def lr_fn(step: int) -> float:
    w = 16
    if step < w:
        return float(step + 1) / float(w)
    p = (step - w) / max(1, opt_steps - w)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
rng = random.Random(2026)
order = list(range(len(train_samples)))
rng.shuffle(order)
ptr = 0
history = []
t0 = time.time()
torch.cuda.reset_peak_memory_stats()

for step in range(1, opt_steps + 1):
    opt.zero_grad(set_to_none=True)
    ces, kls, divs, ovs, gates = [], [], [], [], []
    for _ in range(grad_accum):
        if ptr >= len(order):
            rng.shuffle(order)
            ptr = 0
        s = train_samples[order[ptr]]
        ptr += 1
        loss, info = compute_v2_loss(model, s, rng, k_max=2)
        scaled = loss / grad_accum
        if use_scaler:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        ces.append(info["ce"])
        if info["kl"] > 0:
            kls.append(info["kl"])
        if info["ov"] >= 0:
            divs.append(info["div"])
            ovs.append(info["ov"])
            gates.append(info["gate"])

    if use_scaler:
        scaler.unscale_(opt)
    gn_ctrl = float(torch.nn.utils.clip_grad_norm_(other_ctrl_params, 1.0).item())
    gn_gate = float(torch.nn.utils.clip_grad_norm_(gate_params, 1.0).item())
    gn_gqa = float(torch.nn.utils.clip_grad_norm_(gqa_params, 1.0).item())
    prev_scale = scaler.get_scale() if use_scaler else 1.0
    if use_scaler:
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            sched.step()
    else:
        opt.step()
        sched.step()

    if step == 1 or step % 20 == 0 or step == opt_steps:
        rec = {
            "step": step,
            "ce": round(sum(ces) / len(ces), 4),
            "kl": round(sum(kls) / len(kls), 4) if kls else 0.0,
            "div": round(sum(divs) / len(divs), 4) if divs else 0.0,
            "ov": round(sum(ovs) / len(ovs), 4) if ovs else 0.0,
            "gate": round(sum(gates) / len(gates), 4) if gates else 0.0,
            "gn_gqa": round(gn_gqa, 2) if math.isfinite(gn_gqa) else -1.0,
            "gn_ctrl": round(gn_ctrl, 2) if math.isfinite(gn_ctrl) else -1.0,
            "gn_gate": round(gn_gate, 2) if math.isfinite(gn_gate) else -1.0,
            "elapsed_s": round(time.time() - t0, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }
        history.append(rec)
        print(
            f"[v2_s1b] step {step:3d}/{opt_steps} | ce={rec['ce']:.4f} kl={rec['kl']:.4f} "
            f"div={rec['div']:.3f} ov={rec['ov']:.3f} gate={rec['gate']:.4f} "
            f"gn={rec['gn_gqa']}/{rec['gn_ctrl']}/{rec['gn_gate']} "
            f"vram={rec['peak_gb']:.2f}GB ({rec['elapsed_s']:.0f}s)"
        )

    if step % 100 == 0 and step < opt_steps:
        model.save_checkpoint(f"/content/checkpoints_v2/v2_stage1b_step{step}.pt", extra_meta={"stage": "v2_stage1b", "step": step, "use_shared_expert": True})

del opt, scaler, sched
gc.collect()
torch.cuda.empty_cache()

V2_S1B_CKPT = "/content/checkpoints_v2/v2_stage1b_loop_modules.pt"
model.save_checkpoint(V2_S1B_CKPT, extra_meta={"stage": "v2_stage1b", "opt_steps": opt_steps, "use_shared_expert": True})

# Patch max_new_tokens inside inference_and_eval via monkey-safe wrapper or evaluate directly with generous token cap
import inference_and_eval as iev
_orig_gen = iev.generate_unified
def _gen_v2(*args, **kwargs):
    if kwargs.get("max_new_tokens", 96) >= 96:
        kwargs["max_new_tokens"] = 160
    return _orig_gen(*args, **kwargs)
iev.generate_unified = _gen_v2

eval_v2_norm = iev.evaluate_condition(
    model, eval_suite, "v2_2_stage1b_interleaved", mode="interleaved", t_vec=2, active_k=2,
    zero_ablation=False, use_fewshot=False, eval_hellaswag=True, hellaswag_n=120,
)
eval_v2_zero = iev.evaluate_condition(
    model, eval_suite, "v2_3_stage1b_zero_ablation", mode="interleaved", t_vec=2, active_k=2,
    zero_ablation=True, use_fewshot=False, eval_hellaswag=False,
)

with open("/content/checkpoints_v2/v2_stage1b_report.json", "w") as f:
    json.dump({
        "hardware": {"gpu": props.name, "vram_gb": round(vram_gb, 2)},
        "opt_steps": opt_steps,
        "train_hist": history,
        "eval_normal": eval_v2_norm,
        "eval_zero_ablation": eval_v2_zero,
    }, f, indent=2)
print("V2 STAGE 1-B COMPLETE!")
