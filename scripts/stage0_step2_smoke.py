"""Stage 0 Step 2: 4-bit frozen MoE verification, 1-pass sanity, K=2/T_vec=2 BPTT & short-conv diagnostics."""
import gc
import json
import os
import sys
import time

sys.path.insert(0, "/content")

import torch
import torch.nn.functional as F

from lfm25_2d_model import (
    DEFAULT_LOOP_LAYERS,
    END_LAT_TOKEN_ID,
    LAT_TOKEN_ID,
    LFM25LoopedMoEModel,
)

os.makedirs("/content/checkpoints", exist_ok=True)
report = {}

# 1. Hardware info
props = torch.cuda.get_device_properties(0)
with open("/proc/meminfo") as f:
    mem_total_kb = int([l for l in f if l.startswith("MemTotal:")][0].split()[1])
report["hardware"] = {
    "gpu_name": props.name,
    "gpu_vram_gb": round(props.total_memory / (1024**3), 2),
    "sm_capability": f"{props.major}.{props.minor}",
    "cpu_ram_gb": round(mem_total_kb / (1024**2), 2),
}
print("=== Hardware ===")
print(json.dumps(report["hardware"], indent=2))

# 2. Load 4-bit quantized frozen base + trainable GQA & loop control
t0 = time.time()
model = LFM25LoopedMoEModel.load_quantized_base(loop_layers=DEFAULT_LOOP_LAYERS)
load_sec = round(time.time() - t0, 1)
mem_info = model.inspect_memory_and_dtypes()
mem_info["load_sec"] = load_sec
report["quantization_guardrail"] = mem_info
print("\n=== Guardrail §4.1: Memory & Dtypes ===")
print(json.dumps(mem_info, indent=2))

# Verify NO bf16/fp16 expert tensors slipped through
slip_count = 0
for name, p in model.named_parameters():
    if "experts" in name and p.dtype in (torch.bfloat16, torch.float16, torch.float32):
        slip_count += 1
report["quantization_guardrail"]["expert_fp_slip_count"] = slip_count
print("Expert FP/BF16 slip count (MUST be 0):", slip_count)
assert slip_count == 0, f"Expert quantization slipped on {slip_count} tensors!"

# 3. 1-pass (K=1) greedy sanity generation
print("\n=== 1-Pass (K=1) Base Sanity Generation ===")
model.eval()
test_prompt = "Question: What is the capital of France?\nAnswer:"
ids = model.tokenizer.encode(test_prompt, return_tensors="pt").to(model.device)
gen_ids = ids.clone()
with torch.no_grad():
    for _ in range(12):
        logits = model.forward_plain_logits(gen_ids, force_k=1)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids = torch.cat([gen_ids, nxt], dim=1)
        if int(nxt.item()) == model.tokenizer.eos_token_id:
            break
gen_text = model.tokenizer.decode(gen_ids[0, ids.shape[1] :], skip_special_tokens=True)
print("Prompt:", test_prompt)
print("Output:", repr(gen_text))
report["sanity_1pass_output"] = gen_text

# 4. Forward + Backward smoke test (seq_len ~ 512, K=2, T_vec=2)
model.train()
model.set_gradient_checkpointing(True)

def run_bptt_benchmark(name: str, seq_len: int, t_vec: int, active_k: int, loop_only_lat: bool):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.zero_grad(set_to_none=True)

    # Synthetic prompt of target length + [LAT] + T_vec + [/LAT] + short answer
    base_str = "Problem: Follow red edges in graph. " * 60
    p_ids = model.tokenizer.encode(base_str, add_special_tokens=True)[: seq_len - 24]
    a_ids = model.tokenizer.encode("\nAnswer: N14", add_special_tokens=False) + [model.tokenizer.eos_token_id]

    p_t = torch.tensor([p_ids + [LAT_TOKEN_ID]], dtype=torch.long, device=model.device)
    end_t = torch.tensor([[END_LAT_TOKEN_ID] + a_ids], dtype=torch.long, device=model.device)

    t_start = time.time()
    cur_emb = model.embed_ids(p_t)  # [1, Lp+1, D]
    lat_start = cur_emb.shape[1]

    vec_norms = []
    vec_list = []
    for step in range(t_vec):
        T = cur_emb.shape[1]
        if loop_only_lat:
            lmask = torch.zeros((1, T), dtype=torch.bool, device=model.device)
            lmask[0, lat_start - 1 :] = True
        else:
            lmask = None
        h = model.forward_embeds(cur_emb, active_k=active_k, loop_token_mask=lmask)
        v = model.thought_proj(h[:, -1:, :])
        v.retain_grad()
        vec_list.append(v)
        vec_norms.append(round(float(v.detach().float().norm().item()), 3))
        cur_emb = torch.cat([cur_emb, v], dim=1)

    end_emb = model.embed_ids(end_t)
    full_emb = torch.cat([cur_emb, end_emb], dim=1)
    T_full = full_emb.shape[1]
    if loop_only_lat:
        lmask = torch.zeros((1, T_full), dtype=torch.bool, device=model.device)
        lmask[0, lat_start - 1 :] = True
    else:
        lmask = None

    h_full = model.forward_embeds(full_emb, active_k=active_k, loop_token_mask=lmask)
    div_loss = model.get_div_loss()
    overlaps = list(model.rt_state.overlaps)
    mean_gates = list(model.rt_state.mean_gates)

    # CE loss on answer tokens (after [/LAT])
    ans_start = lat_start + t_vec + 1
    logits = model.compute_logits(h_full[:, ans_start - 1 : -1, :])
    targets = torch.tensor([a_ids], dtype=torch.long, device=model.device)
    ce_loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
    gqa_anchor = model.compute_gqa_anchor_loss()
    loss = ce_loss + 0.05 * div_loss + 0.05 * gqa_anchor
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.time() - t_start

    # Check gradients
    vec_grad_norms = [round(float(v.grad.float().norm().item()), 5) if v.grad is not None else 0.0 for v in vec_list]
    cos_sims = []
    for i in range(len(vec_list) - 1):
        c = F.cosine_similarity(vec_list[i].detach().float().view(-1), vec_list[i + 1].detach().float().view(-1), dim=0)
        cos_sims.append(round(float(c.item()), 4))

    gqa_gn = sum(float(p.grad.float().norm().item()) for p in model.get_gqa_params() if p.grad is not None)
    ctrl_gn = sum(float(p.grad.float().norm().item()) for p in model.get_control_params() if p.grad is not None)
    spec_gn = float(model.special_patch.weight.grad.float().norm().item()) if model.special_patch.weight.grad is not None else 0.0

    # Unique expert hits from last forward on layer 2 (first looped MoE)
    hits_l2 = model.lm.model.layers[2].layer.feed_forward.experts.last_unique_hits
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "name": name,
        "seq_len": T_full,
        "t_vec": t_vec,
        "active_k": active_k,
        "loop_only_lat": loop_only_lat,
        "step_sec": round(elapsed, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "ce_loss": round(float(ce_loss.item()), 4),
        "div_loss": round(float(div_loss.item()), 4),
        "overlap_k0_k1": round(sum(overlaps) / max(1, len(overlaps)), 4),
        "mean_gate": round(sum(mean_gates) / max(1, len(mean_gates)), 4),
        "layer2_unique_hits": hits_l2,
        "vec_norms": vec_norms,
        "vec_grad_norms": vec_grad_norms,
        "vec_adj_cos": cos_sims,
        "gqa_grad_norm_sum": round(gqa_gn, 4),
        "ctrl_grad_norm_sum": round(ctrl_gn, 4),
        "special_emb_grad_norm": round(spec_gn, 4),
    }
    print(f"\n=== Benchmark: {name} ===")
    print(json.dumps(res, indent=2))
    return res

report["benchmarks"] = [
    run_bptt_benchmark("A_all_tokens_K2_T2_seq512", seq_len=512, t_vec=2, active_k=2, loop_only_lat=False),
    run_bptt_benchmark("B_lat_only_K2_T2_seq512", seq_len=512, t_vec=2, active_k=2, loop_only_lat=True),
    run_bptt_benchmark("C_shortconv_diag_T4_seq256", seq_len=256, t_vec=4, active_k=2, loop_only_lat=True),
]

# Test checkpoint save & reload
ckpt_path = "/content/checkpoints/stage0_smoke_modules.pt"
model.save_checkpoint(ckpt_path, extra_meta={"stage": "stage0"})
ckpt_mb = round(os.path.getsize(ckpt_path) / (1024**2), 2)
report["checkpoint_mb"] = ckpt_mb
print(f"\nSaved checkpoint: {ckpt_path} ({ckpt_mb} MB)")

with open("/content/checkpoints/stage0_report.json", "w") as f:
    json.dump(report, f, indent=2)
print("STAGE 0 COMPLETE!")
