"""LFM2.5-8B-A1B-Base 2D Dynamic Looped MoE implementation (4-bit frozen experts + full-precision control & GQA).

Streaming safetensors loader (peak CPU RAM < 2GB, works even on 12.7GB T4 Standard, L4, A100):
  - Instantiates `Lfm2MoeForCausalLM` on `meta` device (0 bytes RAM).
  - Streams tensors directly from `model.safetensors` via `safetensors.safe_open` (mmap),
    immediately quantizing frozen layers (22x32 MoE experts, 2 Dense FFNs, 18 ShortConv in/out)
    into `bnb.nn.Linear4bit` (NF4 + double quant, MatMul4Bit autograd re-dequantizes on backward
    so fp16/bf16 weights NEVER accumulate in the autograd graph).
  - Keeps 6 GQA layers (`[2, 6, 10, 14, 18, 21]`) in fp32 trainable master weights (run under
    autocast(compute_dtype): bf16 on L4/A100, fp16 on T4).
  - `k=0` router & `expert_bias` are FROZEN (exact 1-pass equivalence).
  - `k>=1` separates expert input (`u_norm = ffn_norm(h)`) from router/gate input
    (`u_ctrl = u_norm + e_k`) to prevent norm drift into frozen experts.
  - `[LAT]` (id 125017) / `[/LAT]` (id 125018) live inside the unused padding band
    (125017..127999) of `embed_tokens [128000, 2048]`, patched out-of-place via a
    standalone `[2, 2048]` parameter tied across input embeddings and output logits.
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from loop_components import (
    GQAAnchor,
    HorizontalHaltingHead,
    SpecialTokenEmbeddingPatch,
    ThoughtProjector,
    VerticalHaltingHead,
    VerticalLoopControl,
)

MODEL_ID = "LiquidAI/LFM2.5-8B-A1B-Base"
LAT_TOKEN_ID = 125017
END_LAT_TOKEN_ID = 125018
DEFAULT_LOOP_LAYERS = [2, 6, 10, 14, 18, 21]


def detect_compute_dtype() -> torch.dtype:
    """Use bfloat16 on Ampere/Ada+ (SM >= 8.0: L4, A100), float16 on Turing (SM 7.5: T4)."""
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def _make_frozen_linear4bit(weight_2d: torch.Tensor, device: torch.device, compute_dtype: torch.dtype) -> bnb.nn.Linear4bit:
    """Create a frozen NF4 Linear4bit module from a 2D weight tensor [out, in]."""
    out_f, in_f = weight_2d.shape
    lin = bnb.nn.Linear4bit(
        in_f,
        out_f,
        bias=False,
        compute_dtype=compute_dtype,
        compress_statistics=True,
        quant_type="nf4",
    )
    lin.weight = bnb.nn.Params4bit(
        weight_2d.detach().to(dtype=torch.float16, device="cpu").contiguous(),
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    )
    lin = lin.to(device)
    lin.weight.requires_grad_(False)
    return lin


def _materialize_param(mod: nn.Module, attr: str, tensor: torch.Tensor, device: torch.device, dtype: torch.dtype, requires_grad: bool = False) -> None:
    p = nn.Parameter(tensor.to(device=device, dtype=dtype).contiguous(), requires_grad=requires_grad)
    setattr(mod, attr, p)


def _materialize_buffer(mod: nn.Module, attr: str, tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> None:
    mod.register_buffer(attr, tensor.to(device=device, dtype=dtype).contiguous(), persistent=True)


class Frozen4BitMoEExperts(nn.Module):
    """Frozen 4-bit NF4 replacement for `Lfm2MoeExperts` (32 experts per MoE layer).

    Built directly by streaming `w1`, `w3`, `w2` from safetensors -> peak CPU RAM ~22MB!
    Each expert holds two frozen `bnb.nn.Linear4bit` layers (`gate_up = cat(w1, w3)`, `down = w2`).
    `bnb.nn.Linear4bit` uses `MatMul4Bit` custom autograd.Function so dequantized weights
    are NEVER retained in the backward graph.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        sf_handle: Any,
        layer_idx: int,
        device: torch.device,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = F.silu

        self.gate_up = nn.ModuleList()
        self.down = nn.ModuleList()
        prefix = f"model.layers.{layer_idx}.feed_forward.experts"
        for e in range(num_experts):
            w1 = sf_handle.get_tensor(f"{prefix}.{e}.w1.weight")
            w3 = sf_handle.get_tensor(f"{prefix}.{e}.w3.weight")
            gu = torch.cat([w1, w3], dim=0)
            del w1, w3
            self.gate_up.append(_make_frozen_linear4bit(gu, device, compute_dtype))
            del gu

            w2 = sf_handle.get_tensor(f"{prefix}.{e}.w2.weight")
            self.down.append(_make_frozen_linear4bit(w2, device, compute_dtype))
            del w2

        self.last_unique_hits: int = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)  # [E+1, top_k, N]
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            self.last_unique_hits = int((expert_hit[:, 0] < self.num_experts).sum().item()) if expert_hit.numel() else 0

        for expert_idx_t in expert_hit:
            e = int(expert_idx_t[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur_in = hidden_states[token_idx]
            gu = self.gate_up[e](cur_in)
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            out = self.down[e](act)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(out.dtype)
            final_hidden_states = final_hidden_states.index_add(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


@dataclass
class LoopRuntimeState:
    """Mutable per-forward context shared across looped decoder layers."""

    active_k: int = 1
    loop_token_mask: torch.Tensor | None = None
    bypass_conv_mask: torch.Tensor | None = None
    dynamic_vertical: bool = False
    max_k: int = 3
    collect_v_features: bool = False
    div_losses: list[torch.Tensor] = field(default_factory=list)
    overlaps: list[float] = field(default_factory=list)
    mean_gates: list[float] = field(default_factory=list)
    delta_norms: list[float] = field(default_factory=list)
    chosen_ks: list[int] = field(default_factory=list)
    v_step_records: list[dict[str, Any]] = field(default_factory=list)

    def reset(
        self,
        active_k: int = 1,
        loop_token_mask: torch.Tensor | None = None,
        bypass_conv_mask: torch.Tensor | None = None,
        dynamic_vertical: bool = False,
        max_k: int = 3,
        collect_v_features: bool = False,
    ) -> None:
        self.active_k = active_k
        self.loop_token_mask = loop_token_mask
        self.bypass_conv_mask = bypass_conv_mask
        self.dynamic_vertical = dynamic_vertical
        self.max_k = max_k
        self.collect_v_features = collect_v_features
        self.div_losses.clear()
        self.overlaps.clear()
        self.mean_gates.clear()
        self.delta_norms.clear()
        self.chosen_ks.clear()
        self.v_step_records.clear()


class LoopedLfm2DecoderLayer(nn.Module):
    """Wraps `Lfm2MoeDecoderLayer` for intra-MoE vertical recurrence + optional short-conv bypass."""

    def __init__(
        self,
        orig_layer: nn.Module,
        layer_idx: int,
        loop_ctrl: VerticalLoopControl | None,
        rt_state: LoopRuntimeState,
        v_head_ref: list[VerticalHaltingHead | None],
    ) -> None:
        super().__init__()
        self.layer = orig_layer
        self.layer_idx = layer_idx
        self.is_attention_layer = orig_layer.is_attention_layer
        self.loop_ctrl = loop_ctrl
        self.rt_state = rt_state
        self._v_head_ref = v_head_ref
        self.gradient_checkpointing = False

    def _run_base_pass(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        cache: Any,
        bypass_mask: torch.Tensor | None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run token mixer (GQA / ShortConv) + k=0 frozen FFN/MoE.
        Returns (h_after_k0, probs0_detached, idx0) for looped layers."""
        residual = hidden_states
        if self.is_attention_layer:
            op_out, _ = self.layer.self_attn(
                hidden_states=self.layer.operator_norm(hidden_states),
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        else:
            op_out = self.layer.conv(
                hidden_states=self.layer.operator_norm(hidden_states),
                cache=cache,
                attention_mask=attention_mask,
                **kwargs,
            )
            if bypass_mask is not None and bypass_mask.shape[:2] == op_out.shape[:2]:
                op_out = torch.where(bypass_mask.unsqueeze(-1), torch.zeros_like(op_out), op_out)

        h = residual + op_out

        if self.loop_ctrl is None:
            return h + self.layer.feed_forward(self.layer.ffn_norm(h)), None, None

        moe = self.layer.feed_forward
        B, T, D = h.shape
        top_k = moe.gate.top_k
        u0 = self.layer.ffn_norm(h)
        u0_flat = u0.view(-1, D)
        logits0 = F.linear(u0_flat.float(), moe.gate.weight.float())
        probs0 = logits0.sigmoid()
        if moe.use_expert_bias:
            scores0 = probs0 + moe.expert_bias.float()
            _, idx0 = torch.topk(scores0, k=top_k, dim=-1)
            w0 = torch.gather(probs0, dim=1, index=idx0)
        else:
            w0, idx0 = torch.topk(probs0, k=top_k, dim=-1)
        if moe.gate.norm_topk_prob:
            w0 = w0 / (w0.sum(dim=-1, keepdim=True) + 1e-6)
        w0 = (w0 * moe.gate.routed_scaling_factor).to(u0.dtype)
        delta0 = moe.experts(u0_flat, idx0, w0).view(B, T, D)
        h_out = h + delta0
        return h_out, probs0.detach(), idx0.detach()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Any = None,
        **kwargs,
    ) -> torch.Tensor:
        snap_k = int(self.rt_state.active_k)
        snap_tok_mask = self.rt_state.loop_token_mask
        snap_bypass_mask = self.rt_state.bypass_conv_mask
        snap_dyn_v = bool(self.rt_state.dynamic_vertical)
        snap_max_k = int(self.rt_state.max_k)

        h_in_for_delta = hidden_states
        # Checkpoint the heavy base pass (Attention/ShortConv + k=0 MoE) safely with snapshotted mask
        if self.gradient_checkpointing and self.training and hidden_states.requires_grad and cache is None:
            p_cos = position_embeddings[0] if position_embeddings is not None else None
            p_sin = position_embeddings[1] if position_embeddings is not None else None

            if self.loop_ctrl is None or (snap_k <= 1 and not snap_dyn_v):
                def _ckpt_plain(hs, pc, ps, am, pi, bm):
                    h_o, _, _ = self._run_base_pass(
                        hs,
                        position_embeddings=(pc, ps) if pc is not None else None,
                        attention_mask=am,
                        position_ids=pi,
                        cache=None,
                        bypass_mask=bm,
                        **kwargs,
                    )
                    return h_o

                return torch.utils.checkpoint.checkpoint(
                    _ckpt_plain, hidden_states, p_cos, p_sin, attention_mask, position_ids, snap_bypass_mask, use_reentrant=False
                )

            def _ckpt_looped_base(hs, pc, ps, am, pi, bm):
                return self._run_base_pass(
                    hs,
                    position_embeddings=(pc, ps) if pc is not None else None,
                    attention_mask=am,
                    position_ids=pi,
                    cache=None,
                    bypass_mask=bm,
                    **kwargs,
                )

            h, probs0, idx0 = torch.utils.checkpoint.checkpoint(
                _ckpt_looped_base, hidden_states, p_cos, p_sin, attention_mask, position_ids, snap_bypass_mask, use_reentrant=False
            )
        else:
            h, probs0, idx0 = self._run_base_pass(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                bypass_mask=snap_bypass_mask,
                **kwargs,
            )
            if self.loop_ctrl is None or (snap_k <= 1 and not snap_dyn_v):
                return h

        # --- Extra vertical loops k = 1 .. K-1 (outside checkpoint: clean autograd for div_loss & masks) ---
        moe = self.layer.feed_forward
        B, T, D = h.shape
        sqrt_d = math.sqrt(D)
        top_k = moe.gate.top_k
        p0_unit = F.normalize(probs0.detach(), dim=-1)

        tok_mask = snap_tok_mask
        if tok_mask is not None and tok_mask.shape[:2] != (B, T):
            tok_mask = None

        v_head = self._v_head_ref[0]
        if snap_dyn_v and v_head is not None:
            v_stay, v_cdf = 1.0, 0.0
            d_norm0 = float((h.float() - h_in_for_delta.float()).norm(dim=-1).mean().item() / sqrt_d)
            sf0 = torch.tensor([[[1.0, d_norm0]]], dtype=torch.float32, device=h.device)
            lam0 = float(v_head(h[:, -1:, :], sf0).item())
            v_cdf += v_stay * lam0
            v_stay *= 1.0 - lam0
            if v_cdf >= 0.5:
                self.rt_state.chosen_ks.append(1)
                return h
            num_steps = snap_max_k
        else:
            num_steps = snap_k

        r_chosen = num_steps
        for k in range(1, num_steps):
            e_k, delta_gate_k, delta_bias_k, res_gate_k = self.loop_ctrl.get_step_params(k)

            # Separate frozen expert input (`u_norm`) from router/gate control input (`u_norm + e_k`)
            u_norm = self.layer.ffn_norm(h)
            u_ctrl = u_norm + e_k.to(u_norm.dtype).view(1, 1, D)
            u_norm_flat = u_norm.view(-1, D)
            u_ctrl_flat = u_ctrl.view(-1, D)

            logits_k = F.linear(u_ctrl_flat.float(), moe.gate.weight.float()) + delta_gate_k(u_ctrl_flat.float())
            probs_k = logits_k.sigmoid()
            if moe.use_expert_bias:
                scores_k = probs_k + moe.expert_bias.float() + delta_bias_k.float()
                _, idx_k = torch.topk(scores_k, k=top_k, dim=-1)
                w_k = torch.gather(probs_k, dim=1, index=idx_k)
            else:
                w_k, idx_k = torch.topk(probs_k, k=top_k, dim=-1)
            if moe.gate.norm_topk_prob:
                w_k = w_k / (w_k.sum(dim=-1, keepdim=True) + 1e-6)
            w_k = (w_k * moe.gate.routed_scaling_factor).to(u_norm.dtype)

            if tok_mask is not None:
                m_flat = tok_mask.view(-1)
                if m_flat.any():
                    sel_out = moe.experts(u_norm_flat[m_flat], idx_k[m_flat], w_k[m_flat])
                    if self.loop_ctrl.shared_expert is not None:
                        sel_out = sel_out + self.loop_ctrl.shared_expert(u_norm_flat[m_flat])
                    delta_k_flat = torch.zeros_like(u_norm_flat)
                    delta_k_flat = delta_k_flat.index_copy(0, m_flat.nonzero(as_tuple=False).squeeze(-1), sel_out)
                    delta_k = delta_k_flat.view(B, T, D)
                else:
                    delta_k = torch.zeros_like(h)
            else:
                delta_k = moe.experts(u_norm_flat, idx_k, w_k).view(B, T, D)
                if self.loop_ctrl.shared_expert is not None:
                    delta_k = delta_k + self.loop_ctrl.shared_expert(u_norm)

            g_k = torch.sigmoid(res_gate_k(u_ctrl.float())).to(h.dtype)
            upd = g_k * delta_k
            if tok_mask is not None:
                upd = torch.where(tok_mask.unsqueeze(-1), upd, torch.zeros_like(upd))
            h_prev = h
            h = h + upd

            if tok_mask is not None and tok_mask.any():
                m_flat = tok_mask.view(-1)
                pk_unit = F.normalize(probs_k[m_flat], dim=-1)
                div_l = (p0_unit[m_flat] * pk_unit).sum(dim=-1).mean()
                with torch.no_grad():
                    ov = (idx0[m_flat].unsqueeze(-1) == idx_k[m_flat].unsqueeze(-2)).any(dim=-1).float().mean().item()
                    g_bar = float(g_k.view(-1, D)[m_flat].float().mean().item())
                    d_norm = float((h.float() - h_prev.float()).view(-1, D)[m_flat].norm(dim=-1).mean().item() / sqrt_d)
            else:
                pk_unit = F.normalize(probs_k, dim=-1)
                div_l = (p0_unit * pk_unit).sum(dim=-1).mean()
                with torch.no_grad():
                    ov = (idx0.unsqueeze(-1) == idx_k.unsqueeze(-2)).any(dim=-1).float().mean().item()
                    g_bar = float(g_k.float().mean().item())
                    d_norm = float((h.float() - h_prev.float()).norm(dim=-1).mean().item() / sqrt_d)

            self.rt_state.div_losses.append(div_l)
            self.rt_state.overlaps.append(ov)
            self.rt_state.mean_gates.append(g_bar)
            self.rt_state.delta_norms.append(d_norm)

            if snap_dyn_v and v_head is not None:
                sf_k = torch.tensor([[[g_bar, d_norm]]], dtype=torch.float32, device=h.device)
                lam_k = float(v_head(h[:, -1:, :], sf_k).item())
                v_cdf += v_stay * lam_k
                v_stay *= 1.0 - lam_k
                if v_cdf >= 0.5 or k == num_steps - 1:
                    r_chosen = k + 1
                    break

        if snap_dyn_v:
            self.rt_state.chosen_ks.append(r_chosen)

        return h


class LFM25LoopedMoEModel(nn.Module):
    """Complete wrapper managing 4-bit frozen LFM2.5-8B-A1B-Base + trainable GQA/Control/Halting."""

    def __init__(
        self,
        lm: nn.Module,
        tokenizer: AutoTokenizer,
        loop_layers: list[int],
        rt_state: LoopRuntimeState,
        special_patch: SpecialTokenEmbeddingPatch,
        thought_proj: ThoughtProjector,
        loop_ctrls: nn.ModuleDict,
        gqa_anchor: GQAAnchor,
        device: torch.device,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.lm = lm
        self.tokenizer = tokenizer
        self.loop_layers = list(loop_layers)
        self.rt_state = rt_state
        self.special_patch = special_patch
        self.thought_proj = thought_proj
        self.loop_ctrls = loop_ctrls
        self.gqa_anchor = gqa_anchor
        self.device = device
        self.compute_dtype = compute_dtype
        self.v_head_ref: list[VerticalHaltingHead | None] = [None]
        self.v_head: VerticalHaltingHead | None = None
        self.h_head: HorizontalHaltingHead | None = None
        self.bypass_conv_at_lat: bool = False

    @classmethod
    def load_quantized_base(
        cls,
        model_id: str = MODEL_ID,
        loop_layers: list[int] | None = None,
        max_extra_loops: int = 2,
        gate_init_bias: float = -2.2,
        use_shared_expert: bool = False,
        shared_expert_dim: int = 512,
        device_str: str = "cuda",
    ) -> "LFM25LoopedMoEModel":
        device = torch.device(device_str)
        compute_dtype = detect_compute_dtype()
        loop_layers = list(loop_layers if loop_layers is not None else DEFAULT_LOOP_LAYERS)

        print(f"[LFM25] Streaming 4-bit load ({model_id}), compute_dtype={compute_dtype}...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        cfg = AutoConfig.from_pretrained(model_id)
        hidden_size = cfg.hidden_size

        sf_path = hf_hub_download(repo_id=model_id, filename="model.safetensors")
        print(f"[LFM25] Safetensors path: {sf_path}")

        # Build skeleton on meta device (0 CPU RAM!)
        with init_empty_weights():
            lm = AutoModelForCausalLM.from_config(cfg)

        rt_state = LoopRuntimeState()
        v_head_ref: list[VerticalHaltingHead | None] = [None]
        loop_ctrls = nn.ModuleDict()
        trainable_gqa_named: list[tuple[str, nn.Parameter]] = []

        with safe_open(sf_path, framework="pt", device="cpu") as sf:
            # Embeddings & final norm & rotary
            emb_w = sf.get_tensor("model.embed_tokens.weight")
            with torch.no_grad():
                valid_emb = emb_w[: len(tokenizer)].float()
                target_emb_norm = float(valid_emb.norm(dim=-1).mean().item())
                mean_e = valid_emb.mean(dim=0, keepdim=True)
                g = torch.Generator().manual_seed(42)
                init_spec = mean_e.repeat(2, 1) + torch.randn(2, hidden_size, generator=g) * 0.01
                init_spec = init_spec * (target_emb_norm / init_spec.norm(dim=-1, keepdim=True).clamp(min=1e-6))
                del valid_emb, mean_e

            _materialize_param(lm.model.embed_tokens, "weight", emb_w, device, compute_dtype, requires_grad=False)
            del emb_w
            _materialize_param(
                lm.model.embedding_norm, "weight", sf.get_tensor("model.embedding_norm.weight"), device, compute_dtype, requires_grad=False
            )
            # Re-instantiate pos_emb cleanly on target device (buffers are computed from config)
            rotary_cls = type(lm.model.pos_emb)
            lm.model.pos_emb = rotary_cls(config=cfg).to(device)

            # Tied lm_head
            lm.lm_head.weight = lm.model.embed_tokens.weight

            # Materialize & quantize all 24 layers one-by-one (peak CPU RAM < 1.5GB!)
            for i in range(cfg.num_hidden_layers):
                layer = lm.model.layers[i]
                lp = f"model.layers.{i}"

                _materialize_param(layer.operator_norm, "weight", sf.get_tensor(f"{lp}.operator_norm.weight"), device, compute_dtype, requires_grad=False)
                _materialize_param(layer.ffn_norm, "weight", sf.get_tensor(f"{lp}.ffn_norm.weight"), device, compute_dtype, requires_grad=False)

                if layer.is_attention_layer:
                    attn = layer.self_attn
                    for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                        _materialize_param(
                            getattr(attn, proj_name), "weight", sf.get_tensor(f"{lp}.self_attn.{proj_name}.weight"), device, torch.float32, requires_grad=True
                        )
                    for ln_name in ("q_layernorm", "k_layernorm"):
                        _materialize_param(
                            getattr(attn, ln_name), "weight", sf.get_tensor(f"{lp}.self_attn.{ln_name}.weight"), device, torch.float32, requires_grad=True
                        )
                    for pname, p in attn.named_parameters():
                        trainable_gqa_named.append((f"layers.{i}.self_attn.{pname}", p))
                else:
                    conv = layer.conv
                    _materialize_param(conv.conv, "weight", sf.get_tensor(f"{lp}.conv.conv.weight"), device, compute_dtype, requires_grad=False)
                    conv.in_proj = _make_frozen_linear4bit(sf.get_tensor(f"{lp}.conv.in_proj.weight"), device, compute_dtype)
                    conv.out_proj = _make_frozen_linear4bit(sf.get_tensor(f"{lp}.conv.out_proj.weight"), device, compute_dtype)

                if i < cfg.num_dense_layers:
                    ff = layer.feed_forward
                    ff.w1 = _make_frozen_linear4bit(sf.get_tensor(f"{lp}.feed_forward.w1.weight"), device, compute_dtype)
                    ff.w2 = _make_frozen_linear4bit(sf.get_tensor(f"{lp}.feed_forward.w2.weight"), device, compute_dtype)
                    ff.w3 = _make_frozen_linear4bit(sf.get_tensor(f"{lp}.feed_forward.w3.weight"), device, compute_dtype)
                else:
                    moe = layer.feed_forward
                    _materialize_param(moe.gate, "weight", sf.get_tensor(f"{lp}.feed_forward.gate.weight"), device, compute_dtype, requires_grad=False)
                    if moe.use_expert_bias:
                        _materialize_buffer(moe, "expert_bias", sf.get_tensor(f"{lp}.feed_forward.expert_bias"), device, torch.float32)
                    moe.experts = Frozen4BitMoEExperts(
                        num_experts=cfg.num_experts,
                        hidden_dim=hidden_size,
                        intermediate_dim=cfg.moe_intermediate_size,
                        sf_handle=sf,
                        layer_idx=i,
                        device=device,
                        compute_dtype=compute_dtype,
                    )

                ctrl = None
                if i in loop_layers and i >= cfg.num_dense_layers:
                    ctrl = VerticalLoopControl(
                        hidden_size=hidden_size,
                        num_experts=cfg.num_experts,
                        max_extra_loops=max_extra_loops,
                        gate_init_bias=gate_init_bias,
                        use_shared_expert=use_shared_expert,
                        shared_expert_dim=shared_expert_dim,
                    ).to(device)
                    loop_ctrls[str(i)] = ctrl

                lm.model.layers[i] = LoopedLfm2DecoderLayer(layer, i, ctrl, rt_state, v_head_ref)

                if (i + 1) % 6 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"  [LFM25] Loaded layer {i+1}/{cfg.num_hidden_layers} | VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GB")

        special_patch = SpecialTokenEmbeddingPatch(hidden_size, LAT_TOKEN_ID, END_LAT_TOKEN_ID, init_spec).to(device)
        thought_proj = ThoughtProjector(hidden_size, target_emb_norm=target_emb_norm).to(device)
        gqa_anchor = GQAAnchor(trainable_gqa_named).to(device)

        wrapper = cls(
            lm=lm,
            tokenizer=tokenizer,
            loop_layers=loop_layers,
            rt_state=rt_state,
            special_patch=special_patch,
            thought_proj=thought_proj,
            loop_ctrls=loop_ctrls,
            gqa_anchor=gqa_anchor,
            device=device,
            compute_dtype=compute_dtype,
        )
        wrapper.v_head_ref = v_head_ref
        gc.collect()
        torch.cuda.empty_cache()
        return wrapper

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        for layer in self.lm.model.layers:
            if isinstance(layer, LoopedLfm2DecoderLayer):
                layer.gradient_checkpointing = enabled

    def set_gqa_trainable(self, enabled: bool) -> None:
        for wrapped in self.lm.model.layers:
            layer = wrapped.layer
            if layer.is_attention_layer:
                for p in layer.self_attn.parameters():
                    p.requires_grad_(enabled)

    def get_gqa_param_map(self) -> dict[str, nn.Parameter]:
        out = {}
        for i, wrapped in enumerate(self.lm.model.layers):
            layer = wrapped.layer
            if layer.is_attention_layer:
                for pname, p in layer.self_attn.named_parameters():
                    out[f"layers.{i}.self_attn.{pname}"] = p
        return out

    def get_control_params(self) -> list[nn.Parameter]:
        params = list(self.special_patch.parameters()) + list(self.thought_proj.parameters())
        params += list(self.loop_ctrls.parameters())
        return [p for p in params if p.requires_grad]

    def get_gqa_params(self) -> list[nn.Parameter]:
        return [p for p in self.get_gqa_param_map().values() if p.requires_grad]

    def embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        base = self.lm.model.embed_tokens(input_ids)
        return self.special_patch.patch_input_embeds(input_ids, base)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_logits = self.lm.lm_head(hidden_states.to(self.lm.lm_head.weight.dtype))
        return self.special_patch.patch_logits(hidden_states, base_logits)

    def forward_embeds(
        self,
        inputs_embeds: torch.Tensor,
        active_k: int = 1,
        loop_token_mask: torch.Tensor | None = None,
        bypass_conv_mask: torch.Tensor | None = None,
        dynamic_vertical: bool = False,
        max_k: int = 3,
    ) -> torch.Tensor:
        """Run full 24-layer backbone on inputs_embeds without KV/conv cache (autograd-safe!)."""
        self.rt_state.reset(
            active_k=active_k,
            loop_token_mask=loop_token_mask,
            bypass_conv_mask=bypass_conv_mask if self.bypass_conv_at_lat else None,
            dynamic_vertical=dynamic_vertical,
            max_k=max_k,
        )
        with torch.amp.autocast("cuda", dtype=self.compute_dtype):
            out = self.lm.model(
                inputs_embeds=inputs_embeds.to(self.compute_dtype),
                use_cache=False,
            )
        return out.last_hidden_state

    def forward_plain_logits(self, input_ids: torch.Tensor, force_k: int | None = 1) -> torch.Tensor:
        embeds = self.embed_ids(input_ids)
        k = 1 if force_k is None else force_k
        h = self.forward_embeds(embeds, active_k=k)
        return self.compute_logits(h)

    def compute_gqa_anchor_loss(self) -> torch.Tensor:
        return self.gqa_anchor.compute_loss(self.get_gqa_param_map())

    def get_div_loss(self) -> torch.Tensor:
        if not self.rt_state.div_losses:
            return torch.tensor(0.0, device=self.device)
        return torch.stack(self.rt_state.div_losses).mean()

    def attach_halting_heads(self, init_v: float = 0.5, init_h: float = 0.4) -> None:
        d = self.lm.config.hidden_size
        self.v_head = VerticalHaltingHead(d, init_lam=init_v).to(self.device)
        self.h_head = HorizontalHaltingHead(d, init_lam=init_h).to(self.device)
        self.v_head_ref[0] = self.v_head

    def save_checkpoint(self, path: str, extra_meta: dict[str, Any] | None = None) -> None:
        payload = {
            "loop_layers": self.loop_layers,
            "lat_id": LAT_TOKEN_ID,
            "end_lat_id": END_LAT_TOKEN_ID,
            "bypass_conv_at_lat": self.bypass_conv_at_lat,
            "gqa_state": {k: v.detach().cpu().to(torch.bfloat16) for k, v in self.get_gqa_param_map().items()},
            "special_patch": {k: v.detach().cpu() for k, v in self.special_patch.state_dict().items()},
            "thought_proj": {k: v.detach().cpu() for k, v in self.thought_proj.state_dict().items()},
            "loop_ctrls": {k: v.detach().cpu() for k, v in self.loop_ctrls.state_dict().items()},
            "v_head": {k: v.detach().cpu() for k, v in self.v_head.state_dict().items()} if self.v_head is not None else None,
            "h_head": {k: v.detach().cpu() for k, v in self.h_head.state_dict().items()} if self.h_head is not None else None,
            "extra_meta": extra_meta or {},
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: str) -> dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.bypass_conv_at_lat = bool(ckpt.get("bypass_conv_at_lat", False))
        gqa_map = self.get_gqa_param_map()
        with torch.no_grad():
            for k, v in ckpt["gqa_state"].items():
                if k in gqa_map:
                    gqa_map[k].copy_(v.to(device=gqa_map[k].device, dtype=gqa_map[k].dtype))
        self.special_patch.load_state_dict(ckpt["special_patch"])
        self.thought_proj.load_state_dict(ckpt["thought_proj"])
        self.loop_ctrls.load_state_dict(ckpt["loop_ctrls"])
        if ckpt.get("v_head") is not None:
            if self.v_head is None:
                self.attach_halting_heads()
            self.v_head.load_state_dict(ckpt["v_head"])
        if ckpt.get("h_head") is not None and self.h_head is not None:
            self.h_head.load_state_dict(ckpt["h_head"])
        return ckpt.get("extra_meta", {})

    def inspect_memory_and_dtypes(self) -> dict[str, Any]:
        dtype_counts: dict[str, int] = {}
        trainable_params = 0
        frozen_params = 0
        for name, p in self.named_parameters():
            dt = str(p.dtype)
            n = p.numel()
            if isinstance(p, bnb.nn.Params4bit):
                dt = "nf4_uint8_packed"
            dtype_counts[dt] = dtype_counts.get(dt, 0) + n
            if p.requires_grad:
                trainable_params += n
            else:
                frozen_params += n
        alloc_gb = torch.cuda.memory_allocated() / (1024**3)
        res_gb = torch.cuda.memory_reserved() / (1024**3)
        return {
            "allocated_vram_gb": round(alloc_gb, 3),
            "reserved_vram_gb": round(res_gb, 3),
            "trainable_params": trainable_params,
            "frozen_elements": frozen_params,
            "dtype_breakdown": dtype_counts,
        }
