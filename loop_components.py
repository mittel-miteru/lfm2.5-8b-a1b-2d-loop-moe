"""Core trainable control components for LFM2.5-8B-A1B-Base 2D Looped MoE.

All components are designed to preserve exact 1-pass equivalence at Step 0,
avoid touching frozen 4-bit base weights, and keep total trainable VRAM small.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpecialTokenEmbeddingPatch(nn.Module):
    """Out-of-place [2, D] trainable embedding patch for [LAT] / [/LAT].

    Keeps the 128,000-row `embed_tokens` completely frozen (zero AdamW overhead)
    while maintaining `tie_word_embeddings=True` between input embeddings and
    output logits at the two reserved token IDs.
    """

    def __init__(self, hidden_size: int, lat_id: int, end_lat_id: int, init_vecs: torch.Tensor | None = None) -> None:
        super().__init__()
        self.lat_id = int(lat_id)
        self.end_lat_id = int(end_lat_id)
        if init_vecs is not None:
            w = init_vecs.detach().clone().float()
        else:
            w = torch.randn(2, hidden_size, dtype=torch.float32) * 0.02
        self.weight = nn.Parameter(w)  # [2, D] in fp32 for optimizer stability

    def patch_input_embeds(self, input_ids: torch.Tensor, base_embeds: torch.Tensor) -> torch.Tensor:
        """Replace embeddings at lat_id / end_lat_id positions out-of-place."""
        w = self.weight.to(dtype=base_embeds.dtype, device=base_embeds.device)
        m_lat = (input_ids == self.lat_id).unsqueeze(-1)
        m_end = (input_ids == self.end_lat_id).unsqueeze(-1)
        out = torch.where(m_lat, w[0].view(1, 1, -1), base_embeds)
        out = torch.where(m_end, w[1].view(1, 1, -1), out)
        return out

    def patch_logits(self, hidden_states: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        """Replace logits at lat_id / end_lat_id columns out-of-place (tied weight)."""
        w = self.weight.to(dtype=hidden_states.dtype, device=hidden_states.device)
        spec_logits = F.linear(hidden_states, w)  # [B, T, 2]
        # Build out-of-place scatter index for the two columns
        idx = torch.tensor([self.lat_id, self.end_lat_id], dtype=torch.long, device=base_logits.device)
        idx = idx.view(1, 1, 2).expand(base_logits.shape[0], base_logits.shape[1], 2)
        return base_logits.scatter(-1, idx, spec_logits.to(base_logits.dtype))


class ThoughtProjector(nn.Module):
    """Maps final hidden state -> next continuous thought input embedding.

    Applies target_emb_norm L2 scaling (matching frozen token embedding norm)
    plus a zero-initialized lightweight residual bottleneck MLP.
    """

    def __init__(self, hidden_size: int, target_emb_norm: float, bottleneck: int = 256) -> None:
        super().__init__()
        self.register_buffer("target_emb_norm", torch.tensor(float(target_emb_norm), dtype=torch.float32))
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(bottleneck, hidden_size)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, last_h: torch.Tensor) -> torch.Tensor:
        dtype = last_h.dtype
        hf = last_h.float()
        delta = self.fc2(self.act(self.fc1(self.norm(hf))))
        combined = hf + delta
        scaled = combined * (self.target_emb_norm / combined.norm(dim=-1, keepdim=True).clamp(min=1e-6))
        return scaled.to(dtype)


class BottleneckResidualGate(nn.Module):
    """Low-parameter token-wise residual gate: D -> bottleneck -> D -> sigmoid."""

    def __init__(self, hidden_size: int, bottleneck: int = 256, init_bias: float = -2.2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, bottleneck, bias=True)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(bottleneck, hidden_size, bias=True)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.fc2.bias, init_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class LoopSharedExpert(nn.Module):
    """Optional trainable SwiGLU Shared Expert activated ONLY on extra vertical loops (k >= 1).
    Per Spec §3.2 expansion option: output projection zero-initialized so Step 0 is unchanged
    and k=0 (1-pass) is 100% untouched."""

    def __init__(self, hidden_size: int, intermediate_size: int = 512) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)
        nn.init.zeros_(self.w2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        return self.w2(F.silu(self.w1(xf)) * self.w3(xf)).to(dtype)


class VerticalLoopControl(nn.Module):
    """Per-MoE-layer control weights for vertical loop steps k >= 1."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int = 32,
        max_extra_loops: int = 2,
        gate_init_bias: float = -2.2,
        use_shared_expert: bool = False,
        shared_expert_dim: int = 512,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.max_extra_loops = max_extra_loops
        self.use_shared_expert = use_shared_expert

        self.depth_emb = nn.Parameter(torch.zeros(max_extra_loops, hidden_size, dtype=torch.float32))
        self.delta_gate = nn.ModuleList([nn.Linear(hidden_size, num_experts, bias=False) for _ in range(max_extra_loops)])
        for lin in self.delta_gate:
            nn.init.zeros_(lin.weight)
        self.delta_expert_bias = nn.Parameter(torch.zeros(max_extra_loops, num_experts, dtype=torch.float32))
        self.res_gates = nn.ModuleList(
            [BottleneckResidualGate(hidden_size, bottleneck=256, init_bias=gate_init_bias) for _ in range(max_extra_loops)]
        )
        self.shared_expert = LoopSharedExpert(hidden_size, intermediate_size=shared_expert_dim) if use_shared_expert else None

    def get_step_params(self, k: int) -> tuple[torch.Tensor, nn.Linear, torch.Tensor, nn.Linear]:
        assert 1 <= k <= self.max_extra_loops, f"k={k} out of range 1..{self.max_extra_loops}"
        idx = k - 1
        return self.depth_emb[idx], self.delta_gate[idx], self.delta_expert_bias[idx], self.res_gates[idx]


class VerticalHaltingHead(nn.Module):
    """PonderNet-2D Vertical Halting Head taking [LN(h_k), g_bar_k, delta_norm_k]."""

    def __init__(self, hidden_size: int, bottleneck_dim: int = 256, init_lam: float = 0.5) -> None:
        super().__init__()
        self.h_norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size + 2, bottleneck_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(bottleneck_dim, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, math.log(init_lam / (1.0 - init_lam)))

    def forward(self, h_seq: torch.Tensor, scalar_feats: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.h_norm(h_seq.float()), scalar_feats.float()], dim=-1)
        return torch.sigmoid(self.fc2(self.act(self.fc1(x)))).squeeze(-1)


class HorizontalHaltingHead(nn.Module):
    """PonderNet-2D Horizontal Halting Head taking LN(last_h_t)."""

    def __init__(self, hidden_size: int, bottleneck_dim: int = 256, init_lam: float = 0.4) -> None:
        super().__init__()
        self.h_norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, bottleneck_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(bottleneck_dim, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, math.log(init_lam / (1.0 - init_lam)))

    def forward(self, h_seq: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc2(self.act(self.fc1(self.h_norm(h_seq.float()))))).squeeze(-1)


class GQAAnchor(nn.Module):
    """Stores frozen bf16 snapshot of trainable GQA weights (~126MB) for L2 drift regularization."""

    def __init__(self, named_gqa_params: list[tuple[str, nn.Parameter]]) -> None:
        super().__init__()
        self._names: list[str] = []
        for name, p in named_gqa_params:
            buf_name = "w0_" + name.replace(".", "_")
            self.register_buffer(buf_name, p.detach().clone().to(torch.bfloat16))
            self._names.append((name, buf_name))

    def compute_loss(self, param_map: dict[str, nn.Parameter]) -> torch.Tensor:
        losses = []
        for name, buf_name in self._names:
            p = param_map[name]
            w0 = getattr(self, buf_name)
            losses.append(F.mse_loss(p.float(), w0.float()))
        return torch.stack(losses).mean() if losses else torch.tensor(0.0)
