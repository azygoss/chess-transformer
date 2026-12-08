"""Dual-head 64-square Board Transformer (5-10M parameters) for Searchless & MCTS chess.

Architecture highlights:
  - 64 square tokens (piece + absolute square + castling + en-passant embeddings)
  - 12-layer Pre-RMSNorm Transformer with QK-Norm, SwiGLU FFN, and 2D Rotary Position Embeddings (2D RoPE)
  - Fused memory-efficient SDPA (no float attn_mask -> ~2x faster & half VRAM on Tesla T4)
  - LC0 BT4-style Bilinear Attention Policy Head over the exact 1,858 canonical moves
  - Multi-query Attention-Pooled WDL Value Head (Win / Draw / Loss) + auxiliary scalar eval head
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_transformer.encoding import NUM_MOVES, POLICY_FROM_SQ, POLICY_PROMO_TYPE, POLICY_TO_SQ


@dataclass
class ChessTransformerConfig:
    d_model: int = 256
    n_layers: int = 12
    n_heads: int = 8
    d_ff: int = 640
    d_policy: int = 128
    n_value_queries: int = 4
    dropout: float = 0.0
    num_moves: int = NUM_MOVES

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "ChessTransformerConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "ChessTransformerConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def _build_2d_rope_cache(d_head: int, base: float = 100.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute 2D RoPE (cos, sin) tables for 64 board squares: [1, 1, 64, d_head].

    First half of d_head encodes rank (0..7), second half encodes file (0..7).
    Using base=100.0 gives rich angular resolution across the 8x8 grid.
    """
    assert d_head % 4 == 0, "d_head must be divisible by 4 for 2D RoPE"
    half = d_head // 2
    quarter = d_head // 4
    inv_freq = 1.0 / (base ** (torch.arange(0, quarter, dtype=torch.float32) / quarter))

    ranks = torch.arange(8, dtype=torch.float32).repeat_interleave(8)  # [64]
    files = torch.arange(8, dtype=torch.float32).repeat(8)             # [64]

    ang_r = torch.outer(ranks, inv_freq)  # [64, quarter]
    ang_f = torch.outer(files, inv_freq)  # [64, quarter]
    ang = torch.cat([ang_r, ang_r, ang_f, ang_f], dim=-1)  # [64, d_head]
    cos = ang.cos().view(1, 1, 64, d_head)
    sin = ang.sin().view(1, 1, 64, d_head)
    return cos, sin


def _rotate_half_2d(x: torch.Tensor) -> torch.Tensor:
    """Rotate pairs within rank-half and file-half separately."""
    x_r, x_f = x.chunk(2, dim=-1)
    r1, r2 = x_r.chunk(2, dim=-1)
    f1, f2 = x_f.chunk(2, dim=-1)
    return torch.cat([-r2, r1, -f2, f1], dim=-1)


def apply_2d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.to(x.dtype)) + (_rotate_half_2d(x) * sin.to(x.dtype))


class BoardAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # [B, L, H, d_head]
        q = apply_2d_rope(self.q_norm(q).transpose(1, 2), rope_cos, rope_sin)
        k = apply_2d_rope(self.k_norm(k).transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = BoardAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope_cos, rope_sin)
        x = x + self.ffn(self.norm2(x))
        return x


class AttentionPolicyHead(nn.Module):
    """LC0 BT4-style bilinear square-to-square attention policy head (1,858 moves)."""

    def __init__(self, d_model: int, d_policy: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(d_policy)
        self.q_proj = nn.Linear(d_model, d_policy, bias=False)
        self.k_proj = nn.Linear(d_model, d_policy, bias=False)
        self.promo_from = nn.Linear(d_model, 3, bias=False)
        self.promo_to = nn.Linear(d_model, 3, bias=False)
        self.move_bias = nn.Parameter(torch.zeros(NUM_MOVES))

        gather_idx = torch.from_numpy(POLICY_FROM_SQ * 64 + POLICY_TO_SQ).long()
        self.register_buffer("gather_idx", gather_idx, persistent=False)

        under_mask = POLICY_PROMO_TYPE > 0
        under_move_idx = torch.from_numpy(under_mask.nonzero()[0]).long()
        under_from_sq = torch.from_numpy(POLICY_FROM_SQ[under_mask]).long()
        under_to_sq = torch.from_numpy(POLICY_TO_SQ[under_mask]).long()
        under_ptype = torch.from_numpy(POLICY_PROMO_TYPE[under_mask] - 1).long()
        self.register_buffer("under_move_idx", under_move_idx, persistent=False)
        self.register_buffer("under_from_sq", under_from_sq, persistent=False)
        self.register_buffer("under_to_sq", under_to_sq, persistent=False)
        self.register_buffer("under_ptype", under_ptype, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(h)
        k = self.k_proj(h)
        mat = torch.bmm(q, k.transpose(1, 2)) * self.scale
        flat = mat.reshape(h.size(0), 4096)
        logits = flat[:, self.gather_idx]

        pf = self.promo_from(h[:, self.under_from_sq])
        pt = self.promo_to(h[:, self.under_to_sq])
        p_off = (pf + pt).gather(
            2, self.under_ptype.view(1, -1, 1).expand(h.size(0), -1, 1)
        ).squeeze(-1)

        logits = logits.clone()
        logits[:, self.under_move_idx] = logits[:, self.under_move_idx] + p_off
        return logits + self.move_bias


class AttentionValueHead(nn.Module):
    """Multi-query attention pooling -> WDL [Win, Draw, Loss] + auxiliary scalar eval."""

    def __init__(self, d_model: int, n_queries: int = 4):
        super().__init__()
        self.n_queries = n_queries
        self.d_val = d_model // n_queries
        self.queries = nn.Parameter(torch.randn(1, n_queries, self.d_val) * 0.02)
        self.k_proj = nn.Linear(d_model, self.d_val, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_val, bias=False)
        self.fc1 = nn.Linear(n_queries * self.d_val, d_model)
        self.fc_wdl = nn.Linear(d_model, 3)
        self.fc_cp = nn.Linear(d_model, 1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = h.size(0)
        k = self.k_proj(h)
        v = self.v_proj(h)
        q = self.queries.expand(B, -1, -1)
        attn = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_val)
        attn = F.softmax(attn, dim=-1)
        pooled = torch.bmm(attn, v).reshape(B, self.n_queries * self.d_val)
        hidden = F.silu(self.fc1(pooled))
        wdl_logits = self.fc_wdl(hidden)
        cp_pred = torch.tanh(self.fc_cp(hidden)).squeeze(-1)
        return wdl_logits, cp_pred


class ChessTransformer(nn.Module):
    def __init__(self, config: ChessTransformerConfig):
        super().__init__()
        self.config = config
        D = config.d_model

        self.piece_emb = nn.Embedding(13, D)
        self.square_emb = nn.Parameter(torch.randn(1, 64, D) * 0.02)
        self.castling_proj = nn.Linear(4, D, bias=False)
        self.ep_emb = nn.Parameter(torch.randn(D) * 0.02)
        self.in_norm = RMSNorm(D)

        self.blocks = nn.ModuleList([
            TransformerBlock(D, config.n_heads, config.d_ff, dropout=config.dropout)
            for _ in range(config.n_layers)
        ])
        self.out_norm = RMSNorm(D)

        self.policy_head = AttentionPolicyHead(D, config.d_policy)
        self.value_head = AttentionValueHead(D, config.n_value_queries)

        rope_cos, rope_sin = _build_2d_rope_cache(D // config.n_heads)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, board: torch.Tensor, meta: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = board.size(0)
        x = self.piece_emb(board.long()) + self.square_emb

        meta_i = meta.to(torch.int32)
        castling = torch.stack(
            [(meta_i & 1) != 0, (meta_i & 2) != 0, (meta_i & 4) != 0, (meta_i & 8) != 0],
            dim=-1,
        ).to(x.dtype)
        x = x + self.castling_proj(castling).unsqueeze(1)

        # En passant target square on rank 6 (canonical squares 40..47) — branchless for torch.compile
        ep_file = (meta_i >> 4) & 0xF
        has_ep = ep_file > 0
        ep_idx = torch.where(has_ep, ep_file - 1, torch.zeros_like(ep_file)).long()
        ep_sq = 40 + ep_idx
        ep_mask = has_ep.to(x.dtype).view(B, 1, 1) * self.ep_emb.view(1, 1, -1)
        x = x.scatter_add(1, ep_sq.view(B, 1, 1).expand(-1, 1, x.size(-1)), ep_mask)

        x = self.in_norm(x)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        h = self.out_norm(x)

        policy_logits = self.policy_head(h)
        wdl_logits, cp_pred = self.value_head(h)
        return policy_logits, wdl_logits, cp_pred

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
