"""Original decoder-only causal Transformer neural architecture.

No pretrained checkpoint, external model weights, or Hugging Face model code
is imported or loaded anywhere in this module.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class ModelConfig:
    vocab_size: int
    context_length: int = 1024
    width: int = 512
    layers: int = 8
    heads: int = 8
    ffn_width: int = 2048
    dropout: float = 0.0

    def validate(self):
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.vocab_size < 256 or min(self.context_length, self.width, self.layers, self.heads, self.ffn_width) <= 0:
            raise ValueError("Invalid model dimensions")


class CausalAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.width = cfg.width
        self.proj_qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.out = nn.Linear(cfg.width, cfg.width)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor,
                past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False):
        b, t, d = x.shape
        head_dim = d // self.heads
        q, k, v = self.proj_qkv(x).chunk(3, dim=-1)
        q = q.reshape(b, t, self.heads, head_dim).transpose(1, 2)
        k = k.reshape(b, t, self.heads, head_dim).transpose(1, 2)
        v = v.reshape(b, t, self.heads, head_dim).transpose(1, 2)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        drop_p = self.dropout.p if self.training else 0.0
        if past_kv is None:
            # is_causal=True prohibits reading future positions.
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)
        elif t == 1:
            # Single-token decode step attends strictly to all prior cached keys + itself.
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=drop_p)
        else:
            past_len = past_kv[0].size(2)
            total_len = past_len + t
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        out = self.out(a.transpose(1, 2).contiguous().reshape(b, t, d))
        if use_cache:
            return out, (k, v)
        return out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = CausalAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.ffn = nn.Sequential(nn.Linear(cfg.width, cfg.ffn_width),
                                 nn.GELU(), nn.Linear(cfg.ffn_width, cfg.width),
                                 nn.Dropout(cfg.dropout))

    def forward(self, x: torch.Tensor,
                past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False):
        if use_cache:
            attn_out, present_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=True)
            x = x + attn_out
            return x + self.ffn(self.norm2(x)), present_kv
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class AncestorModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.width)
        self.pos = nn.Embedding(cfg.context_length, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        self.head.weight = self.token.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2:
            raise ValueError("Expected batch, time token IDs")
        b, t = ids.shape
        if t > self.cfg.context_length or t < 1:
            raise ValueError("Context window overflow or empty sequence")
        x = self.token(ids) + self.pos(torch.arange(t, device=ids.device))[None, :, :]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def forward_with_cache(self, ids: torch.Tensor,
                           past_kv: KVCache | None = None,
                           *, last_only: bool = False) -> tuple[torch.Tensor, KVCache]:
        """Incremental KV-cached causal forward pass for fast autoregressive generation."""
        if ids.ndim != 2:
            raise ValueError("Expected batch, time token IDs")
        b, t = ids.shape
        offset = past_kv[0][0].size(2) if past_kv else 0
        if t < 1 or offset + t > self.cfg.context_length:
            raise ValueError("Context window overflow or empty sequence")
        pos_ids = torch.arange(offset, offset + t, device=ids.device)
        x = self.token(ids) + self.pos(pos_ids)[None, :, :]
        new_kv: KVCache = []
        for i, block in enumerate(self.blocks):
            layer_past = past_kv[i] if past_kv is not None else None
            x, present = block(x, past_kv=layer_past, use_cache=True)
            new_kv.append(present)
        if last_only:
            x = x[:, -1:, :]
        return self.head(self.norm(x)), new_kv

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.eval()
        if max_new_tokens <= 0:
            return ids
        past_kv: KVCache | None = None
        if ids.size(1) <= self.cfg.context_length:
            logits, past_kv = self.forward_with_cache(ids, past_kv=None, last_only=True)
            step_logits = logits[:, -1, :]
        else:
            step_logits = self(ids[:, -self.cfg.context_length:])[:, -1, :]
        for step in range(max_new_tokens):
            prob = torch.softmax(step_logits / temperature, dim=-1)
            next_id = torch.multinomial(prob, 1)
            ids = torch.cat([ids, next_id], dim=1)
            if step + 1 >= max_new_tokens:
                break
            if past_kv is not None and past_kv[0][0].size(2) < self.cfg.context_length:
                logits, past_kv = self.forward_with_cache(next_id, past_kv=past_kv, last_only=True)
                step_logits = logits[:, -1, :]
            else:
                past_kv = None
                step_logits = self(ids[:, -self.cfg.context_length:])[:, -1, :]
        return ids

    def manifest(self):
        return asdict(self.cfg)
