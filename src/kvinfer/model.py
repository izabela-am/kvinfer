"""A hand-written GPT-2 forward pass that loads HuggingFace weights.

The point of owning the forward pass is owning where K and V live. The model
never stores keys/values itself: each layer asks a `BatchView` (see
kv_cache.py) for the past K/V of every sequence in the batch and hands back
the K/V of the tokens it just processed. Contiguous, paged and prefix-shared
storage all plug in behind that one interface.

Shapes used throughout:
    B = sequences in the batch      T = new tokens this pass (padded)
    P = longest cached past (padded) H = heads   D = head_dim
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from .kv_cache import BatchView


@dataclass(frozen=True)
class GPT2Config:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    eos_token_id: int = 50256

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def kv_bytes_per_token(self, dtype_bytes: int = 4) -> int:
        """2 (K and V) x layers x heads x head_dim x dtype_bytes."""
        return 2 * self.n_layer * self.n_head * self.head_dim * dtype_bytes


class Block(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # produces Q, K, V
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.mlp_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)

    def attend(self, x: torch.Tensor, mask: torch.Tensor, kv: BatchView | None, layer: int):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, D)
        q, k, v = (t.view(B, T, self.n_head, -1).transpose(1, 2) for t in (q, k, v))

        keys, values = k, v
        if kv is not None:
            past = kv.read(layer)  # (B, H, P, D) each, or None when P == 0
            kv.write(layer, k, v)  # new tokens' K/V go to the cache
            if past is not None:
                keys = torch.cat([past[0], k], dim=2)
                values = torch.cat([past[1], v], dim=2)

        att = (q @ keys.transpose(-1, -2)) / math.sqrt(q.shape[-1])  # (B, H, T, P+T)
        att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        y = (att @ values).transpose(1, 2).reshape(B, T, C)
        return self.c_proj(y)

    def forward(self, x, mask, kv, layer):
        x = x + self.attend(self.ln_1(x), mask, kv, layer)
        return x + self.mlp_proj(F.gelu(self.c_fc(self.ln_2(x)), approximate="tanh"))


class GPT2(nn.Module):
    def __init__(self, cfg: GPT2Config = GPT2Config()):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.h = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)

    @property
    def device(self) -> torch.device:
        return self.wte.weight.device

    @classmethod
    def from_pretrained(cls, name: str = "gpt2", device: str | torch.device = "cpu") -> GPT2:
        """Copy weights out of the HuggingFace checkpoint into this module."""
        from transformers import GPT2LMHeadModel

        hf = GPT2LMHeadModel.from_pretrained(name)
        c = hf.config
        model = cls(GPT2Config(c.vocab_size, c.n_positions, c.n_embd, c.n_layer, c.n_head, c.eos_token_id))
        model.load_hf_state_dict(hf.state_dict())
        return model.to(device).eval()

    def load_hf_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        own = {}
        for key, w in sd.items():
            if not key.startswith("transformer.") or key.endswith((".attn.bias", ".attn.masked_bias")):
                continue  # lm_head is tied to wte; attn.bias is HF's causal-mask buffer
            name = key.removeprefix("transformer.")
            name = name.replace(".attn.c_", ".c_").replace(".mlp.c_fc", ".c_fc").replace(".mlp.c_proj", ".mlp_proj")
            # HF GPT-2 uses Conv1D, which stores weights as (in, out); nn.Linear wants (out, in).
            if name.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight", "mlp_proj.weight")):
                w = w.t()
            own[name] = w
        self.load_state_dict(own)

    def hidden(
        self,
        input_ids: torch.Tensor,
        kv: BatchView | None = None,
    ) -> torch.Tensor:
        """Run the stack over `input_ids` (B, T) and return final hidden states (B, T, C).

        With `kv`, sequence b already has `kv.past_lens[b]` tokens cached and
        only its first `kv.new_lens[b]` columns of `input_ids` are real; the
        rest is padding whose outputs the caller must ignore.
        """
        B, T = input_ids.shape
        dev = input_ids.device
        steps = torch.arange(T, device=dev)
        causal = steps[None, :] <= steps[:, None]  # (T, T): query i sees new token j <= i

        if kv is None:
            pos = steps.expand(B, T)
            mask = causal[None, None]
        else:
            # Each sequence continues from its own length, so positions differ per row.
            pos = (kv.past_lens[:, None] + steps).clamp(max=self.cfg.n_positions - 1)
            mask = causal.expand(B, T, T)
            if kv.P > 0:
                # Past slot j is real for sequence b only if j < past_lens[b].
                past_ok = torch.arange(kv.P, device=dev)[None, :] < kv.past_lens[:, None]
                mask = torch.cat([past_ok[:, None, :].expand(B, T, kv.P), mask], dim=2)
            mask = mask[:, None]  # broadcast over heads

        x = self.wte(input_ids) + self.wpe(pos)
        for i, block in enumerate(self.h):
            x = block(x, mask, kv, i)
        return self.ln_f(x)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, kv: BatchView | None = None) -> torch.Tensor:
        """Logits for every position: (B, T, vocab)."""
        return self.hidden(input_ids, kv) @ self.wte.weight.t()

    @torch.inference_mode()
    def next_token_logits(self, input_ids: torch.Tensor, kv: BatchView | None = None) -> torch.Tensor:
        """Logits after each sequence's last real token: (B, vocab).

        Projecting only one position per sequence skips the 50k-wide unembedding
        for every prefill token, which is most of the cost of a naive prefill.
        """
        x = self.hidden(input_ids, kv)
        if kv is None:
            last = x[:, -1]
        else:
            last = x[torch.arange(x.shape[0], device=x.device), kv.new_lens - 1]
        return last @ self.wte.weight.t()


def pick_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
