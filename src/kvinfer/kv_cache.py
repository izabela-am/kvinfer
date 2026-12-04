"""KV cache storage backends.

ContiguousKVCache  one pre-allocated row of `max_seq_len` tokens per sequence
                   slot. Simple, but every sequence pays for the worst case.

A backend hands the model a `BatchView` for one forward pass. The view
resolves "token t of sequence b" to a physical location once, and all layers
reuse those index tensors.
"""

from __future__ import annotations

import torch

from .model import GPT2Config


class OutOfBlocks(RuntimeError):
    """The cache cannot hold more tokens until something is freed."""


class BatchView:
    """What the model sees of the cache during one forward pass."""

    def __init__(self, cache, past_lens: list[int], new_lens: list[int]):
        dev = cache.device
        self.cache = cache
        self.P = max(past_lens)
        self.past_lens = torch.tensor(past_lens, device=dev)
        self.new_lens = torch.tensor(new_lens, device=dev)
        # Flat list of the real (non-padding) new tokens: batch row and column.
        rows = [b for b, n in enumerate(new_lens) for _ in range(n)]
        cols = [i for n in new_lens for i in range(n)]
        self.src_row = torch.tensor(rows, device=dev)
        self.src_col = torch.tensor(cols, device=dev)

    def read(self, layer: int):
        """Past K, V as (B, H, P, D) each, or None if nothing is cached."""
        return self.cache._read(layer, self) if self.P else None

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Store K, V (B, H, T, D) of the new tokens; padding columns are dropped."""
        self.cache._write(layer, self, k[self.src_row, :, self.src_col], v[self.src_row, :, self.src_col])


# --------------------------------------------------------------------------
# Static allocation
# --------------------------------------------------------------------------


class ContiguousKVCache:
    """Pre-allocates `max_batch` x `max_seq_len` token slots up front.

    Storage is (layers, max_batch, heads, max_seq_len, head_dim) for K and
    again for V: the whole worst case is reserved whether or not it is used.
    """

    def __init__(self, cfg: GPT2Config, max_batch: int, max_seq_len: int, device="cpu", dtype=torch.float32):
        shape = (cfg.n_layer, max_batch, cfg.n_head, max_seq_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.device = self.k.device
        self.max_seq_len = max_seq_len
        self.bytes_per_token = cfg.kv_bytes_per_token(self.k.element_size())
        self._free_slots = list(range(max_batch - 1, -1, -1))
        self._slot: dict[int, int] = {}
        self._len: dict[int, int] = {}

    # -- lifecycle -----------------------------------------------------------
    @property
    def max_seq_tokens(self) -> int:
        return self.max_seq_len

    def admit(self, seq_id: int, tokens: list[int], prefix_len: int = 0) -> int | None:
        """Give the sequence a slot. Returns tokens already cached (always 0), or None if full."""
        if not self._free_slots or len(tokens) > self.max_seq_len:
            return None
        self._slot[seq_id] = self._free_slots.pop()
        self._len[seq_id] = 0
        return 0

    def reserve(self, seq_id: int, past_len: int, new_total: int) -> None:
        if new_total > self.max_seq_len:
            raise OutOfBlocks(f"sequence needs {new_total} tokens, slot holds {self.max_seq_len}")
        self._len[seq_id] = new_total

    def free(self, seq_id: int) -> None:
        self._free_slots.append(self._slot.pop(seq_id))
        del self._len[seq_id]

    def register_prefix(self, seq_id: int, prefix_tokens: list[int]) -> None:
        pass  # rows are private; nothing to share

    # -- model-facing ---------------------------------------------------------
    def view(self, seq_ids: list[int], past_lens: list[int], new_lens: list[int]) -> BatchView:
        view = BatchView(self, past_lens, new_lens)
        slots = [self._slot[s] for s in seq_ids]
        view.slots = torch.tensor(slots, device=self.device)
        # A batch occupying slots 0..B-1 in order can be read as a view, with no copy.
        view.slot_range = slots == list(range(len(slots)))
        view.dst_slot = view.slots[view.src_row]
        view.dst_pos = view.past_lens[view.src_row] + view.src_col
        return view

    def _read(self, layer, view):
        k, v = self.k[layer, :, :, : view.P], self.v[layer, :, :, : view.P]
        if view.slot_range:
            n = len(view.slots)
            return k[:n], v[:n]
        return k[view.slots], v[view.slots]

    def _write(self, layer, view, k, v):
        self.k[layer][view.dst_slot, :, view.dst_pos] = k
        self.v[layer][view.dst_slot, :, view.dst_pos] = v

    def stats(self) -> dict:
        total = self.k.shape[1] * self.max_seq_len
        used = sum(self._len.values())
        return {
            "backend": "contiguous",
            "reserved_tokens": len(self._slot) * self.max_seq_len,
            "used_tokens": used,
            "capacity_tokens": total,
            "reserved_bytes": len(self._slot) * self.max_seq_len * self.bytes_per_token,
            "used_bytes": used * self.bytes_per_token,
        }
