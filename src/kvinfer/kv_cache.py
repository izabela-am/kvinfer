"""KV cache storage backends.

Two ways to store the same data:

ContiguousKVCache  one pre-allocated row of `max_seq_len` tokens per sequence
                   slot. Simple, but every sequence pays for the worst case.

PagedKVCache       a pool of fixed-size blocks plus a per-sequence block
                   table, like virtual memory. A sequence only holds the
                   blocks it has filled, blocks need not be adjacent, and
                   ref-counted blocks can be shared between sequences
                   (prefix caching) with copy-on-write.

Both hand the model a `BatchView` for one forward pass. The view resolves
"token t of sequence b" to a physical location once, and all layers reuse
those index tensors.
"""

from __future__ import annotations

import hashlib
from array import array
from collections import Counter, OrderedDict
from dataclasses import dataclass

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


# --------------------------------------------------------------------------
# Paged allocation
# --------------------------------------------------------------------------


class BlockAllocator:
    """Free list plus reference counts over `num_blocks` physical blocks."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))  # stack; block 0 is handed out first
        self.refcount = [0] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    def alloc(self) -> int:
        if not self._free:
            raise OutOfBlocks("no free KV blocks")
        block = self._free.pop()
        self.refcount[block] = 1
        return block

    def incref(self, block: int) -> None:
        assert self.refcount[block] > 0, "incref on a free block"
        self.refcount[block] += 1

    def decref(self, block: int) -> None:
        assert self.refcount[block] > 0, "double free"
        self.refcount[block] -= 1
        if self.refcount[block] == 0:
            self._free.append(block)


@dataclass
class PrefixEntry:
    tokens: tuple[int, ...]
    blocks: list[int]  # cover tokens [0, len(tokens)); the last one may be partly filled


def prefix_key(tokens) -> bytes:
    return hashlib.blake2b(array("I", tokens).tobytes(), digest_size=16).digest()


class PagedKVCache:
    """Block pool + block tables + prefix cache.

    Storage is (layers, num_blocks, heads, block_size, head_dim). Sequence
    token t lives in physical block `table[t // block_size]` at offset
    `t % block_size`.
    """

    def __init__(self, cfg: GPT2Config, num_blocks: int, block_size: int = 16, device="cpu", dtype=torch.float32):
        shape = (cfg.n_layer, num_blocks, cfg.n_head, block_size, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.device = self.k.device
        self.block_size = block_size
        self.bytes_per_token = cfg.kv_bytes_per_token(self.k.element_size())
        self.allocator = BlockAllocator(num_blocks)
        self.tables: dict[int, list[int]] = {}  # seq_id -> physical blocks
        self._len: dict[int, int] = {}
        self.prefixes: OrderedDict[bytes, PrefixEntry] = OrderedDict()  # least recently used first
        self.counters = {"prefix_hits": 0, "prefix_misses": 0, "prefix_evictions": 0, "cow_copies": 0}

    def _blocks_for(self, n_tokens: int) -> int:
        return -(-n_tokens // self.block_size)

    # -- allocation ----------------------------------------------------------
    def _alloc(self) -> int:
        """Take a free block, evicting least-recently-used prefixes if the pool is dry."""
        while self.allocator.num_free == 0 and self.prefixes:
            self._evict_lru_prefix()
        return self.allocator.alloc()

    def _evict_lru_prefix(self) -> None:
        _, entry = self.prefixes.popitem(last=False)
        for block in entry.blocks:
            self.allocator.decref(block)  # frees it unless a running sequence still shares it
        self.counters["prefix_evictions"] += 1

    def _reclaimable(self, keep: PrefixEntry | None) -> int:
        """Blocks that evicting prefix entries (other than `keep`) would free right now."""
        holders = Counter(b for e in self.prefixes.values() if e is not keep for b in e.blocks)
        return sum(1 for block, n in holders.items() if self.allocator.refcount[block] == n)

    # -- lifecycle -----------------------------------------------------------
    @property
    def max_seq_tokens(self) -> int:
        return self.allocator.num_blocks * self.block_size

    def admit(self, seq_id: int, tokens: list[int], prefix_len: int = 0) -> int | None:
        """Create a block table for the sequence, sharing a cached prefix if one matches.

        Returns how many leading tokens are already cached, or None when there
        is not enough memory to prefill the prompt (the caller should retry later).
        """
        entry, n_cached = None, 0
        if prefix_len > 0:
            key = prefix_key(tokens[:prefix_len])
            entry = self.prefixes.get(key)
            if entry is not None and entry.tokens != tuple(tokens[:prefix_len]):
                entry = None  # hash collision
            if entry is not None:
                # Always leave the last token to compute: its output is the first prediction.
                n_cached = min(prefix_len, len(tokens) - 1)

        shared = entry.blocks[: self._blocks_for(n_cached)] if entry else []
        # Fully shared blocks cost nothing; a shared partial tail block will be copied on write.
        need = self._blocks_for(len(tokens)) - n_cached // self.block_size
        # With nothing running, admit unconditionally: the request fits the pool
        # (checked at submit) and `reserve` evicts prefixes as needed. Otherwise
        # keep one growth block per running sequence so decode does not
        # immediately preempt what was just admitted.
        if self.tables:
            headroom = len(self.tables) + 1
            if need + headroom > self.allocator.num_free + self._reclaimable(keep=entry):
                return None

        if prefix_len > 0:
            self.counters["prefix_hits" if entry else "prefix_misses"] += 1
        if entry:
            self.prefixes.move_to_end(key)
        for block in shared:
            self.allocator.incref(block)
        self.tables[seq_id] = list(shared)
        self._len[seq_id] = n_cached
        return n_cached

    def reserve(self, seq_id: int, past_len: int, new_total: int) -> None:
        """Make tokens [past_len, new_total) writable: copy shared blocks, append new ones.

        Raises OutOfBlocks if the pool is exhausted; blocks obtained before the
        failure stay in the table and are released by `free`.
        """
        table = self.tables[seq_id]
        bs = self.block_size
        # Copy-on-write: a block someone else also references must not be written in place.
        for i in range(past_len // bs, min(len(table), self._blocks_for(new_total))):
            old = table[i]
            if self.allocator.refcount[old] > 1:
                new = self._alloc()
                self.k[:, new] = self.k[:, old]
                self.v[:, new] = self.v[:, old]
                self.allocator.decref(old)
                table[i] = new
                self.counters["cow_copies"] += 1
        while len(table) * bs < new_total:
            table.append(self._alloc())
        self._len[seq_id] = new_total

    def free(self, seq_id: int) -> None:
        for block in self.tables.pop(seq_id):
            self.allocator.decref(block)
        del self._len[seq_id]

    def register_prefix(self, seq_id: int, prefix_tokens: list[int]) -> None:
        """Pin the blocks holding this sequence's first len(prefix_tokens) tokens for reuse."""
        key = prefix_key(prefix_tokens)
        if key in self.prefixes:
            self.prefixes.move_to_end(key)
            return
        blocks = self.tables[seq_id][: self._blocks_for(len(prefix_tokens))]
        for block in blocks:
            self.allocator.incref(block)  # the cache's own reference
        self.prefixes[key] = PrefixEntry(tuple(prefix_tokens), list(blocks))

    # -- model-facing ---------------------------------------------------------
    def view(self, seq_ids: list[int], past_lens: list[int], new_lens: list[int]) -> BatchView:
        view = BatchView(self, past_lens, new_lens)
        bs = self.block_size
        tables = [self.tables[s] for s in seq_ids]
        # Block table for reading the past, padded with block 0 (masked out by past_lens).
        n_read = self._blocks_for(view.P)
        view.block_table = torch.tensor([(t[:n_read] + [0] * n_read)[:n_read] for t in tables], device=self.device)
        # Physical destination of every new token.
        dst_block, dst_off = [], []
        for table, past, n in zip(tables, past_lens, new_lens):
            for pos in range(past, past + n):
                dst_block.append(table[pos // bs])
                dst_off.append(pos % bs)
        view.dst_block = torch.tensor(dst_block, device=self.device)
        view.dst_off = torch.tensor(dst_off, device=self.device)
        return view

    def _read(self, layer, view):
        # A real paged-attention kernel indexes blocks inside the attention op.
        # In plain PyTorch the equivalent is a gather through the block table:
        # (B, n_blocks) -> (B, n_blocks, H, block_size, D) -> (B, H, P, D).
        def gather(pool):
            x = pool[layer][view.block_table]
            B, nb, H, bs, D = x.shape
            return x.permute(0, 2, 1, 3, 4).reshape(B, H, nb * bs, D)[:, :, : view.P]

        return gather(self.k), gather(self.v)

    def _write(self, layer, view, k, v):
        self.k[layer][view.dst_block, :, view.dst_off] = k
        self.v[layer][view.dst_block, :, view.dst_off] = v

    def stats(self) -> dict:
        alloc = self.allocator
        in_use = alloc.num_blocks - alloc.num_free
        used_tokens = sum(self._len.values())
        block_bytes = self.block_size * self.bytes_per_token
        return {
            "backend": "paged",
            "block_size": self.block_size,
            "num_blocks": alloc.num_blocks,
            "free_blocks": alloc.num_free,
            "blocks_in_use": in_use,
            "reserved_tokens": in_use * self.block_size,
            "used_tokens": used_tokens,
            "capacity_tokens": self.max_seq_tokens,
            "reserved_bytes": in_use * block_bytes,
            "used_bytes": used_tokens * self.bytes_per_token,
            "cached_prefixes": len(self.prefixes),
            **self.counters,
        }
