"""Continuous (iteration-level) batching scheduler.

Every call to `Engine.step()` is one forward pass over whatever is running
right now. Between steps the batch is free to change: finished sequences
leave and release their KV memory, and waiting requests are admitted into
the space. A sequence in prefill contributes a chunk of prompt tokens to the
pass; a sequence in decode contributes exactly one token. Both kinds share
the same batch.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import torch

from .kv_cache import OutOfBlocks
from .model import GPT2


class QueueFull(RuntimeError):
    pass


@dataclass(eq=False)
class Sequence:
    id: int
    tokens: list[int]
    prompt_len: int
    max_new_tokens: int
    prefix_len: int = 0
    prefix_scope: str = ""
    on_token: Callable[[Sequence, int], None] | None = None
    on_finish: Callable[[Sequence], None] | None = None

    cached_len: int = 0
    prefix_registered: bool = False
    prefix_hit_tokens: int = 0
    preemptions: int = 0
    finish_reason: str | None = None
    t_submit: float = field(default_factory=time.perf_counter)
    t_first_token: float | None = None
    t_finish: float | None = None

    @property
    def output(self) -> list[int]:
        return self.tokens[self.prompt_len :]

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None


class Engine:
    def __init__(
        self,
        model: GPT2,
        kv,
        max_batch: int = 8,
        prefill_chunk: int | None = None,
        max_waiting: int | None = None,
    ):
        """
        kv:            ContiguousKVCache or PagedKVCache.
        max_batch:     most sequences in one forward pass.
        max_waiting:   most requests queued for admission; `submit` raises
                       QueueFull beyond it. None leaves the queue unbounded.
        prefill_chunk: most prompt tokens one sequence may prefill per step. None
                       prefills a prompt in one pass; a small value keeps a long
                       prompt from stalling everyone else's next token.
        """
        self.model = model
        self.kv = kv
        self.max_batch = max_batch
        self.prefill_chunk = prefill_chunk
        self.max_waiting = max_waiting
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self._next_id = 0
        self.steps = 0

    def submit(
        self,
        prompt: list[int],
        max_new_tokens: int,
        prefix_len: int = 0,
        on_token: Callable[[Sequence, int], None] | None = None,
        on_finish: Callable[[Sequence], None] | None = None,
        prefix_scope: str = "",
    ) -> Sequence:
        n_ctx = self.model.cfg.n_positions
        if not prompt:
            raise ValueError("prompt is empty")
        if len(prompt) >= n_ctx:
            raise ValueError(f"prompt has {len(prompt)} tokens; the model context is {n_ctx}")
        max_new_tokens = min(max_new_tokens, n_ctx - len(prompt))
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if len(prompt) + max_new_tokens - 1 > self.kv.max_seq_tokens:
            raise ValueError("request can never fit in the KV cache")
        if self.max_waiting is not None and len(self.waiting) >= self.max_waiting:
            raise QueueFull(f"{len(self.waiting)} requests are already waiting")
        seq = Sequence(
            id=self._next_id,
            tokens=list(prompt),
            prompt_len=len(prompt),
            max_new_tokens=max_new_tokens,
            prefix_len=min(prefix_len, len(prompt)),
            prefix_scope=prefix_scope,
            on_token=on_token,
            on_finish=on_finish,
        )
        self._next_id += 1
        self.waiting.append(seq)
        return seq

    def cancel(self, seq: Sequence, reason: str = "cancelled") -> None:
        if seq.finished:
            return
        if seq in self.running:
            self.running.remove(seq)
            self.kv.free(seq.id)
        else:
            self.waiting.remove(seq)
        self._finish(seq, reason)

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def run(self) -> None:
        while self.has_work:
            self.step()

    def step(self) -> list[tuple[Sequence, int]]:
        """Admit, run one forward pass, emit one token per caught-up sequence."""
        self._admit()
        batch = self._plan()
        if not batch:
            return []

        seqs = [seq for seq, _ in batch]
        new_lens = [n for _, n in batch]
        width = max(new_lens)
        pad = self.model.cfg.eos_token_id
        input_ids = [
            seq.tokens[seq.cached_len : seq.cached_len + n] + [pad] * (width - n) for seq, n in batch
        ]
        view = self.kv.view([s.id for s in seqs], [s.cached_len for s in seqs], new_lens)
        logits = self.model.next_token_logits(torch.tensor(input_ids, device=self.model.device), view)
        next_tokens = logits.argmax(-1).tolist()
        now = time.perf_counter()
        self.steps += 1

        emitted = []
        for seq, n, token in zip(seqs, new_lens, next_tokens):
            seq.cached_len += n
            if seq.prefix_len and not seq.prefix_registered and seq.cached_len >= seq.prefix_len:
                self.kv.register_prefix(seq.id, seq.tokens[: seq.prefix_len], seq.prefix_scope)
                seq.prefix_registered = True
            if seq.cached_len < len(seq.tokens):
                continue
            seq.tokens.append(token)
            seq.t_first_token = seq.t_first_token or now
            emitted.append((seq, token))
            if seq.on_token:
                seq.on_token(seq, token)
            if token == self.model.cfg.eos_token_id:
                self._retire(seq, "eos")
            elif len(seq.output) >= seq.max_new_tokens:
                self._retire(seq, "length")
        return emitted

    def _admit(self) -> None:
        """First come, first served, while there is a batch slot and KV memory."""
        while self.waiting and len(self.running) < self.max_batch:
            seq = self.waiting[0]
            cached = self.kv.admit(seq.id, seq.tokens, seq.prefix_len, seq.prefix_scope)
            if cached is None:
                break
            self.waiting.popleft()
            seq.cached_len = cached
            seq.prefix_hit_tokens = max(seq.prefix_hit_tokens, cached)
            self.running.append(seq)

    def _plan(self) -> list[tuple[Sequence, int]]:
        """Decide how many tokens each running sequence feeds, and secure memory for them.

        If the cache runs out, the most recently admitted sequence is preempted:
        its blocks are freed and it goes back to the head of the queue to be
        recomputed later (vLLM's recompute-style preemption).
        """
        batch = []
        i = 0
        while i < len(self.running):
            seq = self.running[i]
            n = len(seq.tokens) - seq.cached_len
            if self.prefill_chunk:
                n = min(n, self.prefill_chunk)
            try:
                self.kv.reserve(seq.id, seq.cached_len, seq.cached_len + n)
            except OutOfBlocks:
                victim = self.running.pop()
                self._preempt(victim)
                if victim is seq:
                    break
                continue
            batch.append((seq, n))
            i += 1
        return batch

    def _preempt(self, seq: Sequence) -> None:
        self.kv.free(seq.id)
        seq.cached_len = 0
        seq.prefix_registered = False
        seq.preemptions += 1
        self.waiting.appendleft(seq)

    def _retire(self, seq: Sequence, reason: str) -> None:
        self.running.remove(seq)
        self.kv.free(seq.id)
        self._finish(seq, reason)

    def _finish(self, seq: Sequence, reason: str) -> None:
        seq.finish_reason = reason
        seq.t_finish = time.perf_counter()
        if seq.on_finish:
            seq.on_finish(seq)
