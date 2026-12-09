"""Greedy decode loops for milestones 1-3: no cache, KV cache, static batching.

Each returns only the newly generated token ids. `on_token(seq_index, token)`
fires as each token is produced, which the benchmarks use for timing.
"""

from __future__ import annotations

from typing import Callable

import torch

from .kv_cache import ContiguousKVCache
from .model import GPT2

OnToken = Callable[[int, int], None]


def generate_no_cache(model: GPT2, prompt: list[int], max_new_tokens: int, on_token: OnToken | None = None):
    """Milestone 1: re-run the whole sequence for every new token.

    Step n pushes n tokens through every layer, so generating N tokens costs
    O(N^2) token-passes (and O(N^3) attention work).
    """
    tokens = list(prompt)
    for _ in range(max_new_tokens):
        ids = torch.tensor([tokens], device=model.device)
        token = int(model.next_token_logits(ids).argmax(-1))
        tokens.append(token)
        if on_token:
            on_token(0, token)
        if token == model.cfg.eos_token_id:
            break
    return tokens[len(prompt) :]


def generate_cached(model: GPT2, prompt: list[int], max_new_tokens: int, on_token: OnToken | None = None):
    """Milestone 2: prefill the prompt once, then feed one token per step.

    Each step computes Q/K/V for a single token and attends over cached K/V.
    """
    return generate_static_batch(model, [prompt], max_new_tokens, on_token)[0]


def generate_static_batch(
    model: GPT2,
    prompts: list[list[int]],
    max_new_tokens: int | list[int],
    on_token: OnToken | None = None,
):
    """Milestone 3: decode a fixed batch together until every sequence is done.

    Prompts are right-padded for the prefill pass; per-sequence lengths keep
    padding out of the cache and out of attention. The batch never changes
    shape, so a sequence that finishes early keeps occupying its row (and its
    share of every forward pass) until the slowest one is done.
    """
    B = len(prompts)
    limits = [max_new_tokens] * B if isinstance(max_new_tokens, int) else list(max_new_tokens)
    eos = model.cfg.eos_token_id
    max_len = max(len(p) + n for p, n in zip(prompts, limits))
    cache = ContiguousKVCache(model.cfg, B, max_len, device=model.device)
    seq_ids = list(range(B))
    for s, prompt in zip(seq_ids, prompts):
        cache.admit(s, prompt)

    outputs: list[list[int]] = [[] for _ in range(B)]
    done = [n <= 0 for n in limits]
    lens = [0] * B  # tokens cached per sequence
    width = max(len(p) for p in prompts)
    step_input = [p + [eos] * (width - len(p)) for p in prompts]
    new_lens = [len(p) for p in prompts]

    while not all(done):
        view = cache.view(seq_ids, lens, new_lens)
        logits = model.next_token_logits(torch.tensor(step_input, device=model.device), view)
        next_tokens = logits.argmax(-1).tolist()
        for b, token in enumerate(next_tokens):
            if done[b]:
                # Dead weight: the row is still computed, but its length is frozen,
                # so next step it rewrites the same cache slot and its output is dropped.
                continue
            lens[b] += new_lens[b]
            outputs[b].append(token)
            if on_token:
                on_token(b, token)
            done[b] = token == eos or len(outputs[b]) >= limits[b]
        step_input = [[token] for token in next_tokens]
        new_lens = [1] * B
    return outputs
