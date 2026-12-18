import pytest
import torch

from kvinfer.decode import generate_no_cache
from kvinfer.engine import Engine, QueueFull
from kvinfer.kv_cache import BlockAllocator, ContiguousKVCache, OutOfBlocks, PagedKVCache

LIMITS = [20, 3, 11, 1, 7, 15]


def make_kv(tiny, backend, **kw):
    if backend == "contiguous":
        return ContiguousKVCache(tiny.cfg, kw.get("max_batch", 3), 64)
    return PagedKVCache(tiny.cfg, num_blocks=kw.get("num_blocks", 64), block_size=kw.get("block_size", 4))


def reference(tiny, prompts, limits=LIMITS):
    return [generate_no_cache(tiny, p, n) for p, n in zip(prompts, limits)]


@pytest.mark.parametrize("backend", ["contiguous", "paged"])
@pytest.mark.parametrize("prefill_chunk", [None, 4])
def test_continuous_batching_matches_single(tiny, prompts, backend, prefill_chunk):
    """6 requests through 3 batch slots: outputs equal one-at-a-time decoding."""
    engine = Engine(tiny, make_kv(tiny, backend), max_batch=3, prefill_chunk=prefill_chunk)
    seqs = [engine.submit(p, n) for p, n in zip(prompts, LIMITS)]
    engine.run()
    assert [s.output for s in seqs] == reference(tiny, prompts)
    assert all(s.finish_reason == "length" for s in seqs)


def test_requests_join_mid_flight(tiny, prompts):
    engine = Engine(tiny, make_kv(tiny, "paged"), max_batch=4)
    seqs = []
    for p, n in zip(prompts, LIMITS):
        seqs.append(engine.submit(p, n))
        engine.step()
        engine.step()
    engine.run()
    assert [s.output for s in seqs] == reference(tiny, prompts)


def test_finished_sequences_free_their_slot_immediately(tiny, prompts):
    engine = Engine(tiny, make_kv(tiny, "paged"), max_batch=2)
    short = engine.submit(prompts[0], 1)
    long = engine.submit(prompts[1], 10)
    queued = engine.submit(prompts[2], 5)
    engine.step()
    assert short.finished and not long.finished
    engine.step()
    assert queued in engine.running and long in engine.running


def test_all_blocks_returned(tiny, prompts):
    kv = make_kv(tiny, "paged")
    engine = Engine(tiny, kv, max_batch=3)
    for p, n in zip(prompts, LIMITS):
        engine.submit(p, n)
    engine.run()
    assert kv.allocator.num_free == kv.allocator.num_blocks
    assert not kv.tables


def test_paged_blocks_are_not_contiguous(tiny, prompts):
    """Interleaved growth scatters each sequence's blocks across the pool."""
    kv = make_kv(tiny, "paged")
    engine = Engine(tiny, kv, max_batch=2)
    a = engine.submit(prompts[0], 20)
    b = engine.submit(prompts[4], 20)
    for _ in range(12):
        engine.step()
    table = kv.tables[a.id]
    assert any(nxt != cur + 1 for cur, nxt in zip(table, table[1:]))
    engine.run()
    assert [a.output, b.output] == reference(tiny, [prompts[0], prompts[4]], [20, 20])


def test_preemption_recomputes_and_still_matches(tiny, prompts):
    """A pool too small for everyone forces preemption; outputs must not change."""
    kv = PagedKVCache(tiny.cfg, num_blocks=16, block_size=4)
    engine = Engine(tiny, kv, max_batch=6)
    seqs = [engine.submit(p, n) for p, n in zip(prompts, LIMITS)]
    engine.run()
    assert [s.output for s in seqs] == reference(tiny, prompts)
    assert sum(s.preemptions for s in seqs) > 0
    assert kv.allocator.num_free == 16


def test_cancel_frees_memory(tiny, prompts):
    kv = make_kv(tiny, "paged")
    engine = Engine(tiny, kv, max_batch=2)
    a = engine.submit(prompts[1], 30)
    b = engine.submit(prompts[3], 30)
    c = engine.submit(prompts[0], 5)
    engine.step()
    engine.cancel(a)
    engine.cancel(c)
    engine.run()
    assert a.finish_reason == "cancelled" and c.finish_reason == "cancelled"
    assert b.output == generate_no_cache(tiny, prompts[3], 30)
    assert kv.allocator.num_free == kv.allocator.num_blocks


def test_submit_rejects_impossible_requests(tiny):
    engine = Engine(tiny, PagedKVCache(tiny.cfg, num_blocks=4, block_size=4))
    with pytest.raises(ValueError):
        engine.submit([], 5)
    with pytest.raises(ValueError):
        engine.submit([1] * 200, 5)
    with pytest.raises(ValueError):
        engine.submit([1] * 10, 20)


def test_submit_rejects_when_queue_is_full(tiny, prompts):
    kv = PagedKVCache(tiny.cfg, num_blocks=64, block_size=4)
    engine = Engine(tiny, kv, max_batch=1, max_waiting=2)
    first, second = engine.submit(prompts[0], 4), engine.submit(prompts[1], 4)
    with pytest.raises(QueueFull):
        engine.submit(prompts[2], 4)
    engine.step()
    third = engine.submit(prompts[2], 4)
    engine.run()
    assert [s.finish_reason for s in (first, second, third)] == ["length"] * 3


def test_stops_on_eos(tiny, prompts):
    out = generate_no_cache(tiny, prompts[0], 20)
    eos_model = type(tiny)(type(tiny.cfg)(**{**tiny.cfg.__dict__, "eos_token_id": out[4]}))
    eos_model.load_state_dict(tiny.state_dict())
    engine = Engine(eos_model.eval(), make_kv(tiny, "paged"))
    seq = engine.submit(prompts[0], 20)
    engine.run()
    stop = out.index(out[4])
    assert seq.output == out[: stop + 1] and seq.finish_reason == "eos"


def test_allocator_refcounts():
    alloc = BlockAllocator(2)
    a, b = alloc.alloc(), alloc.alloc()
    with pytest.raises(OutOfBlocks):
        alloc.alloc()
    alloc.incref(a)
    alloc.decref(a)
    assert alloc.num_free == 0
    alloc.decref(a)
    assert alloc.num_free == 1 and alloc.alloc() == a
    alloc.decref(b)
    with pytest.raises(AssertionError):
        alloc.decref(b)


def shared_prefix_requests(n_prefix=10):
    g = torch.Generator().manual_seed(3)
    prefix = torch.randint(0, 100, (n_prefix,), generator=g).tolist()
    tails = [torch.randint(0, 100, (n,), generator=g).tolist() for n in (3, 8, 1)]
    return prefix, [prefix + t for t in tails]


@pytest.mark.parametrize("n_prefix", [10, 12])
def test_prefix_cache_shares_blocks_and_matches(tiny, n_prefix):
    prefix, reqs = shared_prefix_requests(n_prefix)
    kv = PagedKVCache(tiny.cfg, num_blocks=64, block_size=4)
    engine = Engine(tiny, kv, max_batch=4)

    first = engine.submit(reqs[0], 12, prefix_len=n_prefix)
    engine.run()
    assert first.prefix_hit_tokens == 0 and len(kv.prefixes) == 1
    pinned = kv.allocator.num_blocks - kv.allocator.num_free
    assert pinned == -(-n_prefix // 4)

    rest = [engine.submit(r, 12, prefix_len=n_prefix) for r in reqs[1:]]
    engine.step()
    entry = next(iter(kv.prefixes.values()))
    full = n_prefix // 4
    for seq in rest:
        assert seq.prefix_hit_tokens == n_prefix
        assert kv.tables[seq.id][:full] == entry.blocks[:full]
    engine.run()

    assert [s.output for s in [first, *rest]] == [generate_no_cache(tiny, r, 12) for r in reqs]
    assert kv.counters["prefix_hits"] == 2 and kv.counters["prefix_misses"] == 1
    assert (kv.counters["cow_copies"] > 0) == (n_prefix % 4 != 0)
    assert kv.allocator.num_blocks - kv.allocator.num_free == pinned


def test_prefix_cache_is_partitioned_by_scope(tiny):
    prefix, reqs = shared_prefix_requests(12)
    kv = PagedKVCache(tiny.cfg, num_blocks=64, block_size=4)
    engine = Engine(tiny, kv)
    hits = []
    for scope in ("a", "b", "a", "", ""):
        seq = engine.submit(reqs[0], 6, prefix_len=12, prefix_scope=scope)
        engine.run()
        assert seq.output == generate_no_cache(tiny, reqs[0], 6)
        hits.append(seq.prefix_hit_tokens)
    assert hits == [0, 0, 12, 0, 12]
    assert sorted(e.scope for e in kv.prefixes.values()) == ["", "a", "b"]


def test_prefix_equal_to_whole_prompt(tiny):
    prefix, _ = shared_prefix_requests()
    kv = PagedKVCache(tiny.cfg, num_blocks=64, block_size=4)
    engine = Engine(tiny, kv)
    outs = []
    for _ in range(2):
        seq = engine.submit(prefix, 8, prefix_len=len(prefix))
        engine.run()
        outs.append(seq.output)
    assert outs[0] == outs[1] == generate_no_cache(tiny, prefix, 8)
    assert seq.prefix_hit_tokens == len(prefix) - 1


def test_prefix_entries_evicted_lru_under_pressure(tiny):
    kv = PagedKVCache(tiny.cfg, num_blocks=8, block_size=4)
    engine = Engine(tiny, kv)
    g = torch.Generator().manual_seed(4)
    used = []
    for _ in range(4):
        prompt = torch.randint(0, 100, (10,), generator=g).tolist()
        seq = engine.submit(prompt, 6, prefix_len=8)
        engine.run()
        assert seq.output == generate_no_cache(tiny, prompt, 6)
        used.append(prompt)
    assert kv.counters["prefix_evictions"] > 0
    newest = engine.submit(used[-1], 2, prefix_len=8)
    engine.run()
    assert newest.prefix_hit_tokens == 8
