# kvinfer: LLM inference with a hand-managed KV cache

A small GPT-2 inference engine built from the attention layer up: a manual KV
cache, static and continuous batching, a paged KV cache with a block allocator,
prefix caching with copy-on-write, and a streaming HTTP server.

Python + PyTorch, GPT-2 small (124M). Runs on Apple MPS, CUDA, or CPU.

## Quick start

```bash
uv sync
uv run pytest                      # 26 tests
uv run kvinfer-server              # http://127.0.0.1:8000

curl -N localhost:8000/generate -H 'content-type: application/json' \
  -d '{"prompt": "The KV cache exists because", "max_new_tokens": 40}'

uv run python bench/run.py         # ~10 min on an M2 Pro
uv run python bench/plot.py
```

## Layout

| File | Milestone | What it does |
| --- | --- | --- |
| `src/kvinfer/model.py` | 1 | GPT-2 forward pass written by hand, loading HuggingFace weights. K/V storage is delegated to a cache. |
| `src/kvinfer/decode.py` | 1, 2, 3 | Greedy decode: no cache, KV cache, static batching. |
| `src/kvinfer/kv_cache.py` | 2, 5, 6 | `ContiguousKVCache` (static allocation), `BlockAllocator`, `PagedKVCache` with prefix cache. |
| `src/kvinfer/engine.py` | 4 | Continuous batching scheduler: admission, chunked prefill, preemption. |
| `src/kvinfer/server.py` | 7 | FastAPI `/generate` with SSE streaming, `/stats`, `/health`. |
| `bench/` | 8 | Benchmarks and plots. |

## How it works

### The model owns no cache

HuggingFace's GPT-2 expects `past_key_values` as contiguous tensors, which rules
out real paging. So `model.py` is a ~150-line GPT-2 whose attention layer asks
a `BatchView` for two things per layer:

```python
past_k, past_v = kv.read(layer)   # (B, H, P, D): everything cached so far
kv.write(layer, k, v)             # store K/V of the tokens just processed
```

Every sequence in a batch has its own cached length (`past_lens`) and its own
number of new tokens (`new_lens`). One mask handles both: a query may attend to
past slot `j` if `j < past_lens[b]`, and to new token `j` if `j <= i`. That one
forward signature serves prefill (many new tokens), decode (one new token), and
a mix of both in the same batch. A test checks the logits against HuggingFace to
2e-3.

### KV cache size

Per token, the cache stores one key and one value vector per head per layer:

```
bytes = 2 x layers x heads x head_dim x seq_len x batch x dtype_bytes
GPT-2 small, fp32:  2 x 12 x 12 x 64 x 4 = 73,728 bytes per token
                    x 1024 tokens       = 72 MiB per full-context sequence
```

### Static allocation vs paging

`ContiguousKVCache` reserves `max_batch x max_seq_len` token slots up front. A
request that generates 10 tokens holds the same row as one that generates 1000.

`PagedKVCache` stores K/V in a pool shaped `(layers, num_blocks, heads,
block_size, head_dim)`. Each sequence has a block table; token `t` lives in
block `table[t // block_size]` at offset `t % block_size`. Blocks come from a
free list as the sequence grows and go back when it finishes, so memory tracks
live tokens to within one block per sequence, and a sequence's blocks need not
be adjacent.

Reading the past is a gather through the block table. vLLM does this inside a
custom attention kernel; in plain PyTorch the gather copies the blocks into a
contiguous tensor each step. The bookkeeping is the same, the copy is the price
of not writing a kernel.

### Continuous batching

`Engine.step()` is one forward pass:

1. **Admit** waiting requests, first come first served, while there is a batch
   slot and enough KV memory for the prompt plus one growth block per running
   sequence.
2. **Plan**: each running sequence contributes its uncached tokens (one when
   decoding, up to `prefill_chunk` when prefilling) and reserves cache space.
3. **Forward** the padded batch, take the argmax at each sequence's last real
   token.
4. **Emit and retire**: finished sequences free their blocks immediately; the
   slot is refilled on the next step.

If the pool runs dry mid-decode, the most recently admitted sequence is
preempted: its blocks are freed and it returns to the head of the queue to be
recomputed (prompt plus tokens generated so far). Output is unchanged; a test
forces this with a pool a third of the needed size.

### Prefix caching

A request can mark its first `prefix_len` tokens as shareable (the server does
this for `system_prompt`). Once those tokens are cached, the engine registers
`blake2b(prefix tokens) -> block list`, and the cache takes its own reference
on each block. A later request with the same prefix starts with those blocks in
its table and skips prefill for them.

Blocks are reference counted. Before a sequence writes into a block with
`refcount > 1` (the partly filled last block of a shared prefix), `reserve`
copies it to a fresh block: copy-on-write. Full prefix blocks are never written
again, so they are shared without copying. Under memory pressure the allocator
evicts prefix entries least recently used first.

## Results

Measured on an Apple M2 Pro (MPS, fp32, torch 2.16). GPT-2 small is tiny, so
each step is dominated by fixed per-op overhead rather than arithmetic. Expect
the same shapes but larger gaps on a bigger model. Runs are single-shot and MPS
timings are noisy (visible as spikes in the first chart).

**KV cache.** Generating 400 tokens: 10.8 s without the cache, 5.7 s with it.
Without the cache each step reprocesses the whole sequence, so per-token cost
climbs to ~33 ms by token 400; with it, per-token cost stays near 16 ms.

![per-token latency](bench/results/kv_cache_latency.png)

**Throughput.** 48 requests queued at once, output lengths uniform in 8–96
tokens. Continuous batching refills slots that static batching leaves idle
until the longest sequence in the group finishes.

| Batch | Static | Continuous, contiguous | Continuous, paged |
| ---: | ---: | ---: | ---: |
| 1 | 82 | 83 | 74 |
| 4 | 192 | 234 | 238 |
| 8 | 275 | 392 | 383 |
| 16 | 492 | 527 | 656 |
| 32 | 765 | 812 | 864 |

Tokens per second. At batch 32 only 48 requests means the last batch is half
empty for every system, which narrows the gap.

![throughput](bench/results/throughput.png)

**Time to first token.** 64 requests, Poisson arrivals, batch 8. With static
batching a new request waits for the running batch to drain. With continuous
batching it joins on the next step.

| Arrival rate | Static p50 / p95 | Continuous p50 / p95 |
| ---: | ---: | ---: |
| 1 req/s | 93 / 884 ms | 36 / 92 ms |
| 3 req/s | 392 / 1163 ms | 32 / 45 ms |
| 5 req/s | 717 / 1598 ms | 35 / 52 ms |

![ttft](bench/results/ttft.png)

End-to-end latency at 5 req/s: median 1.61 s static, 0.86 s continuous
(`bench/results/latency.png`).

**Memory.** Same 64-request run at batch 16. The contiguous cache is sized to
this workload's longest request, its best case; sizing rows for the full
1024-token context would reserve 1.15 GB.

| | Peak reserved | Peak live |
| --- | ---: | ---: |
| Contiguous | 124.9 MB | 69.5 MB |
| Paged (16-token blocks) | 77.6 MB | 69.5 MB |

![memory](bench/results/kv_memory.png)

**Prefix caching.** 40 requests sharing a 339-token system prompt, one at a
time: median TTFT 28 ms without the prefix cache, 19 ms with it. All 40 hit the
cache and each made exactly one copy-on-write block copy. The gain is modest
here because a 339-token GPT-2 prefill is itself only one cheap forward pass.

![prefix cache](bench/results/prefix_cache.png)

## Server

```
POST /generate   {"prompt": str, "system_prompt": str?, "max_new_tokens": int = 64, "stream": bool = true}
GET  /stats      running/waiting counts, block usage, prefix hits, COW copies
GET  /health
```

Streaming responses are Server-Sent Events:

```
data: {"text": " the", "token_id": 262}
...
data: {"done": true, "finish_reason": "length", "usage": {...}, "ttft_ms": 31.2, "total_ms": 702.4}
data: [DONE]
```

One worker thread owns the engine. Handlers post closures to its inbox and
token callbacks hop back to the event loop with `call_soon_threadsafe`. A client
that disconnects mid-stream has its sequence cancelled and its blocks freed.

Options: `--device`, `--num-blocks`, `--block-size`, `--max-batch`,
`--prefill-chunk`, `--host`, `--port`.

## Not implemented

Sampling (decoding is greedy), speculative decoding, swapping blocks to CPU,
quantized K/V, and multi-GPU sharding. Preemption recomputes rather than swaps.
