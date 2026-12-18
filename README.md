# kvinfer: LLM inference with a hand-managed KV cache

kvinfer is a small GPT-2 inference engine built from the attention layer up. It
has a manual KV cache, static and continuous batching, a paged KV cache with a
block allocator, prefix caching with copy-on-write, and a streaming HTTP server.

It is written in Python and PyTorch, serves GPT-2 small (124M parameters), and
runs on Apple MPS, CUDA, or CPU.

## Quick start

```bash
uv sync
uv run pytest                      # 26 tests
uv run kvinfer-server              # http://127.0.0.1:8000

curl -N localhost:8000/generate -H 'content-type: application/json' \
  -d '{"prompt": "The KV cache exists because", "max_new_tokens": 40}'

uv run python bench/run.py         # about 10 minutes on an M2 Pro
uv run python bench/plot.py
```

## Layout

| File | Milestone | Contents |
| --- | --- | --- |
| `src/kvinfer/model.py` | 1 | A GPT-2 forward pass that loads HuggingFace weights and delegates K/V storage to a cache. |
| `src/kvinfer/decode.py` | 1, 2, 3 | Greedy decoding: no cache, KV cache, static batching. |
| `src/kvinfer/kv_cache.py` | 2, 5, 6 | `ContiguousKVCache` (static allocation), `BlockAllocator`, and `PagedKVCache` with its prefix cache. |
| `src/kvinfer/engine.py` | 4 | The continuous batching scheduler: admission, chunked prefill, preemption. |
| `src/kvinfer/server.py` | 7 | FastAPI `/generate` with SSE streaming, plus `/stats` and `/health`. |
| `bench/` | 8 | Benchmarks and plots. |

## How it works

### The model owns no cache

HuggingFace's GPT-2 takes `past_key_values` as contiguous tensors, which rules
out paging. So `model.py` is a 150-line GPT-2 whose attention layer asks a
`BatchView` for two things per layer:

```python
past_k, past_v = kv.read(layer)   # (B, H, P, D): everything cached so far
kv.write(layer, k, v)             # store K/V of the tokens just processed
```

Each sequence in a batch has its own cached length (`past_lens`) and its own
count of new tokens (`new_lens`). One mask covers both: a query at position `i`
may attend to past slot `j` if `j < past_lens[b]`, and to new token `j` if
`j <= i`. The same forward pass therefore serves prefill (many new tokens),
decode (one new token), and a batch that mixes the two. A test holds its logits
within 2e-3 of HuggingFace's.

### KV cache size

For every token, the cache stores one key vector and one value vector per head
per layer:

```
bytes = 2 x layers x heads x head_dim x seq_len x batch x dtype_bytes
GPT-2 small, fp32:  2 x 12 x 12 x 64 x 4 = 73,728 bytes per token
                    x 1024 tokens       = 72 MiB per full-context sequence
```

### Static allocation and paging

`ContiguousKVCache` reserves `max_batch x max_seq_len` token slots up front. A
request that generates 10 tokens holds the same row as one that generates 1000.

`PagedKVCache` stores K/V in a pool shaped `(layers, num_blocks, heads,
block_size, head_dim)`. Each sequence has a block table, and token `t` lives in
block `table[t // block_size]` at offset `t % block_size`. A sequence takes
blocks from a free list as it grows and returns them when it finishes. Memory
therefore tracks live tokens to within one block per sequence, and a sequence's
blocks can sit anywhere in the pool.

Reading the past is a gather through the block table. vLLM performs this lookup
inside a custom attention kernel. Plain PyTorch has no such kernel, so each
step copies the blocks into a contiguous tensor. The bookkeeping matches
vLLM's; the copy is the cost of using stock operators.

### Continuous batching

Each call to `Engine.step()` runs one forward pass in four stages:

1. **Admit.** Take waiting requests in arrival order while a batch slot is free
   and the pool can hold the prompt plus one growth block per running sequence.
2. **Plan.** Each running sequence contributes its uncached tokens: one when
   decoding, up to `prefill_chunk` when prefilling. Each reserves cache space.
3. **Forward.** Run the padded batch and take the argmax at each sequence's
   last real token.
4. **Emit and retire.** A finished sequence frees its blocks at once, and the
   next step refills its slot.

When the pool runs dry mid-decode, the engine preempts the most recently
admitted sequence. It frees that sequence's blocks and returns it to the head
of the queue, where it later recomputes its prompt and the tokens generated so
far. Output is unchanged. A test forces preemption with a pool one third of the
size the workload needs.

### Prefix caching

A request can mark its first `prefix_len` tokens as shareable and name a
`prefix_scope` to share them within. Once those tokens are cached, the engine
registers `blake2b(scope, prefix tokens) -> block list`, and the cache takes
its own reference on each block. A later request with the same prefix and the
same scope starts with those blocks in its table and skips their prefill.

The scope keeps clients from observing each other. A cache hit shows up in a
response's `cached_prompt_tokens` and in its time to first token, so a cache
shared by everyone would let one client test whether another had sent a given
system prompt. The server therefore caches a `system_prompt` only for requests
that carry a `cache_scope`, and it shares the entry only among requests with
that same value. Clients that must not see each other's prefixes need scopes
the others cannot guess.

Reference counts make the sharing safe. Before a sequence writes into a block
with `refcount > 1`, `reserve` copies the block to a fresh one. Only the partly
filled last block of a prefix is ever copied this way, because full prefix
blocks are never written again. When the pool runs short, the allocator evicts
the least recently used prefix entries first.

## Results

I measured these on an Apple M2 Pro (MPS, fp32, torch 2.16). GPT-2 small is
tiny, so fixed per-operation overhead dominates each step. A larger model
should show the same shapes with wider gaps. Each benchmark ran once, and MPS
timings are noisy: the spikes in the first chart are noise.

### KV cache

Generating 400 tokens takes 10.8 s without the cache and 5.7 s with it.
Without the cache, each step reprocesses the whole sequence, and per-token cost
climbs to about 33 ms by token 400. With the cache, it holds near 16 ms.

![per-token latency](bench/results/kv_cache_latency.png)

### Throughput

All 48 requests are queued at once, with output lengths uniform between 8 and
96 tokens. Static batching leaves a slot idle until the longest sequence in its
group finishes; continuous batching refills it on the next step.

| Batch | Static | Continuous, contiguous | Continuous, paged |
| ---: | ---: | ---: | ---: |
| 1 | 82 | 83 | 74 |
| 4 | 192 | 234 | 238 |
| 8 | 275 | 392 | 383 |
| 16 | 492 | 527 | 656 |
| 32 | 765 | 812 | 864 |

Values are generated tokens per second. The gap narrows at batch 32 because 48
requests leave every system's final batch half empty.

![throughput](bench/results/throughput.png)

### Time to first token

Here 64 requests arrive as a Poisson process at batch size 8. Under static
batching, a new request waits for the running batch to drain. Under continuous
batching, it joins on the next step.

| Arrival rate | Static p50 / p95 | Continuous p50 / p95 |
| ---: | ---: | ---: |
| 1 req/s | 93 / 884 ms | 36 / 92 ms |
| 3 req/s | 392 / 1163 ms | 32 / 45 ms |
| 5 req/s | 717 / 1598 ms | 35 / 52 ms |

![ttft](bench/results/ttft.png)

At 5 req/s, median end-to-end latency is 1.61 s for static batching and 0.86 s
for continuous batching (`bench/results/latency.png`).

### Memory

This run sends the same kind of workload, 64 requests at batch 16, through both
caches. The contiguous cache gets its best case: rows sized to the longest
request in the workload. Rows sized for the full 1024-token context would
reserve 1.15 GB.

| Cache | Peak reserved | Peak live |
| --- | ---: | ---: |
| Contiguous | 124.9 MB | 69.5 MB |
| Paged (16-token blocks) | 77.6 MB | 69.5 MB |

![memory](bench/results/kv_memory.png)

### Prefix caching

Forty requests share a 339-token system prompt and run one at a time. Median
time to first token is 28 ms without the prefix cache and 19 ms with it. All 40
requests hit the cache, and each copied exactly one block on write. The gain is
small because GPT-2 prefills 339 tokens in a single cheap forward pass.

![prefix cache](bench/results/prefix_cache.png)

## Server

```
POST /generate   {"prompt": str, "system_prompt": str?, "cache_scope": str?,
                  "max_new_tokens": int = 64, "stream": bool = true}
GET  /stats      running and waiting counts, block usage, prefix hits, copy-on-write copies
                 (loopback clients only; others get 403)
GET  /health
```

A streaming response is a sequence of Server-Sent Events:

```
data: {"text": " the", "token_id": 262}
...
data: {"done": true, "finish_reason": "length", "usage": {...}, "ttft_ms": 31.2, "total_ms": 702.4}
data: [DONE]
```

One worker thread owns the engine. HTTP handlers post closures to its inbox,
and token callbacks return to the event loop through `call_soon_threadsafe`.
When a client disconnects, the server cancels its sequence and frees its
blocks. A streaming response notices at the next token, and a non-streaming
request polls the connection every 250 ms while it waits.

The server bounds the work a request can cause before the engine sees it. It
rejects a body over 512 KiB with 413 and a `prompt` or `system_prompt` over
32,768 characters with 422, and it tokenizes on a separate thread so that a
long prompt cannot stall other clients' streams.

Admission is bounded too. The server answers 429 with `Retry-After` once 64
requests are waiting for a batch slot (`--max-queue`), or when one client
address already has 8 unfinished requests (`--max-per-client`).

The server has no authentication, so it binds to loopback by default and
answers only requests whose `Host` header is `localhost`, `127.0.0.1`, `[::1]`,
or the `--host` address. Any other name gets 400, which stops a web page from
reaching the server through DNS rebinding. To serve other machines, pass
`--host 0.0.0.0` and one `--allowed-host NAME` for each name or address
clients use, and put the server behind something that authenticates them.

The server accepts `--device`, `--num-blocks`, `--block-size`, `--max-batch`,
`--prefill-chunk`, `--max-queue`, `--max-per-client`, `--host`, `--port`, and
`--allowed-host`.

## Limits

Decoding is greedy; the engine has no sampling. It omits speculative decoding,
swapping blocks to CPU memory, quantized K/V, and multi-GPU sharding.
Preemption recomputes a sequence's cache where a production engine could swap
it out and back.
