"""Benchmarks. Writes bench/results/results.json; render with bench/plot.py.

    uv run python bench/run.py                 # everything (~10 min on an M2 Pro)
    uv run python bench/run.py --only cache,prefix
    uv run python bench/run.py --quick         # small sizes, for checking the harness
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from transformers import GPT2TokenizerFast

from kvinfer.decode import generate_cached, generate_no_cache, generate_static_batch
from kvinfer.engine import Engine
from kvinfer.kv_cache import ContiguousKVCache, PagedKVCache
from kvinfer.model import GPT2, pick_device

RESULTS = Path(__file__).parent / "results" / "results.json"
BLOCK_SIZE = 16

PROMPTS = [
    "The history of computing began when",
    "In a small village by the sea,",
    "The most important thing to understand about distributed systems is that",
    "Recipe for a simple tomato soup:",
    "Scientists announced today that",
    "Dear team, I wanted to follow up on yesterday's meeting about the quarterly roadmap and",
    "Once upon a time",
    "The three laws of thermodynamics state that energy cannot be created or destroyed, that entropy",
    "Breaking news:",
    "To install the package, first make sure that your system has a recent compiler, then",
    "My favourite memory from childhood is the summer when we drove across the country and",
    "The GPU ran out of memory because",
]

SYSTEM_PROMPT = (
    "You are a careful assistant for an infrastructure team. Follow these rules. "
    + " ".join(
        f"Rule {i}: when asked about {topic}, answer precisely, state your assumptions, and cite the relevant runbook."
        for i, topic in enumerate(
            ["deployments", "rollbacks", "capacity planning", "incident response", "database migrations",
             "load balancing", "caching", "queue backpressure", "certificate rotation", "access control",
             "observability", "cost reporting", "on-call handoff", "disaster recovery"],
            start=1,
        )
    )
)
QUESTIONS = ["How do I roll back?", "Who approves a migration?", "What is our cache TTL?", "Explain backpressure.",
             "When do certificates rotate?", "How is cost reported?", "What happens in a failover?", "Define an SLO."]


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def make_workload(tok, n, lo, hi, seed=0):
    """n requests with cycling prompts and output lengths uniform in [lo, hi]."""
    rng = random.Random(seed)
    return [(tok(PROMPTS[i % len(PROMPTS)])["input_ids"], rng.randint(lo, hi)) for i in range(n)]


def poisson_arrivals(n, rate, seed=0):
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate)
    return out


def make_kv(model, backend, batch, workload):
    longest = max(len(p) + n for p, n in workload)
    if backend == "contiguous":
        # Best case for static allocation: rows sized to this workload's longest request.
        return ContiguousKVCache(model.cfg, batch, longest, device=model.device)
    return PagedKVCache(model.cfg, batch * (-(-longest // BLOCK_SIZE) + 1), BLOCK_SIZE, device=model.device)


# -- drivers: each returns per-request (ttft, latency) and total wall time ----


def drive_static(model, workload, arrivals, batch):
    t0 = time.perf_counter()
    ttft, latency = [None] * len(workload), [None] * len(workload)
    i = 0
    while i < len(workload):
        now = time.perf_counter() - t0
        if arrivals[i] > now:
            time.sleep(arrivals[i] - now)
            now = arrivals[i]
        group = [j for j in range(i, min(i + batch, len(workload))) if arrivals[j] <= now]
        counts = [0] * len(group)

        def on_token(b, _token):
            t = time.perf_counter() - t0
            j = group[b]
            counts[b] += 1
            if counts[b] == 1:
                ttft[j] = t - arrivals[j]
            latency[j] = t - arrivals[j]

        generate_static_batch(model, [workload[j][0] for j in group], [workload[j][1] for j in group], on_token)
        i = group[-1] + 1
    return ttft, latency, time.perf_counter() - t0


def drive_engine(engine, workload, arrivals, sample=None):
    t0 = time.perf_counter()
    seqs, i = [], 0
    while i < len(workload) or engine.has_work:
        now = time.perf_counter() - t0
        while i < len(workload) and arrivals[i] <= now:
            seq = engine.submit(*workload[i])
            seq.t_submit = t0 + arrivals[i]
            seqs.append(seq)
            i += 1
        if engine.has_work:
            engine.step()
            if sample is not None:
                sample.append(engine.kv.stats())
        else:
            time.sleep(max(0.0, arrivals[i] - (time.perf_counter() - t0)))
    wall = time.perf_counter() - t0
    return [s.t_first_token - s.t_submit for s in seqs], [s.t_finish - s.t_submit for s in seqs], wall


def run_system(model, system, workload, arrivals, batch, sample=None):
    if system == "static":
        return drive_static(model, workload, arrivals, batch)
    backend = "contiguous" if system == "continuous" else "paged"
    engine = Engine(model, make_kv(model, backend, batch, workload), max_batch=batch)
    return drive_engine(engine, workload, arrivals, sample)


# -- benchmarks ---------------------------------------------------------------


def bench_cache(model, tok, quick):
    """Per-token latency as the sequence grows, with and without the KV cache."""
    n = 60 if quick else 400
    prompt = tok(PROMPTS[0])["input_ids"]
    out = {"prompt_tokens": len(prompt)}
    for name, fn in (("no_cache", generate_no_cache), ("kv_cache", generate_cached)):
        fn(model, prompt, 4)  # warm up
        stamps = []
        t0 = time.perf_counter()
        fn(model, prompt, n, lambda _b, _t: stamps.append(time.perf_counter()))
        total = stamps[-1] - t0
        out[name] = {
            "per_token_ms": [(b - a) * 1000 for a, b in zip([t0, *stamps], stamps)],
            "total_s": total,
            "tokens_per_s": len(stamps) / total,
        }
        print(f"  {name:9s} {len(stamps)} tokens in {total:6.2f}s  ({out[name]['tokens_per_s']:.1f} tok/s)")
    return out


def bench_throughput(model, tok, quick):
    """Offline throughput: every request queued at t=0, mixed output lengths."""
    workload = make_workload(tok, 16 if quick else 48, 8, 96)
    batches = [1, 4] if quick else [1, 2, 4, 8, 16, 32]
    total = sum(n for _, n in workload)
    out = {"requests": len(workload), "total_tokens": total, "batch_sizes": batches, "systems": {}}
    zero = [0.0] * len(workload)
    run_system(model, "paged", workload[:4], zero[:4], 4)  # warm up
    for system in ("static", "continuous", "paged"):
        rates = []
        for batch in batches:
            _, _, wall = run_system(model, system, workload, zero, batch)
            rates.append(total / wall)
            print(f"  {system:10s} batch={batch:<2d} {rates[-1]:7.1f} tok/s")
        out["systems"][system] = rates
    return out


def bench_latency(model, tok, quick):
    """Poisson arrivals at several rates: time to first token and end-to-end latency."""
    batch = 8
    workload = make_workload(tok, 16 if quick else 64, 8, 96, seed=1)
    rates = [2.0] if quick else [1.0, 2.0, 3.0, 4.0, 5.0]
    out = {"batch": batch, "requests": len(workload), "rates": rates, "systems": {}}
    for system in ("static", "paged"):
        rows = []
        for rate in rates:
            ttft, lat, _ = run_system(model, system, workload, poisson_arrivals(len(workload), rate, seed=2), batch)
            rows.append({
                "ttft_p50_ms": pct(ttft, 0.5) * 1000, "ttft_p95_ms": pct(ttft, 0.95) * 1000,
                "latency_p50_ms": pct(lat, 0.5) * 1000, "latency_p95_ms": pct(lat, 0.95) * 1000,
            })
            print(f"  {system:7s} {rate:.0f} req/s  ttft p50 {rows[-1]['ttft_p50_ms']:7.0f} ms  "
                  f"p95 {rows[-1]['ttft_p95_ms']:7.0f} ms   latency p50 {rows[-1]['latency_p50_ms']:7.0f} ms")
        out["systems"][system] = rows
    return out


def bench_prefix(model, tok, quick):
    """Time to first token for requests sharing a long system prompt."""
    system_ids = tok(SYSTEM_PROMPT)["input_ids"]
    reps = 2 if quick else 5
    out = {"system_prompt_tokens": len(system_ids)}
    for name, use_prefix in (("no_prefix_cache", False), ("prefix_cache", True)):
        kv = PagedKVCache(model.cfg, 256, BLOCK_SIZE, device=model.device)
        engine = Engine(model, kv)
        ttfts = []
        for i in range(reps * len(QUESTIONS) + 1):
            prompt = system_ids + tok(" " + QUESTIONS[i % len(QUESTIONS)])["input_ids"]
            seq = engine.submit(prompt, 8, prefix_len=len(system_ids) if use_prefix else 0)
            engine.run()
            ttfts.append((seq.t_first_token - seq.t_submit) * 1000)
        warm = ttfts[1:]  # the first request also pays one-off device warm-up
        out[name] = {"first_ms": ttfts[0], "ttft_p50_ms": statistics.median(warm), "ttft_p95_ms": pct(warm, 0.95),
                     "stats": kv.stats()}
        print(f"  {name:16s} ttft p50 {out[name]['ttft_p50_ms']:6.1f} ms  (first request {ttfts[0]:.1f} ms)")
    return out


def bench_memory(model, tok, quick):
    """KV memory held at every step of the same run, per backend."""
    batch = 4 if quick else 16
    workload = make_workload(tok, 16 if quick else 64, 8, 96, seed=3)
    zero = [0.0] * len(workload)
    out = {"batch": batch, "requests": len(workload), "bytes_per_token": model.cfg.kv_bytes_per_token()}
    for system in ("continuous", "paged"):
        samples = []
        run_system(model, system, workload, zero, batch, samples)
        out[system] = {
            "reserved_mb": [s["reserved_bytes"] / 2**20 for s in samples],
            "used_mb": [s["used_bytes"] / 2**20 for s in samples],
        }
        peak, used = max(out[system]["reserved_mb"]), max(out[system]["used_mb"])
        print(f"  {system:10s} peak reserved {peak:6.1f} MB, peak live {used:6.1f} MB")
    return out


BENCHES = {"cache": bench_cache, "throughput": bench_throughput, "latency": bench_latency,
           "prefix": bench_prefix, "memory": bench_memory}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=None)
    p.add_argument("--only", default=",".join(BENCHES), help="comma-separated: " + ", ".join(BENCHES))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS)
    args = p.parse_args()

    device = pick_device(args.device)
    model = GPT2.from_pretrained("gpt2", device=device)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    results["meta"] = {"device": str(device), "torch": torch.__version__, "model": "gpt2", "quick": args.quick,
                       "block_size": BLOCK_SIZE}
    for name in args.only.split(","):
        print(f"[{name}] on {device}")
        results[name] = BENCHES[name](model, tok, args.quick)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
