"""Render bench/results/results.json into PNG charts.

    uv run python bench/plot.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results"

# One colour per system, the same in every chart.
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"static": "#f47230", "continuous": "#00b894", "paged": "#257de0", "baseline": "#f47230", "kv": "#257de0"}
LABELS = {"static": "Static batching", "continuous": "Continuous, contiguous cache", "paged": "Continuous, paged cache"}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False, "figure.dpi": 160,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def finish(fig, ax, name, device):
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.set_ylim(bottom=0)
    fig.text(0.99, -0.02, f"GPT-2 small, {device}", ha="right", color=MUTED, fontsize=8)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", color=INK, fontsize=9)


def plot_cache(r, device):
    fig, ax = plt.subplots(figsize=(7, 4))
    window = 10
    for key, color, label in (("no_cache", COLORS["baseline"], "No cache"), ("kv_cache", COLORS["kv"], "KV cache")):
        ms = r[key]["per_token_ms"]
        smooth = [sum(ms[max(0, i - window + 1) : i + 1]) / len(ms[max(0, i - window + 1) : i + 1]) for i in range(len(ms))]
        ax.plot(range(1, len(ms) + 1), smooth, color=color, label=label)
        end_label(ax, len(ms), smooth[-1], f"{label}: {smooth[-1]:.0f} ms")
    ax.set_title("Per-token latency grows with sequence length only without the KV cache")
    ax.set_xlabel("Tokens generated")
    ax.set_ylabel("ms per token (10-token moving average)")
    ax.set_xlim(0, len(ms) * 1.22)
    ax.legend(loc="upper left")
    finish(fig, ax, "kv_cache_latency.png", device)


def plot_throughput(r, device):
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = r["batch_sizes"]
    ends = sorted(r["systems"], key=lambda s: r["systems"][s][-1])
    for system, rates in r["systems"].items():
        ax.plot(xs, rates, marker="o", color=COLORS[system], label=LABELS[system])
        end_label(ax, xs[-1], rates[-1], f"{rates[-1]:,.0f}", dy=(ends.index(system) - 1) * 9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.set_title("Throughput by batch size, mixed output lengths")
    ax.set_xlabel("Max batch size")
    ax.set_ylabel("Generated tokens per second")
    ax.set_xlim(xs[0] * 0.9, xs[-1] * 1.35)
    ax.legend(loc="upper left")
    finish(fig, ax, "throughput.png", device)


def plot_latency(r, device):
    for metric, title, name in (
        ("ttft", "Time to first token under Poisson arrivals", "ttft.png"),
        ("latency", "End-to-end request latency under Poisson arrivals", "latency.png"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        top = max(row[f"{metric}_p95_ms"] for rows in r["systems"].values() for row in rows) / 1000
        for system, rows in r["systems"].items():
            p50 = [row[f"{metric}_p50_ms"] / 1000 for row in rows]
            p95 = [row[f"{metric}_p95_ms"] / 1000 for row in rows]
            ax.plot(r["rates"], p50, marker="o", color=COLORS[system], label=f"{LABELS[system]}, median")
            ax.plot(r["rates"], p95, marker="o", color=COLORS[system], linestyle=(0, (2, 2)), label=f"{LABELS[system]}, p95")
            close = p95[-1] - p50[-1] < 0.06 * top  # nudge apart labels that would overlap
            end_label(ax, r["rates"][-1], p50[-1], f"{p50[-1]:.2f} s", dy=-5 if close else 0)
            end_label(ax, r["rates"][-1], p95[-1], f"{p95[-1]:.2f} s", dy=6 if close else 0)
        ax.set_title(f"{title} (batch {r['batch']})")
        ax.set_xlabel("Arrival rate (requests per second)")
        ax.set_ylabel("Seconds")
        ax.set_xticks(r["rates"])
        ax.set_xlim(r["rates"][0] - 0.2, r["rates"][-1] + 0.6)
        ax.legend(loc="upper left")
        finish(fig, ax, name, device)


def plot_prefix(r, device):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    names = ["Prefix cache", "No prefix cache"]
    values = [r["prefix_cache"]["ttft_p50_ms"], r["no_prefix_cache"]["ttft_p50_ms"]]
    bars = ax.barh(names, values, height=0.5, color=[COLORS["kv"], COLORS["baseline"]])
    ax.bar_label(bars, [f"{v:.0f} ms" for v in values], padding=6, color=INK)
    ax.set_title(f"Median time to first token with a shared {r['system_prompt_tokens']}-token system prompt")
    ax.set_xlabel("ms")
    ax.set_xlim(0, max(values) * 1.15)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(length=0)
    fig.text(0.99, -0.08, f"GPT-2 small, {device}", ha="right", color=MUTED, fontsize=8)
    fig.savefig(OUT / "prefix_cache.png")
    plt.close(fig)
    print("wrote", OUT / "prefix_cache.png")


def plot_memory(r, device):
    fig, ax = plt.subplots(figsize=(7, 4))
    series = [
        ("Contiguous: reserved", r["continuous"]["reserved_mb"], COLORS["continuous"], "-"),
        ("Paged: reserved", r["paged"]["reserved_mb"], COLORS["paged"], "-"),
        ("Live tokens (what is actually needed)", r["paged"]["used_mb"], MUTED, (0, (2, 2))),
    ]
    for label, ys, color, style in series:
        ax.plot(range(len(ys)), ys, color=color, linestyle=style, label=label)
    ax.set_title(f"KV memory held during one run ({r['requests']} requests, batch {r['batch']})")
    ax.set_xlabel("Engine step")
    ax.set_ylabel("MB")
    ax.legend(loc="lower center")
    finish(fig, ax, "kv_memory.png", device)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "results.json"
    results = json.loads(path.read_text())
    device = results["meta"]["device"]
    for name, fn in (("cache", plot_cache), ("throughput", plot_throughput), ("latency", plot_latency),
                     ("prefix", plot_prefix), ("memory", plot_memory)):
        if name in results:
            fn(results[name], device)


if __name__ == "__main__":
    main()
