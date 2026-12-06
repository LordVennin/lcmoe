#!/usr/bin/env python
"""Phase 1 (portable part): multi-threaded CPU decompression of expert weights.

The GPU codecs in phase1_gpu_codecs.py are CUDA-only. On a machine without
CUDA (for example a unified-memory APU) the decoder that is certain to work is
zstd on the CPU, so this measures how it scales with threads.

  python experiments/phase1_cpu_threads.py --quick   # 2 experts, ~20 s
  python experiments/phase1_cpu_threads.py           # 8 experts

Each tensor's split streams are cut into independent chunks (or left whole),
and a job decodes one chunk of every stream and merges it straight into the
output array, so jobs are independent and the merge is parallel too.

Scenarios:
  one expert   decode the 3 tensors of one expert with T threads (latency)
  batch        decode all sampled experts at once with T threads (throughput)

Outputs (results/, prefixed phase1_cpu_threads_ or phase1_cpu_threads_quick_):
  *.csv, *.json, *_table.md, *.png
"""
from __future__ import annotations

import argparse
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zstandard
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import codecs as C  # noqa: E402
from lcmoe import common  # noqa: E402

PARTS = ("gate_proj", "up_proj", "down_proj")
_tls = threading.local()


def _scratch(n: int):
    """Per-thread decompressor and three reusable buffers of at least n values."""
    if getattr(_tls, "n", 0) < n:
        _tls.d = zstandard.ZstdDecompressor()
        _tls.a, _tls.b = np.empty(n, np.uint8), np.empty(n, np.uint8)
        _tls.t = np.empty(n, np.uint16)
        _tls.n = n
    return _tls.d, _tls.a[:n], _tls.b[:n], _tls.t[:n]


def _into(d, blob, buf: np.ndarray) -> None:
    """Decompress one zstd frame into buf without allocating."""
    mv, got = memoryview(buf), 0
    with d.stream_reader(blob) as r:
        while got < len(mv):
            k = r.readinto(mv[got:])
            if not k:
                raise ValueError("short zstd frame")
            got += k


def merge_into(transform: str, a: np.ndarray, b: np.ndarray, out: np.ndarray, tmp: np.ndarray) -> None:
    """Merge two byte streams into a uint16 slice, in place."""
    if transform == "bytesplit":       # a = high bytes, b = low bytes
        o = out.view(np.uint8).reshape(-1, 2)
        o[:, 1] = a
        o[:, 0] = b
    else:                              # a = exponent, b = sign<<7 | mantissa
        np.left_shift(a, 7, out=out, dtype=np.uint16, casting="unsafe")
        np.bitwise_and(b, 0x7F, out=tmp, dtype=np.uint16, casting="unsafe")
        out |= tmp
        np.bitwise_and(b, 0x80, out=tmp, dtype=np.uint16, casting="unsafe")
        tmp <<= 8
        out |= tmp


class Packed:
    """One tensor, split into streams, each stream cut into independent zstd frames."""

    def __init__(self, u16: np.ndarray, transform: str, chunk_values: int | None, level: int, pool):
        self.transform, self.n = transform, u16.size
        step = chunk_values or self.n
        self.bounds = [(i, min(i + step, self.n)) for i in range(0, self.n, step)]
        streams = C.TRANSFORMS[transform][0](u16)

        def comp(args):
            s, (lo, hi) = args
            return zstandard.ZstdCompressor(level=level).compress(memoryview(streams[s][lo:hi]))
        blobs = list(pool.map(comp, [(s, b) for b in self.bounds for s in range(2)]))
        self.chunks = [(blobs[2 * i], blobs[2 * i + 1]) for i in range(len(self.bounds))]
        self.nbytes = sum(map(len, blobs))

    def jobs(self, out: np.ndarray):
        for (lo, hi), (ba, bb) in zip(self.bounds, self.chunks):
            yield self.transform, ba, bb, hi - lo, out[lo:hi]


def run_job(job):
    transform, ba, bb, n, out = job
    d, a, b, tmp = _scratch(n)
    _into(d, ba, a)
    _into(d, bb, b)
    merge_into(transform, a, b, out, tmp)


def decode(packed: list[Packed], outs: list[np.ndarray], pool) -> None:
    jobs = [j for p, o in zip(packed, outs) for j in p.jobs(o)]
    if pool is None:
        for j in jobs:
            run_job(j)
    else:
        list(pool.map(run_job, jobs))


def timed(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return ts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--threads", type=int, nargs="+", default=None)
    ap.add_argument("--chunk-kib", type=int, nargs="+", default=[0, 1024, 256],
                    help="uncompressed chunk sizes per stream; 0 = whole stream")
    ap.add_argument("--level", type=int, default=19)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    common.set_seed(args.seed)
    torch.set_num_threads(1)
    import os
    ncpu = os.cpu_count()
    threads = args.threads or sorted({t for t in (1, 2, 4, 8, 16, 32, ncpu // 2, ncpu) if t <= ncpu})
    prefix = "phase1_cpu_threads_quick" if args.quick else "phase1_cpu_threads"
    n_exp, reps = (2, 3) if args.quick else (args.n_experts, args.reps)
    chunks = [0, 256] if args.quick else args.chunk_kib

    index = {}
    for shard in sorted(args.model_dir.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            index.update({k: shard for k in f.keys() if ".mlp.experts." in k})
    rng = np.random.default_rng(args.seed)
    experts = [(int(rng.integers(16)), int(rng.integers(64))) for _ in range(n_exp)]
    originals = []  # per expert: list of 3 uint16 arrays
    for layer, e in experts:
        ts = []
        for part in PARTS:
            n = f"model.layers.{layer}.mlp.experts.{e}.{part}.weight"
            with safe_open(index[n], "pt") as f:
                ts.append(f.get_tensor(n).contiguous().view(torch.int16).numpy().view(np.uint16).reshape(-1).copy())
        originals.append(ts)
    outs = [[np.empty_like(t) for t in ts] for ts in originals]
    raw = sum(t.nbytes for ts in originals for t in ts)
    expert_mb = raw / n_exp / 1e6

    rows = []
    t_start = time.time()
    with ThreadPoolExecutor(ncpu) as cpool:
        for transform in ("fieldsplit", "bytesplit"):
            for ck in chunks:
                packed = [[Packed(t, transform, ck * 1024 or None, args.level, cpool) for t in ts]
                          for ts in originals]
                comp = sum(p.nbytes for ps in packed for p in ps)
                for T in threads:
                    pool = None if T == 1 else ThreadPoolExecutor(T)
                    flat_p = [p for ps in packed for p in ps]
                    flat_o = [o for os_ in outs for o in os_]
                    decode(flat_p, flat_o, pool)  # warm-up: thread start, scratch buffers
                    for o in flat_o:
                        o.fill(0)
                    # latency: one expert at a time
                    per_expert = [timed(lambda ps=ps, os_=os_: decode(ps, os_, pool), reps)
                                  for ps, os_ in zip(packed, outs)]
                    for ts, os_ in zip(originals, outs):
                        for t, o in zip(ts, os_):
                            if not np.array_equal(t, o):
                                raise AssertionError(f"{transform} chunk={ck} T={T}: round-trip mismatch")
                            o.fill(0)
                    lat = [statistics.median(x) for x in per_expert]
                    # throughput: every sampled expert in one batch
                    batch = timed(lambda: decode(flat_p, flat_o, pool), reps)
                    for ts, os_ in zip(originals, outs):
                        for t, o in zip(ts, os_):
                            if not np.array_equal(t, o):
                                raise AssertionError(f"{transform} chunk={ck} T={T}: batch mismatch")
                    if pool:
                        pool.shutdown()
                    rows.append({
                        "transform": transform, "level": args.level,
                        "chunk_kib": ck or None, "threads": T, "ratio": raw / comp,
                        "one_expert_ms": 1e3 * statistics.mean(lat),
                        "one_expert_ms_best": 1e3 * statistics.mean(min(x) for x in per_expert),
                        "one_expert_ms_worst": 1e3 * statistics.mean(max(x) for x in per_expert),
                        "one_expert_mb_s": expert_mb / statistics.mean(lat),
                        "batch_mb_s": raw / 1e6 / statistics.median(batch),
                        "batch_mb_s_best": raw / 1e6 / min(batch),
                        "batch_mb_s_worst": raw / 1e6 / max(batch),
                        "batch_ms_per_expert": 1e3 * statistics.median(batch) / n_exp})
                    print(f"[threads] {transform} chunk={ck or 'whole'} T={T}: "
                          f"{rows[-1]['one_expert_ms']:.2f} ms/expert alone, "
                          f"{rows[-1]['batch_mb_s']:.0f} MB/s batched  ({time.time() - t_start:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    notes = {
        "what": f"{n_exp} experts ({raw / 1e6:.0f} MB), zstd-{args.level}; each job decodes one chunk of both "
                "streams into per-thread scratch buffers and merges it into a preallocated uint16 array; exact round trip checked",
        "threads": f"Python ThreadPoolExecutor; zstd and numpy release the GIL. Machine has {ncpu} logical CPUs",
        "one_expert_ms": f"median of {reps} runs per expert, averaged over experts; _best/_worst = mean of the "
                         "fastest/slowest run per expert",
        "batch": f"all {n_exp} experts submitted together; median of {reps} runs, _best/_worst = fastest/slowest",
        "chunk_kib": "uncompressed bytes per stream per chunk; empty = one zstd frame per stream "
                     "(parallelism then limited to the 3 tensors of an expert)"}
    common.write_csv(f"{prefix}.csv", df, args.seed)
    common.write_json(f"{prefix}.json", {
        "args": {k: str(v) for k, v in vars(args).items()}, "experts": experts, "notes": notes,
        "rows": df.where(df.notna(), None).to_dict("records")}, args.seed)
    md = ["# Phase 1: multi-threaded CPU decompression" + (" (quick)" if args.quick else "") + "\n",
          *(f"- **{k}**: {v}" for k, v in notes.items()), "",
          df.to_markdown(index=False, floatfmt=".3f"), ""]
    (common.RESULTS / f"{prefix}_table.md").write_text("\n".join(md))
    plot(df, prefix)
    print("\n".join(md))


def plot(df: pd.DataFrame, prefix: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})
    d = df[df["transform"] == "bytesplit"]
    # one hue, light -> dark with finer chunks (ordered quantity)
    keys = sorted(d.chunk_kib.fillna(0).unique(), key=lambda k: (k == 0, -k))
    keys = [0] + [k for k in keys if k != 0]
    shades = ["#9ec5f4", "#4b97e8", "#12529e"][-len(keys):] if len(keys) <= 3 else None
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, col, title, unit in ((axes[0], "one_expert_ms", "One expert alone: time to decode", "ms"),
                                 (axes[1], "batch_mb_s", "Batch of experts: throughput", "MB/s")):
        for i, k in enumerate(keys):
            s = d[d.chunk_kib.fillna(0) == k].sort_values("threads")
            label = "whole stream" if k == 0 else f"{int(k)} KiB chunks"
            c = shades[i] if shades else None
            ax.plot(s.threads, s[col], color=c, lw=2, marker="o", ms=5, label=label)
            last = s.iloc[-1]
            ax.annotate(f"{last[col]:.1f} {unit}" if unit == "ms" else f"{last[col]:,.0f} {unit}",
                        (last.threads, last[col]), textcoords="offset points", xytext=(6, 0),
                        va="center", fontsize=8, color=ink)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(d.threads.unique()), [str(t) for t in sorted(d.threads.unique())])
        ax.set_xlim(right=d.threads.max() * 1.9)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("threads")
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.grid(axis="y", color=grid, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("CPU decode of bytesplit + zstd-19 expert weights, by thread count", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(common.RESULTS / f"{prefix}.png", dpi=160)


if __name__ == "__main__":
    main()
