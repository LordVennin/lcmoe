#!/usr/bin/env python
"""Memory-mapped on-disk cache of compressed experts: build it, then time fetching experts from it.

  python experiments/store_mmap.py --quick                 # 8 experts only, ~1 min
  python experiments/store_mmap.py                         # builds full caches (all 1024 experts, ~9 GB each)
  python experiments/store_mmap.py --cache-root /fast/ssd  # put the cache on another drive
  python experiments/store_mmap.py --tag nvme --cache-root /fast/ssd   # keep results apart

The cache is built once (lcmoe/store.py) and found again by fingerprint. Each
fetch ends with the expert's three BF16 tensors in a preallocated VRAM buffer,
checked for exact equality against the original weights.

Sources compared:
  zstd store          mmap -> CPU threads decode into pinned RAM -> copy to GPU      (portable)
  ans store           mmap -> copy compressed bytes to GPU -> nvCOMP ANS decode      (CUDA only)
  uncompressed        mmap of the original safetensors -> copy to GPU                (baseline)
each "warm" (file pages already in the OS page cache) and "cold" (pages evicted
first, so the bytes come off the disk).

Outputs (results/, prefixed store_mmap[_tag][_quick]): .csv, .json, _table.md, .png
"""
from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import common, store  # noqa: E402


def sync():
    torch.cuda.synchronize()


class RawShards:
    """Uncompressed baseline: np.memmap over the original safetensors files."""

    def __init__(self, model_dir: Path):
        self.paths = sorted(model_dir.glob("*.safetensors"))
        self.meta = {}
        for p in self.paths:
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                for k, v in json.loads(f.read(n)).items():
                    if k != "__metadata__":
                        self.meta[k] = (p, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
        self.open()

    def open(self):
        self.maps = {p: np.memmap(p, dtype=np.uint8, mode="r") for p in self.paths}

    def close(self):
        self.maps = {}

    def u16(self, name: str) -> np.ndarray:
        p, off, n = self.meta[name]
        return self.maps[p][off:off + n].view(np.uint16)

    def evict(self):
        self.close()
        for p in self.paths:
            store.evict(p)
        self.open()


def rss_mb() -> dict:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("RssAnon", "RssFile", "RssShmem")):
            k, v = line.split(":")
            out[k] = round(int(v.split()[0]) / 1024, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--cache-root", type=Path, default=common.REPO / "cache")
    ap.add_argument("--tag", default="", help="suffix for result files, e.g. the drive the cache is on")
    ap.add_argument("--n-experts", type=int, default=48)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--quick", action="store_true", help="cache and fetch 8 experts only")
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("this benchmark ends on a CUDA GPU; the zstd store itself needs none")
    import cupy as cp
    import cupyx
    from nvidia import nvcomp
    common.set_seed(args.seed)
    torch.set_num_threads(1)
    prefix = "store_mmap" + (f"_{args.tag}" if args.tag else "") + ("_quick" if args.quick else "")
    n_exp, reps = (8, 3) if args.quick else (args.n_experts, args.reps)
    root = args.cache_root / "quick" if args.quick else args.cache_root

    rng = np.random.default_rng(args.seed)
    picks = sorted({(int(l), int(e)) for l, e in zip(rng.integers(16, size=4 * n_exp), rng.integers(64, size=4 * n_exp))})
    experts = [picks[i] for i in sorted(rng.choice(len(picks), size=n_exp, replace=False))]
    names = [store.expert_tensor_names(l, e) for l, e in experts]
    subset = [n for ns in names for n in ns] if args.quick else None

    # ---- build (or find) the caches -----------------------------------------
    stores, build_rows = {}, []
    for backend in ("zstd", "ans"):
        params = store.default_params(backend)
        d = store.cache_dir_for(root, args.model_dir, backend, params)
        idx = store.build(args.model_dir, d, backend, params, names=subset)
        stores[backend] = d
        build_rows.append({"backend": backend, "params": json.dumps(params), "tensors": len(idx["tensors"]),
                           "raw_gb": idx["raw_bytes"] / 1e9, "compressed_gb": idx["compressed_bytes"] / 1e9,
                           "ratio": idx["raw_bytes"] / idx["compressed_bytes"],
                           "build_seconds": idx["build_seconds"], "index_kb": (d / "index.json").stat().st_size / 1e3})
    builds = pd.DataFrame(build_rows)

    # ---- reference copies and buffers ----------------------------------------
    raw = RawShards(args.model_dir)
    n_val = raw.u16(names[0][0]).size
    ref = [[cp.asarray(np.array(raw.u16(n))) for n in ns] for ns in names]
    gout = [cp.empty(n_val, dtype=cp.uint16) for _ in range(3)]
    pinned = [cupyx.empty_pinned(n_val, dtype=np.uint16) for _ in range(3)]
    expert_mb = 3 * n_val * 2 / 1e6

    def check(i, label):
        for g, r in zip(gout, ref[i]):
            if not bool((g == r).all()):
                raise AssertionError(f"{label}: expert {experts[i]} does not match the original weights")
            g.fill(0)

    zs = store.ExpertStore(stores["zstd"], threads=args.threads)
    an = store.ExpertStore(stores["ans"], threads=1)
    codec = an.ans_codec()

    def fetch_zstd(i):
        zs.decode_into(names[i], pinned)
        for g, p in zip(gout, pinned):
            g.set(p)

    def fetch_ans(i):
        for g, n in zip(gout, names[i]):
            comp = cp.asarray(np.frombuffer(an.blob(n), dtype=np.uint8))
            codec.decode(nvcomp.as_array(comp), out=g.view(cp.uint8))

    def fetch_raw(i):
        for g, n in zip(gout, names[i]):
            g.set(raw.u16(n))

    def reopen_zstd():
        nonlocal zs
        zs.close(); store.evict(stores["zstd"] / "data.bin")
        zs = store.ExpertStore(stores["zstd"], threads=args.threads)

    def reopen_ans():
        nonlocal an, codec
        an.close(); store.evict(stores["ans"] / "data.bin")
        an = store.ExpertStore(stores["ans"], threads=1); codec = an.ans_codec()

    sources = [
        ("zstd store (CPU decode)", fetch_zstd, reopen_zstd, lambda i: zs.compressed_size(names[i])),
        ("ans store (GPU decode)", fetch_ans, reopen_ans, lambda i: an.compressed_size(names[i])),
        ("uncompressed safetensors", fetch_raw, raw.evict, lambda i: 3 * n_val * 2),
    ]
    rows = []
    for label, fetch, evict, size in sources:
        # cold first: evict once, then the first touch of each expert comes off the disk
        evict()
        cold = []
        for i in range(n_exp):
            sync(); t0 = time.perf_counter(); fetch(i); sync()
            cold.append(time.perf_counter() - t0)
            check(i, label + " cold")
        # warm: same experts again, pages now in the page cache
        warm = []
        for i in range(n_exp):
            ts = []
            for _ in range(reps):
                sync(); t0 = time.perf_counter(); fetch(i); sync()
                ts.append(time.perf_counter() - t0)
            warm.append(statistics.median(ts))
            check(i, label + " warm")
        disk_mb = statistics.mean(size(i) for i in range(n_exp)) / 1e6
        for state, xs in (("warm", warm), ("cold", cold)):
            q = np.percentile(xs, [50, 90])
            rows.append({"source": label, "page_cache": state, "experts": n_exp,
                         "bytes_per_expert_mb": disk_mb,
                         "ms_per_expert_median": 1e3 * q[0], "ms_per_expert_p90": 1e3 * q[1],
                         "ms_per_expert_min": 1e3 * min(xs), "ms_per_expert_max": 1e3 * max(xs),
                         "mb_s_into_vram": expert_mb / q[0]})
            print(f"[fetch] {label}, {state}: median {1e3 * q[0]:.2f} ms, p90 {1e3 * q[1]:.2f} ms per expert", flush=True)
    df = pd.DataFrame(rows)

    # ---- whose memory is it? touch the whole zstd store and look at the process's RSS
    before = rss_mb()
    total = 0
    mm = zs.mm
    for off in range(0, len(mm), 1 << 20):
        total += mm[off]
    after = rss_mb()
    mem = {"before_touch_mb": before, "after_touching_whole_zstd_store_mb": after,
           "zstd_store_mb": round(len(mm) / 1e6, 1)}

    import subprocess
    try:
        drive = subprocess.check_output(["findmnt", "-no", "SOURCE,FSTYPE", "-T", str(root)], text=True).strip()
        dev = drive.split()[0].rsplit("/", 1)[-1].rstrip("0123456789").removesuffix("p") if "nvme" in drive \
            else drive.split()[0].rsplit("/", 1)[-1].rstrip("0123456789")
        rota = Path(f"/sys/block/{dev}/queue/rotational").read_text().strip()
        model = Path(f"/sys/block/{dev}/device/model").read_text().strip()
        drive = f"{drive} ({model}, {'spinning disk' if rota == '1' else 'SSD'})"
    except Exception:
        drive = "unknown"
    notes = {
        "cache drive": drive,
        "fetch": f"one expert = 3 tensors, {expert_mb:.1f} MB; timed from request to all three in VRAM, "
                 "device sync either side; checked for exact equality",
        "cold": "file pages evicted with posix_fadvise(DONTNEED) once, then each expert timed on its first "
                "touch (one run each); readahead may have pre-loaded part of a neighbour",
        "warm": f"median of {reps} runs per expert; table shows median and 90th percentile across experts",
        "zstd store": f"decoded on {args.threads} CPU threads into pinned RAM, then copied to the GPU",
        "ans store": "compressed bytes copied from the page cache to the GPU, decoded there by nvCOMP",
        "memory": "RssFile is page cache mapped into the process (reclaimable by the kernel); "
                  "RssAnon is the process's own memory",
    }
    common.write_csv(f"{prefix}.csv", df, args.seed)
    common.write_json(f"{prefix}.json", {
        "args": {k: str(v) for k, v in vars(args).items()}, "experts": experts, "notes": notes,
        "builds": builds.to_dict("records"), "fetch": df.to_dict("records"), "memory": mem}, args.seed)
    md = ["# Memory-mapped expert cache" + (f" [{args.tag}]" if args.tag else "") + (" (quick)" if args.quick else "") + "\n",
          *(f"- **{k}**: {v}" for k, v in notes.items()), "",
          "## Caches\n", builds.to_markdown(index=False, floatfmt=".3f"), "",
          "## Fetching one expert into VRAM\n", df.to_markdown(index=False, floatfmt=".2f"), "",
          "## Process memory\n", "```", json.dumps(mem, indent=2), "```", ""]
    (common.RESULTS / f"{prefix}_table.md").write_text("\n".join(md))
    plot(df, prefix, drive)
    print("\n".join(md))


def plot(df: pd.DataFrame, prefix: str, drive: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, blue, grid = "#191919", "#666666", "#257de0", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.9), sharey=True)
    for ax, state, title in ((axes[0], "warm", "Warm: bytes already in the page cache"),
                             (axes[1], "cold", "Cold: bytes read from disk")):
        d = df[df.page_cache == state].iloc[::-1]
        ax.barh(d.source, d.ms_per_expert_median, color=blue, height=0.55)
        ax.hlines(range(len(d)), d.ms_per_expert_median, d.ms_per_expert_p90, color=ink, lw=1)
        for y, r in enumerate(d.itertuples()):
            ax.text(r.ms_per_expert_p90, y, f"  {r.ms_per_expert_median:.1f} ms", va="center", fontsize=8, color=ink)
        ax.set_xlim(0, d.ms_per_expert_p90.max() * 1.25)
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.set_xlabel("ms per expert into VRAM (bar = median, line = to 90th percentile)")
        ax.grid(axis="x", color=grid, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(f"Fetching one expert from a memory-mapped file. Drive: {drive}", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(common.RESULTS / f"{prefix}.png", dpi=160)


if __name__ == "__main__":
    main()
