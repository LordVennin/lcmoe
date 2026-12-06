#!/usr/bin/env python
"""Phase 1 (GPU part): lossless codecs that decode on the GPU.

Every method ends with the BF16 tensor in VRAM, so the numbers are comparable:
the question for Phase 3 is "how long until an expert is usable on the GPU".

  python experiments/phase1_gpu_codecs.py --quick   # 3 tensors, ~30 s
  python experiments/phase1_gpu_codecs.py           # 12 expert tensors

Methods:
  nvcomp-*            nvCOMP codecs, compressed bytes resident in VRAM
  *  [host]           same, compressed bytes in pinned host RAM: host->GPU copy + decode
  dfloat11            the dfloat11 package's Huffman coder + its CUDA decode kernel
  cpu ... -> gpu      CPU decode (1 thread) then host->GPU copy of the plain tensor
  uncompressed ...    host->GPU copy only: the "plain offload to CPU RAM" cost

Outputs (results/, prefixed phase1_gpu_ or phase1_gpu_quick_):
  *_codecs.csv, *.json, *_table.md, *_speed.png
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import codecs as C  # noqa: E402
from lcmoe import common  # noqa: E402

EXPERT_MB = 3 * 1024 * 2048 * 2 / 1e6  # one expert, uncompressed


def sync():
    torch.cuda.synchronize()  # cudaDeviceSynchronize: waits for every stream, nvCOMP's included


def timed(fn, reps):
    """Run fn reps times with a device sync either side. Returns (last result, [seconds])."""
    out, ts = None, []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return out, ts


class Acc:
    def __init__(self, where):
        self.where = where
        self.raw = self.comp = 0
        self.tc = 0.0
        self.best = self.med = self.worst = 0.0
        self.n = 0

    def add(self, raw, comp, tc, ts):
        self.raw += raw; self.comp += comp; self.n += 1
        self.tc += tc if tc else 0.0
        self.best += min(ts); self.med += statistics.median(ts); self.worst += max(ts)

    def row(self, method):
        mb = self.raw / 1e6
        return {"method": method, "compressed_bytes_live_in": self.where, "tensors": self.n,
                "sampled_mb": round(mb, 1), "ratio": self.raw / self.comp,
                "compressed_pct": 100 * self.comp / self.raw,
                "gpu_compress_mb_s": mb / self.tc if self.tc else None,
                "gpu_decompress_mb_s": mb / self.med,
                "gpu_decompress_mb_s_best": mb / self.best,
                "gpu_decompress_mb_s_worst": mb / self.worst,
                "ms_per_expert": 1e3 * EXPERT_MB / (mb / self.med)}


# name, nvCOMP kwargs
NVCOMP = [
    ("nvcomp-ans(f16)", dict(algorithm="ANS", data_type="<f2")),
    ("nvcomp-ans(f16) compaction", dict(algorithm="ANS", data_type="<f2", enable_compaction=1)),
    ("nvcomp-ans(f16) 1MiB chunks", dict(algorithm="ANS", data_type="<f2", uncomp_chunk_size=1 << 20)),
    ("nvcomp-ans(f16) 1MiB chunks compaction",
     dict(algorithm="ANS", data_type="<f2", uncomp_chunk_size=1 << 20, enable_compaction=1)),
    ("nvcomp-ans(bytes)", dict(algorithm="ANS")),
    ("nvcomp-bitcomp(u16)", dict(algorithm="Bitcomp", data_type="<u2")),
    ("nvcomp-zstd", dict(algorithm="Zstd")),
    ("nvcomp-gdeflate", dict(algorithm="GDeflate")),
    ("nvcomp-lz4", dict(algorithm="LZ4")),
]
HOST_VARIANTS = ("nvcomp-ans(f16)", "nvcomp-ans(f16) 1MiB chunks compaction")


def bench_nvcomp(u16, g16, accs, reps):
    import cupy as cp
    import cupyx
    from nvidia import nvcomp
    raw = u16.nbytes
    gbytes = g16.view(cp.uint8)
    out = cp.empty(raw, dtype=cp.uint8)
    for name, kw in NVCOMP:
        codec = nvcomp.Codec(**kw)
        src = nvcomp.as_array(gbytes)
        codec.encode(src)  # warm-up
        enc, tcs = timed(lambda: codec.encode(src), reps)
        n = enc.buffer_size
        genc = cp.asarray(enc).view(cp.uint8).copy()  # compressed bytes, in VRAM
        wrapped = nvcomp.as_array(genc)
        codec.decode(wrapped, out=out)
        _, ts = timed(lambda: codec.decode(wrapped, out=out), reps)
        if not bool((out.view(cp.uint16) == g16).all()):
            raise AssertionError(f"{name}: round-trip mismatch")
        accs.setdefault(name, Acc("VRAM")).add(raw, n, min(tcs), ts)

        if name in HOST_VARIANTS:  # compressed bytes in pinned host RAM
            henc = cupyx.empty_pinned(n, dtype=np.uint8)
            henc[:] = cp.asnumpy(genc)
            gbuf = cp.empty(n, dtype=cp.uint8)
            wbuf = nvcomp.as_array(gbuf)

            def from_host():
                gbuf.set(henc)
                codec.decode(wbuf, out=out)
            out.fill(0)
            _, ts = timed(from_host, reps)
            if not bool((out.view(cp.uint16) == g16).all()):
                raise AssertionError(f"{name} [host]: round-trip mismatch")
            accs.setdefault(name + " [host]", Acc("pinned RAM")).add(raw, n, None, ts)

    # bytesplit on the GPU: high bytes through the codec, low bytes (incompressible) stored raw
    for name, kw in (("bytesplit(hi)+nvcomp-ans", dict(algorithm="ANS")),
                     ("bytesplit(hi)+nvcomp-zstd", dict(algorithm="Zstd"))):
        codec = nvcomp.Codec(**kw)
        pairs = gbytes.reshape(-1, 2)

        def enc_fn():
            hi = cp.ascontiguousarray(pairs[:, 1])
            return codec.encode(nvcomp.as_array(hi)), cp.ascontiguousarray(pairs[:, 0])
        enc_fn()
        (enc, lo), tcs = timed(enc_fn, reps)
        n = enc.buffer_size + lo.nbytes
        genc = cp.asarray(enc).view(cp.uint8).copy()
        wrapped = nvcomp.as_array(genc)
        hi_out = cp.empty(raw // 2, dtype=cp.uint8)
        out2 = out.reshape(-1, 2)

        def dec_fn():
            codec.decode(wrapped, out=hi_out)
            sync()  # the merge below runs on CuPy's stream, the decode on nvCOMP's
            out2[:, 1] = hi_out
            out2[:, 0] = lo
        dec_fn()
        out.fill(0)
        _, ts = timed(dec_fn, reps)
        if not bool((out.view(cp.uint16) == g16).all()):
            raise AssertionError(f"{name}: round-trip mismatch")
        accs.setdefault(name, Acc("VRAM")).add(raw, n, min(tcs), ts)


def bench_cpu_paths(u16, g16, accs, reps):
    import cupy as cp
    import cupyx
    raw = u16.nbytes
    out = cp.empty(u16.size, dtype=cp.uint16)

    pinned = cupyx.empty_pinned(u16.size, dtype=np.uint16)
    pinned[:] = u16
    pageable = u16.copy()
    for name, host in (("uncompressed, pinned RAM -> gpu", pinned),
                       ("uncompressed, pageable RAM -> gpu", pageable)):
        out.set(host)
        _, ts = timed(lambda: out.set(host), reps)
        assert bool((out == g16).all())
        accs.setdefault(name, Acc("RAM (uncompressed)")).add(raw, raw, None, ts)

    for transform, level in (("bytesplit", 19), ("fieldsplit", 19)):
        codec = C.TensorCodec(transform, C.Zstd(level))
        blobs = codec.compress(u16)
        name = f"cpu {codec.name} -> gpu"

        def fn():
            out.set(np.ascontiguousarray(codec.decompress(blobs, u16.size)))
        fn()
        out.fill(0)
        _, ts = timed(fn, reps)
        if not bool((out == g16).all()):
            raise AssertionError(f"{name}: round-trip mismatch")
        accs.setdefault(name, Acc("RAM")).add(raw, sum(map(len, blobs)), None, ts)


def bench_dfloat11(t, g16, accs, reps):
    """The dfloat11 package's own encoder and CUDA kernel, applied to one tensor."""
    import cupy as cp
    from dfloat11 import dfloat11 as D
    from dfloat11.dfloat11_utils import encode_weights, get_32bit_codec, get_codec, get_luts
    flat = t.flatten()
    tpb, bpt = D.threads_per_block, D.bytes_per_thread
    with contextlib.redirect_stdout(io.StringIO()):
        _, counter = get_codec(flat)
        codec, _, table = get_32bit_codec(counter)
        luts = get_luts(table)
        t0 = time.perf_counter()
        encoded, other, positions, gaps, _ = encode_weights([flat], codec, bpt, tpb[0])
        tc = time.perf_counter() - t0
    n_el, n_bytes = other.numel(), encoded.numel()
    pos_np = positions.view(torch.uint32).numpy()
    shared = tpb[0] * 4 + 4 + int((pos_np[1:] - pos_np[:-1]).max()) * 2
    dev = torch.device("cuda:0")
    cl, ce, co, cp_, cg = (x.to(dev) for x in (luts, encoded, other, positions, gaps))
    out = torch.empty(n_el, dtype=torch.bfloat16, device=dev)
    grid = (int(np.ceil(n_bytes / (tpb[0] * bpt))),)

    def fn():
        with cp.cuda.Device(0):
            D._decode(grid=grid, block=tpb, shared_mem=shared, args=[
                cl.data_ptr(), ce.data_ptr(), co.data_ptr(), cp_.data_ptr(), cg.data_ptr(),
                out.data_ptr(), luts.shape[0], n_bytes, n_el])
    fn()
    out.zero_()
    _, ts = timed(fn, reps)
    ref = torch.as_tensor(g16, device=dev).view(torch.int16)
    if not torch.equal(out.view(torch.int16), ref):
        raise AssertionError("dfloat11: round-trip mismatch")
    size = n_bytes + n_el + positions.numel() * 4 + gaps.numel() + luts.numel()
    a = accs.setdefault("dfloat11 (package, CUDA kernel)", Acc("VRAM"))
    a.add(flat.numel() * 2, size, None, ts)
    a.cpu_encode_s = getattr(a, "cpu_encode_s", 0.0) + tc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--n-tensors", type=int, default=12, help="expert tensors sampled (4.2 MB each)")
    ap.add_argument("--dfloat11-tensors", type=int, default=3,
                    help="tensors for dfloat11 (its encoder is a pure-Python loop, ~10 s each)")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU")
    import cupy as cp
    from safetensors import safe_open
    common.set_seed(args.seed)
    torch.set_num_threads(1)
    prefix = "phase1_gpu_quick" if args.quick else "phase1_gpu"
    n_t, n_df, reps = (3, 1, 5) if args.quick else (args.n_tensors, args.dfloat11_tensors, args.reps)

    index = {}
    for shard in sorted(args.model_dir.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            index.update({k: shard for k in f.keys() if ".mlp.experts." in k})
    names = sorted(index)
    rng = np.random.default_rng(args.seed)
    picked = [names[i] for i in rng.choice(len(names), size=n_t, replace=False)]

    accs: dict[str, Acc] = {}
    notes = {}
    t0 = time.time()
    for i, n in enumerate(picked):
        with safe_open(index[n], "pt") as f:
            t = f.get_tensor(n)
        u16 = t.contiguous().view(torch.int16).numpy().view(np.uint16).reshape(-1)
        g16 = cp.asarray(u16)
        bench_nvcomp(u16, g16, accs, reps)
        bench_cpu_paths(u16, g16, accs, reps)
        if i < n_df and "dfloat11" not in notes:
            try:
                bench_dfloat11(t, g16, accs, reps)
            except AssertionError:
                raise
            except Exception as e:
                notes["dfloat11"] = f"failed: {type(e).__name__}: {e}"
        print(f"[gpu] {i + 1}/{len(picked)} {n}  {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame([a.row(m) for m, a in accs.items()])
    df11 = accs.get("dfloat11 (package, CUDA kernel)")
    if df11 is not None:
        notes["dfloat11"] = (f"dfloat11 {common.env_info()['libs']['dfloat11']}: measured on {df11.n} tensors; "
                             f"its Python encoder ran at {df11.raw / 1e6 / df11.cpu_encode_s:.2f} MB/s on CPU")
    notes.update({
        "timing": f"{reps} runs per tensor per method, cudaDeviceSynchronize before and after each; "
                  "gpu_decompress_mb_s = median, _best / _worst = fastest / slowest run; MB of uncompressed data",
        "output": "every method writes the BF16 tensor into a preallocated VRAM buffer; "
                  "round trip checked with exact integer equality",
        "ms_per_expert": f"time to produce one {EXPERT_MB:.1f} MB expert at the median speed "
                         "(tensors were timed one at a time; batching may be faster)",
        "nvcomp": "64 KiB chunks unless stated; compress speed is GPU compression, best run",
        "bytesplit(hi)": "high bytes through the codec, low bytes stored raw; GPU split/merge included",
        "cpu paths": "single-threaded decode, then a host->GPU copy of the plain tensor",
    })
    common.write_csv(f"{prefix}_codecs.csv", df, args.seed)
    common.write_json(f"{prefix}.json", {
        "args": {k: str(v) for k, v in vars(args).items()}, "tensors": picked, "notes": notes,
        "codecs": df.where(df.notna(), None).to_dict("records")}, args.seed)
    md = ["# Phase 1 GPU codec results" + (" (quick)" if args.quick else "") + "\n",
          *(f"- **{k}**: {v}" for k, v in notes.items()), "",
          df.sort_values("gpu_decompress_mb_s", ascending=False).to_markdown(index=False, floatfmt=".3f"), ""]
    (common.RESULTS / f"{prefix}_table.md").write_text("\n".join(md))
    plot(df, prefix)
    print("\n".join(md))


def plot(df: pd.DataFrame, prefix: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, blue, grid = "#191919", "#666666", "#257de0", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink})
    d = df.sort_values("gpu_decompress_mb_s")
    fig, ax = plt.subplots(figsize=(10.5, 0.34 * len(d) + 1.6))
    ax.barh(d.method, d.gpu_decompress_mb_s, color=blue, height=0.62)
    ax.hlines(range(len(d)), d.gpu_decompress_mb_s_worst, d.gpu_decompress_mb_s_best, color=ink, lw=1)
    for y, r in enumerate(d.itertuples()):
        ax.text(r.gpu_decompress_mb_s_best * 1.12, y,
                f"{r.ms_per_expert:.2f} ms/expert   ratio {r.ratio:.3f}", va="center", color=ink, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(d.gpu_decompress_mb_s_worst.min() * 0.6, d.gpu_decompress_mb_s_best.max() * 12)
    ax.set_xlabel("MB/s of uncompressed BF16 delivered into VRAM, log scale\n(bar = median, line = slowest to fastest run)")
    fig.suptitle("Speed of getting an expert tensor into VRAM, by storage method", x=0.01, ha="left", fontsize=12)
    ax.grid(axis="x", color=grid, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(common.RESULTS / f"{prefix}_speed.png", dpi=160)


if __name__ == "__main__":
    main()
