#!/usr/bin/env python
"""Phase 1: how compressible are MoE weights, losslessly?

Reads safetensors shards tensor-by-tensor (never loads the whole model), so it
runs in a few GB of RAM. No inference.

  python experiments/phase1_compressibility.py --quick     # ~1 min smoke run
  python experiments/phase1_compressibility.py             # full entropy pass + sampled codecs
  python experiments/phase1_compressibility.py --sample-mb 0   # codecs on every tensor (hours)

Outputs (results/, prefixed phase1_ or phase1_quick_):
  *_entropy.csv      bit-field entropy per tensor group (all tensors in the group)
  *_compression.csv  ratio + speed per method, tensor group and variant
  *_expert_layers.csv  expert entropy per layer
  *.json             everything above plus environment
  *_table.md, *_ratio.png, *_quant.png
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import codecs as C  # noqa: E402
from lcmoe import common  # noqa: E402
from lcmoe.quant import QUANTIZERS  # noqa: E402

GROUPS = ["expert", "attention", "embeddings", "router", "norm"]
MAX_CHUNK_BYTES = 64 << 20  # big tensors (embeddings) are sampled as a row block


def group_of(name: str) -> str:
    if ".mlp.experts." in name:
        return "expert"
    if ".mlp.gate." in name:
        return "router"
    if ".self_attn." in name:
        return "attention"
    if "embed_tokens" in name or name.startswith("lm_head"):
        return "embeddings"
    return "norm"


def layer_of(name: str) -> int | None:
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def index_tensors(model_dir: Path) -> dict[str, Path]:
    out = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            for k in f.keys():
                out[k] = shard
    if not out:
        sys.exit(f"no .safetensors files in {model_dir}")
    return out


class Reader:
    def __init__(self, index):
        self.index, self._open = index, {}

    def get(self, name: str) -> torch.Tensor:
        shard = self.index[name]
        if shard not in self._open:
            self._open[shard] = safe_open(shard, "pt")
        t = self._open[shard].get_tensor(name)
        if t.dtype != torch.bfloat16:
            sys.exit(f"{name}: expected bfloat16, got {t.dtype}")
        return t


def as_u16(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.int16).numpy().view(np.uint16).reshape(-1)


def timed(fn, repeats: int):
    """Returns (result, best seconds, worst seconds) over `repeats` runs."""
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, min(times), max(times)


class Acc:
    """Accumulates sizes and times for one (group, variant, method)."""

    def __init__(self):
        self.raw = self.comp = 0
        self.tc = self.td = self.td_worst = 0.0

    def add(self, raw, comp, tc, td, td_worst):
        self.raw += raw; self.comp += comp; self.tc += tc; self.td += td; self.td_worst += td_worst

    def row(self):
        mb = self.raw / 1e6
        return {"sampled_mb": round(mb, 1), "ratio": self.raw / self.comp,
                "compressed_pct": 100 * self.comp / self.raw,
                "compress_mb_s": mb / self.tc if self.tc else None,
                "decompress_mb_s": mb / self.td if self.td else None,
                "decompress_mb_s_worst": mb / self.td_worst if self.td_worst else None}


def bench_bf16(u16, accs, reps):
    raw = u16.nbytes
    for codec in C.bf16_codecs():
        slow = codec.comp.name == "zstd-19"
        blobs, tc, _ = timed(lambda: codec.compress(u16), 1 if slow else reps)
        back, td, tdw = timed(lambda: codec.decompress(blobs, u16.size), reps)
        if not np.array_equal(back, u16):
            raise AssertionError(f"{codec.name} round-trip mismatch")
        accs[codec.name].add(raw, sum(map(len, blobs)), tc, td, tdw)


def bench_bytes(buf: np.ndarray, accs, reps):
    for comp in (C.Lz4(), C.Zstd(3), C.Zstd(19)):
        blob, tc, _ = timed(lambda: comp.compress(memoryview(buf)), 1 if comp.name == "zstd-19" else reps)
        back, td, tdw = timed(lambda: comp.decompress(blob, buf.nbytes), reps)
        if back != buf.tobytes():
            raise AssertionError(f"{comp.name} round-trip mismatch")
        accs[comp.name].add(buf.nbytes, len(blob), tc, td, tdw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--sample-mb", type=float, default=128,
                    help="per-group budget for codec benchmarks; 0 = all tensors")
    ap.add_argument("--quick", action="store_true", help="layers 0-1 only, 16 MB per group")
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    common.set_seed(args.seed)
    torch.set_num_threads(1)
    prefix = "phase1_quick" if args.quick else "phase1"
    budget = (16 if args.quick else args.sample_mb) * 1e6
    reps = 1 if args.quick else 5

    index = index_tensors(args.model_dir)
    names = sorted(index)
    if args.quick:
        names = [n for n in names if layer_of(n) in (None, 0, 1)]
    by_group = defaultdict(list)
    for n in names:
        by_group[group_of(n)].append(n)
    reader = Reader(index)

    # ---- pass 1: exact bit-field histograms over every tensor ----------------
    t0 = time.time()
    joint = {g: np.zeros(65536, np.int64) for g in GROUPS}
    layer_joint = defaultdict(lambda: np.zeros(65536, np.int64))
    for i, n in enumerate(names):
        h = np.bincount(as_u16(reader.get(n)), minlength=65536)
        g = group_of(n)
        joint[g] += h
        if g == "expert":
            layer_joint[layer_of(n)] += h
        if i % 500 == 0:
            print(f"[entropy] {i}/{len(names)} tensors, {time.time() - t0:.0f}s", flush=True)

    ent_rows = []
    for g in GROUPS:
        if joint[g].sum() == 0:
            continue
        f = C.field_hists(joint[g])
        n_vals = int(joint[g].sum())
        ent_rows.append({
            "group": g, "tensors": len(by_group[g]), "size_mb": n_vals * 2 / 1e6,
            "H_sign_bits(of 1)": C.entropy_bits(f["sign"]),
            "H_exponent_bits(of 8)": C.entropy_bits(f["exponent"]),
            "H_mantissa_bits(of 7)": C.entropy_bits(f["mantissa"]),
            "H_sum_fields(of 16)": sum(C.entropy_bits(f[k]) for k in ("sign", "exponent", "mantissa")),
            "H_joint16_bits(of 16)": C.entropy_bits(joint[g]),
            "distinct_exponents": int((f["exponent"] > 0).sum()),
            "order0_bound_ratio": 16 / max(C.entropy_bits(joint[g]), 1e-9),
        })
    ent = pd.DataFrame(ent_rows)
    layers = pd.DataFrame([{
        "layer": l, "H_exponent_bits": C.entropy_bits(C.field_hists(h)["exponent"]),
        "H_mantissa_bits": C.entropy_bits(C.field_hists(h)["mantissa"]),
        "H_joint16_bits": C.entropy_bits(h)} for l, h in sorted(layer_joint.items())])

    # ---- pass 2: codec benchmarks on a seeded sample -------------------------
    rng = np.random.default_rng(args.seed)
    accs = defaultdict(lambda: defaultdict(Acc))  # (group, variant) -> method -> Acc
    sym_hist = {q: np.zeros(256, np.int64) for q in QUANTIZERS}
    for g in GROUPS:
        cand = list(by_group[g])
        rng.shuffle(cand)
        used = 0
        for n in cand:
            if budget and used >= budget:
                break
            t = reader.get(n)
            if t.ndim == 2 and t.numel() * 2 > MAX_CHUNK_BYTES:
                rows = MAX_CHUNK_BYTES // (t.shape[1] * 2)
                start = int(rng.integers(0, t.shape[0] - rows + 1))
                t = t[start:start + rows]
            u16 = as_u16(t)
            used += u16.nbytes
            bench_bf16(u16, accs[(g, "bf16")], reps)
            if g == "expert":
                for q, fn in QUANTIZERS.items():
                    packed, _ = fn(t)
                    sym_hist[q] += np.bincount(packed, minlength=256)
                    bench_bytes(packed, accs[(g, q)], reps)
            print(f"[codec] {g}: {used / 1e6:.0f} MB sampled, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for (g, variant), methods in accs.items():
        for m, a in methods.items():
            rows.append({"group": g, "variant": variant, "method": m, **a.row(),
                         "gpu_compress_mb_s": None, "gpu_decompress_mb_s": None})
    # computed (not benchmarked) reference rows for BF16
    for g in GROUPS:
        if joint[g].sum() == 0:
            continue
        n_vals = int(joint[g].sum())
        f = C.field_hists(joint[g])
        huff = C.huffman_bits(f["exponent"]) + 8 * n_vals  # exponent Huffman + raw sign/mantissa byte
        for m, bits in (("dfloat11-style huffman(exp) [computed]", huff),
                        ("order-0 entropy bound, 16-bit symbols [computed]", C.entropy_bits(joint[g]) * n_vals)):
            bits = max(bits, 1e-9 * n_vals)  # constant tensors (norm weights at init) have zero entropy
            rows.append({"group": g, "variant": "bf16", "method": m, "sampled_mb": n_vals * 2 / 1e6,
                         "ratio": 16 * n_vals / bits, "compressed_pct": 100 * bits / (16 * n_vals)})
    # quantized: entropy of the code symbols
    quant_rows = []
    for q, h in sym_hist.items():
        if h.sum() == 0:
            continue
        if q == "int8":
            bits_w, H = 8, C.entropy_bits(h)
        else:
            nib = h.reshape(16, 16).sum(0) + h.reshape(16, 16).sum(1)
            bits_w, H = 4, C.entropy_bits(nib)
        quant_rows.append({"variant": q, "code_bits": bits_w, "H_code_bits": H,
                           "order0_bound_ratio": bits_w / H})
        rows.append({"group": "expert", "variant": q, "method": "order-0 entropy bound [computed]",
                     "sampled_mb": h.sum() / 1e6, "ratio": bits_w / H, "compressed_pct": 100 * H / bits_w})
    comp = pd.DataFrame(rows)
    comp["bits_per_weight"] = comp.apply(
        lambda r: {"bf16": 16, "int8": 8, "int4": 4, "nf4": 4}[r.variant] / r.ratio, axis=1)
    quant = pd.DataFrame(quant_rows)

    # ---- write ---------------------------------------------------------------
    gpu_note = ("GPU codec speeds not measured: no CUDA device on this machine"
                if not torch.cuda.is_available() else
                "GPU codecs (nvCOMP, dfloat11) are measured by experiments/phase1_gpu_codecs.py "
                "-> results/phase1_gpu_*; the gpu_* columns here stay empty")
    try:
        import dfloat11  # noqa: F401
        df11 = "importable; measured in experiments/phase1_gpu_codecs.py"
    except Exception as e:  # dfloat11 imports cupy (CUDA) at import time
        df11 = f"not usable ({type(e).__name__}: {e}); replaced by computed Huffman-on-exponent size"
    notes = {"speeds": "single-threaded CPU, MB/s of uncompressed input, split/merge transform included; "
                       f"compress = best of {reps} (1 run for zstd-19), decompress = best of {reps}, "
                       f"decompress_mb_s_worst = slowest of {reps}",
             "gpu": gpu_note, "dfloat11": df11,
             "sampling": f"entropy on all tensors; codecs on <= {budget / 1e6:.0f} MB per group (seeded), "
                         "each tensor compressed independently",
             "quantized": "codes only (scales excluded); int8/int4 = per-row absmax uniform, "
                          "nf4 = bitsandbytes-style blocks of 64"}
    common.write_csv(f"{prefix}_entropy.csv", ent, args.seed)
    common.write_csv(f"{prefix}_compression.csv", comp, args.seed)
    common.write_csv(f"{prefix}_expert_layers.csv", layers, args.seed)
    common.write_json(f"{prefix}.json", {
        "args": {k: str(v) for k, v in vars(args).items()}, "notes": notes,
        "entropy": ent.to_dict("records"), "expert_layers": layers.to_dict("records"),
        "quantized_entropy": quant.to_dict("records"),
        "compression": comp.where(comp.notna(), None).to_dict("records")}, args.seed)

    md = [f"# Phase 1 results ({'quick' if args.quick else 'full'})\n",
          *(f"- **{k}**: {v}" for k, v in notes.items()), "",
          "## Bit-field entropy (all tensors)\n", ent.to_markdown(index=False, floatfmt=".3f"), "",
          "## Quantized expert codes\n", quant.to_markdown(index=False, floatfmt=".3f"), "",
          "## Compression (ratio = original / compressed)\n"]
    show = comp.drop(columns=["gpu_compress_mb_s", "gpu_decompress_mb_s"])
    for (g, v), d in show.groupby(["group", "variant"], sort=False):
        md += [f"### {g} / {v}\n", d.drop(columns=["group", "variant"]).sort_values("ratio", ascending=False)
               .to_markdown(index=False, floatfmt=".3f"), ""]
    (common.RESULTS / f"{prefix}_table.md").write_text("\n".join(md))
    plot(comp, prefix)
    print("\n".join(md))
    print(f"\ndone in {time.time() - t0:.0f}s")


def plot(comp: pd.DataFrame, prefix: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, blue, grid = "#191919", "#666666", "#257de0", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink})

    def panel(ax, d, title, xmax):
        bench = d[~d.method.str.contains("computed")].sort_values("ratio")
        ax.barh(bench.method, bench.ratio - 1, left=1, color=blue, height=0.62)
        for y, r in enumerate(bench.ratio):
            ax.text(max(r, 1), y, f" {r:.3f}", va="center", color=ink, fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.set_title(title, loc="left", fontsize=10, color=ink, pad=16)
        bound = d[d.method.str.contains("entropy bound")]
        if len(bound):
            b = bound.ratio.iloc[0]
            ax.axvline(b, color=ink2, lw=1, ls="--", zorder=0)
            ax.text(0, 1.02, f"dashed line: order-0 entropy bound, {b:.3f}", transform=ax.transAxes,
                    color=ink2, fontsize=8)
        ax.set_xlim(1, xmax)
        ax.grid(axis="x", color=grid, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)

    bf = comp[comp.variant == "bf16"]
    groups = [g for g in GROUPS if g in set(bf.group) and g != "norm"]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 3.6), sharey=False)
    for ax, g in zip(np.atleast_1d(axes), groups):
        panel(ax, bf[bf.group == g], g, 1.62)
        ax.set_xlabel("compression ratio (original / compressed)")
    fig.suptitle("Lossless compression of BF16 weights by tensor group", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(common.RESULTS / f"{prefix}_ratio.png", dpi=160)

    variants = [v for v in ("bf16", "int8", "int4", "nf4") if v in set(comp[comp.group == "expert"].variant)]
    fig, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 3.6))
    for ax, v in zip(np.atleast_1d(axes), variants):
        panel(ax, comp[(comp.group == "expert") & (comp.variant == v)], f"expert / {v}", 1.62)
        ax.set_xlabel("compression ratio on top of this format")
    fig.suptitle("Expert weights: lossless compression on top of quantization", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(common.RESULTS / f"{prefix}_quant.png", dpi=160)


if __name__ == "__main__":
    main()
