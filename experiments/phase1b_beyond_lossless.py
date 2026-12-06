#!/usr/bin/env python
"""Phase 1b: three ideas for getting past the lossless floor. No inference, CPU only.

Phase 1 found that lossless compression tops out at ~1.5x on BF16 and adds
~3% on top of NF4. This script tests, on the expert weights:

  Idea 1  Entropy-coded uniform quantization (ECSQ): a uniform grid with more
          than 16 levels, entropy-coded to about 4 bits/weight. Is the weight
          error lower than NF4 at the same size?
  Idea 3  Shared component across experts: are the experts of one layer
          correlated enough that base + residual would be smaller?
  Idea 4  Context modelling: does conditioning a weight's code on its
          neighbours, or on its row/column scale, lower the entropy?

  python experiments/phase1b_beyond_lossless.py --quick   # 4 tensors, layer 0, ~3 min on 4 slow cores
  python experiments/phase1b_beyond_lossless.py           # 24 tensors, layers 0,5,10,15
  python experiments/phase1b_beyond_lossless.py --tensors 96 --layers all

Outputs (results/, prefixed phase1b_ or phase1b_quick_):
  *_ecsq.csv  *_cross_expert.csv  *_context.csv  *.json  *_table.md  *_rd.png

Caveat for idea 1: the metric is relative weight MSE, a proxy. A real claim
needs perplexity on the quantized model.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phase1_compressibility import Reader, as_u16, group_of, index_tensors, layer_of  # noqa: E402

from lcmoe import codecs as C  # noqa: E402
from lcmoe import common  # noqa: E402
from lcmoe.quant import NF4  # noqa: E402

STEPS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25]
PROJS = ("gate_proj", "up_proj", "down_proj")
NB = 32  # scale buckets per axis for context modelling (quarter-octave bins)


# ---- helpers ----------------------------------------------------------------
class CondEntropy:
    """Plug-in estimate of H(X | C) from accumulated joint counts."""

    def __init__(self, n_ctx: int, n_sym: int):
        self.n_ctx, self.n_sym = n_ctx, n_sym
        self.joint = np.zeros(n_ctx * n_sym, np.int64)

    def add(self, ctx: np.ndarray, sym: np.ndarray):
        idx = ctx.astype(np.int64).ravel() * self.n_sym + sym.astype(np.int64).ravel()
        self.joint += np.bincount(idx, minlength=self.joint.size)

    def bits(self) -> float:
        j = self.joint.reshape(self.n_ctx, self.n_sym)
        return C.entropy_bits(self.joint) - C.entropy_bits(j.sum(1))

    def marginal_bits(self) -> float:
        return C.entropy_bits(self.joint.reshape(self.n_ctx, self.n_sym).sum(0))

    def cells_used(self) -> int:
        return int((self.joint > 0).sum())


def scale_bucket(rms: np.ndarray, ref: float) -> np.ndarray:
    """Quarter-octave bucket of an RMS value relative to the tensor's RMS."""
    b = np.round(4 * np.log2(np.maximum(rms, 1e-30) / ref)) + NB // 2
    return np.clip(b, 0, NB - 1).astype(np.int64)


def nf4_quant(w: np.ndarray, block: int = 64):
    x = w.reshape(-1, block)
    s = np.maximum(np.abs(x).max(axis=1, keepdims=True), 1e-12)
    codes = np.searchsorted((NF4[1:] + NF4[:-1]) / 2, (x / s).reshape(-1)).reshape(x.shape)
    return codes.reshape(w.shape), (NF4[codes] * s).reshape(w.shape)


def rowmax_quant(w: np.ndarray, qmax: int):
    s = np.maximum(np.abs(w).max(axis=1, keepdims=True), 1e-12) / qmax
    q = np.clip(np.round(w / s), -qmax, qmax)
    return q.astype(np.int64), q * s


def ecsq_quant(w: np.ndarray, step: float):
    s = np.maximum(w.std(axis=1, keepdims=True), 1e-12) * step
    q = np.clip(np.round(w / s), -127, 127)
    return q.astype(np.int64), q * s


class RD:
    """Rate/distortion accumulator for one quantizer."""

    def __init__(self, n_sym: int, side_bits: float, note: str):
        self.hist = np.zeros(n_sym, np.int64)
        self.err = self.energy = 0.0
        self.zstd_bytes = self.n = 0
        self.side_bits, self.note = side_bits, note

    def add(self, sym: np.ndarray, w: np.ndarray, deq: np.ndarray, zstd=None):
        self.hist += np.bincount(sym.ravel(), minlength=self.hist.size)
        self.err += float(((w - deq) ** 2).sum(dtype=np.float64))
        self.energy += float((w ** 2).sum(dtype=np.float64))
        self.n += w.size
        if zstd is not None:
            self.zstd_bytes += len(zstd.compress(sym.astype(np.uint8).tobytes()))

    def row(self, name: str, fixed_bits: float | None):
        H = C.entropy_bits(self.hist)
        rel = self.err / self.energy
        return {"quantizer": name, "levels_used": int((self.hist > 0).sum()),
                "fixed_bits": fixed_bits, "entropy_bits": H,
                "huffman_bits": C.huffman_bits(self.hist) / self.n,
                "zstd19_bits": 8 * self.zstd_bytes / self.n if self.zstd_bytes else None,
                "side_info_bits": self.side_bits, "rel_mse": rel,
                "snr_db": -10 * np.log10(rel), "note": self.note}


def interp(x, xs, ys):
    """Linear interpolation of ys over xs (xs sorted ascending); None if out of range."""
    if not (xs[0] <= x <= xs[-1]):
        return None
    return float(np.interp(x, xs, ys))


# ---- ideas 1 and 4: one pass over a seeded sample of expert tensors ----------
def run_sample(reader, names, steps, log):
    zstd = C.Zstd(19)
    rd = {"nf4": RD(16, 0.5, "blocks of 64, absmax; side info = fp32 absmax per block "
                             "(0.127 with bitsandbytes double quantization)")}
    rd["int4-rowmax"] = RD(16, 0.0, "uniform, 15 levels, per-row absmax")
    rd["int8-rowmax"] = RD(256, 0.0, "uniform, 255 levels, per-row absmax")
    for s in steps:
        rd[f"ecsq-{s}"] = RD(256, 0.0, f"uniform grid, step = {s} x row std, entropy-coded")

    ctx_step = min(steps, key=lambda s: abs(s - 0.35))  # the ECSQ step nearest 4 bits
    ce = {
        ("bf16 exponent", "left neighbour"): CondEntropy(256, 256),
        ("bf16 exponent", "up neighbour"): CondEntropy(256, 256),
        ("bf16 exponent", "row scale bucket"): CondEntropy(NB, 256),
        ("bf16 exponent", "column scale bucket"): CondEntropy(NB, 256),
        ("bf16 exponent", "row x column scale buckets"): CondEntropy(NB * NB, 256),
        ("nf4 code", "left neighbour"): CondEntropy(16, 16),
        ("nf4 code", "up neighbour"): CondEntropy(16, 16),
        ("nf4 code", "position in block of 64"): CondEntropy(64, 16),
        ("nf4 code", "column scale bucket"): CondEntropy(NB, 16),
        (f"ecsq-{ctx_step} code", "left neighbour"): CondEntropy(256, 256),
        (f"ecsq-{ctx_step} code", "up neighbour"): CondEntropy(256, 256),
        (f"ecsq-{ctx_step} code", "column scale bucket"): CondEntropy(NB, 256),
    }
    per_tensor_H = defaultdict(list)

    for i, n in enumerate(names):
        t = reader.get(n)
        w = t.float().numpy()
        rows, cols = w.shape
        exp = ((as_u16(t) >> 7) & 0xFF).reshape(rows, cols).astype(np.int64)

        codes, deq = nf4_quant(w)
        rd["nf4"].add(codes, w, deq, zstd)
        q, deq = rowmax_quant(w, 7)
        rd["int4-rowmax"].add(q + 8, w, deq, zstd)
        q, deq = rowmax_quant(w, 127)
        rd["int8-rowmax"].add(q + 128, w, deq, zstd)
        ecsq_ctx = None
        for s in steps:
            q, deq = ecsq_quant(w, s)
            rd[f"ecsq-{s}"].add(q + 128, w, deq, zstd)
            if s == ctx_step:
                ecsq_ctx = q + 128

        ref = float(np.sqrt((w ** 2).mean()))
        rb = np.broadcast_to(scale_bucket(np.sqrt((w ** 2).mean(1)), ref)[:, None], w.shape)
        cb = np.broadcast_to(scale_bucket(np.sqrt((w ** 2).mean(0)), ref)[None, :], w.shape)
        pos = np.broadcast_to((np.arange(w.size) % 64).reshape(w.shape), w.shape)
        for sym_name, sym in (("bf16 exponent", exp), ("nf4 code", codes),
                              (f"ecsq-{ctx_step} code", ecsq_ctx)):
            ce[(sym_name, "left neighbour")].add(sym[:, :-1], sym[:, 1:])
            ce[(sym_name, "up neighbour")].add(sym[:-1, :], sym[1:, :])
            if (sym_name, "row scale bucket") in ce:
                ce[(sym_name, "row scale bucket")].add(rb, sym)
                ce[(sym_name, "row x column scale buckets")].add(rb * NB + cb, sym)
            ce[(sym_name, "column scale bucket")].add(cb, sym)
            per_tensor_H[sym_name].append(C.entropy_bits(np.bincount(sym.ravel())))
        ce[("nf4 code", "position in block of 64")].add(pos, codes)
        log(f"[sample] {i + 1}/{len(names)} tensors")

    rd_rows = [rd["nf4"].row("nf4", 4), rd["int4-rowmax"].row("int4-rowmax", 4),
               rd["int8-rowmax"].row("int8-rowmax", 8)]
    rd_rows += [rd[f"ecsq-{s}"].row(f"ecsq-{s}", None) for s in steps]

    ctx_rows = []
    for (sym, ctx), c in ce.items():
        base = ce[(sym, "left neighbour")].marginal_bits() if ctx != "left neighbour" else c.marginal_bits()
        h = c.bits()
        ctx_rows.append({"symbol": sym, "context": ctx, "H_order0_bits": base, "H_conditional_bits": h,
                         "gain_bits": base - h, "gain_pct": 100 * (base - h) / base,
                         "contexts_x_symbols_used": c.cells_used()})
    for sym, hs in per_tensor_H.items():
        base = ce[(sym, "left neighbour")].marginal_bits()
        h = float(np.mean(hs))
        ctx_rows.append({"symbol": sym, "context": "per-tensor table (vs one global table)",
                         "H_order0_bits": base, "H_conditional_bits": h, "gain_bits": base - h,
                         "gain_pct": 100 * (base - h) / base, "contexts_x_symbols_used": None})
    return pd.DataFrame(rd_rows), pd.DataFrame(ctx_rows).sort_values(["symbol", "gain_bits"],
                                                                     ascending=[True, False])


# ---- idea 3: cross-expert structure ------------------------------------------
def run_cross_expert(reader, index, layers, log):
    rows = []
    for layer in layers:
        for proj in PROJS:
            names = sorted((n for n in index if f"layers.{layer}.mlp.experts." in n and f".{proj}." in n),
                           key=lambda n: int(n.split(".experts.")[1].split(".")[0]))
            if len(names) < 2:
                continue
            ts = [reader.get(n) for n in names]
            X = torch.stack([t.float().reshape(-1) for t in ts])            # [E, P]
            E = X.shape[0]
            G = (X @ X.T).double().numpy()                                   # Gram matrix
            norms = np.sqrt(np.diag(G))
            cos = G / np.outer(norms, norms)
            off = cos[~np.eye(E, dtype=bool)]
            total = float(np.trace(G))
            mean_energy = float(G.sum()) / E                                 # E * ||mean expert||^2
            eig = np.sort(np.linalg.eigvalsh(G))[::-1]
            # lossless check: does another expert's exponent at the same position help?
            ce = CondEntropy(256, 256)
            exps = [((as_u16(t) >> 7) & 0xFF).astype(np.int64) for t in ts]
            for e in range(E):
                ce.add(exps[(e + 1) % E], exps[e])
            rows.append({
                "layer": layer, "proj": proj, "experts": E,
                "cos_mean_offdiag": float(off.mean()), "cos_max_abs_offdiag": float(np.abs(off).max()),
                "var_explained_by_mean_expert": mean_energy / total,
                "var_top1_component": float(eig[0] / total), "var_top8_components": float(eig[:8].sum() / total),
                "independent_baseline_top1": 1 / E, "independent_baseline_top8": 8 / E,
                "H_exponent_bits": ce.marginal_bits(), "H_exponent_given_other_expert": ce.bits(),
                "gain_bits": ce.marginal_bits() - ce.bits()})
            del X, ts, exps
            log(f"[cross-expert] layer {layer} {proj}")
    return pd.DataFrame(rows)


# ---- reporting ---------------------------------------------------------------
def ecsq_verdict(rd: pd.DataFrame) -> dict:
    e = rd[rd.quantizer.str.startswith("ecsq")].sort_values("huffman_bits")
    nf4 = rd[rd.quantizer == "nf4"].iloc[0]
    bits, logmse = e.huffman_bits.to_numpy(), np.log2(e.rel_mse.to_numpy())
    # bits needed by ECSQ to match NF4's error (rel_mse falls as bits rise, so flip for np.interp)
    bits_at_nf4_mse = interp(np.log2(nf4.rel_mse), logmse[::-1], bits[::-1])
    v = {"nf4_rel_mse": float(nf4.rel_mse), "nf4_code_bits": 4.0,
         "nf4_entropy_coded_bits": float(nf4.huffman_bits),
         "ecsq_bits_to_match_nf4_mse": bits_at_nf4_mse}
    for target, label in ((4.0, "4.0"), (float(nf4.huffman_bits), "nf4_entropy_coded")):
        lm = interp(target, bits, logmse)
        v[f"ecsq_mse_reduction_at_{label}_bits"] = float(nf4.rel_mse / 2 ** lm) if lm is not None else None
    if bits_at_nf4_mse is not None:
        v["bits_saved_vs_nf4_at_equal_mse"] = 4.0 - bits_at_nf4_mse
        v["size_reduction_pct_vs_nf4_at_equal_mse"] = 100 * (4.0 - bits_at_nf4_mse) / 4.0
    return v


def plot(rd: pd.DataFrame, prefix: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, blue, orange, grid = "#191919", "#666666", "#257de0", "#f47230", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})
    fig, ax = plt.subplots(figsize=(7, 4.4))
    e = rd[rd.quantizer.str.startswith("ecsq")].sort_values("huffman_bits")
    ax.plot(e.huffman_bits, e.rel_mse, color=blue, lw=2, marker="o", ms=5,
            label="uniform grid + Huffman (ECSQ), step swept")
    fixed = rd[rd.quantizer.isin(["nf4", "int4-rowmax"])]
    ax.scatter(fixed.fixed_bits, fixed.rel_mse, color=orange, s=48, zorder=3, edgecolor="white", lw=1.5,
               label="fixed 4-bit formats")
    for _, r in fixed.iterrows():
        ax.annotate(r.quantizer, (r.fixed_bits, r.rel_mse), xytext=(7, 4), textcoords="offset points", color=ink)
    ax.set_yscale("log")
    ax.set_xlim(2.4, 5.6)
    vis = pd.concat([e[(e.huffman_bits > 2.4) & (e.huffman_bits < 5.6)].rel_mse, fixed.rel_mse])
    ax.set_ylim(vis.min() / 1.6, vis.max() * 1.6)
    ax.set_xlabel("bits per weight (codes; scales excluded)")
    ax.set_ylabel("relative weight MSE (lower is better)")
    ax.set_title("Expert weights: error vs size, entropy-coded uniform grid against NF4", loc="left", fontsize=10.5)
    ax.grid(color=grid, lw=0.6, which="both"); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(common.RESULTS / f"{prefix}_rd.png", dpi=160)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--tensors", type=int, default=24, help="expert tensors sampled for ideas 1 and 4")
    ap.add_argument("--layers", default="0,5,10,15", help="layers for idea 3, comma-separated or 'all'")
    ap.add_argument("--quick", action="store_true", help="4 tensors, layer 0 only")
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    common.set_seed(args.seed)
    prefix = "phase1b_quick" if args.quick else "phase1b"
    t0 = time.time()

    def log(msg):
        print(f"{msg}, {time.time() - t0:.0f}s", flush=True)

    index = index_tensors(args.model_dir)
    reader = Reader(index)
    expert_names = sorted(n for n in index if group_of(n) == "expert")
    all_layers = sorted({layer_of(n) for n in expert_names})
    layers = [0] if args.quick else all_layers if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    layers = [l for l in layers if l in all_layers]
    rng = np.random.default_rng(args.seed)
    sample = list(rng.choice(expert_names, size=min(4 if args.quick else args.tensors, len(expert_names)),
                             replace=False))

    rd, ctx = run_sample(reader, sample, STEPS, log)
    cross = run_cross_expert(reader, index, layers, log)
    verdict = ecsq_verdict(rd)

    notes = {
        "sample": f"ideas 1 and 4: {len(sample)} expert tensors, seeded; idea 3: layers {layers}, all experts",
        "idea 1": "bits are per weight for the codes. huffman_bits is the exact size of one global Huffman "
                  "table; zstd19_bits is measured on one byte per code. side_info_bits is the extra cost of "
                  "scales (ECSQ and row-max formats: one 16-bit scale per row, under 0.02 bits). "
                  "Error is relative weight MSE, a proxy for model quality",
        "idea 3": "var_* are fractions of total energy; compare with the independent_baseline columns. "
                  "Similarity up to a permutation of neurons is not tested",
        "idea 4": "plug-in conditional entropies from joint counts; with few samples they are biased low "
                  "(they overstate the gain), most for contexts with many cells",
    }
    common.write_csv(f"{prefix}_ecsq.csv", rd, args.seed)
    common.write_csv(f"{prefix}_context.csv", ctx, args.seed)
    common.write_csv(f"{prefix}_cross_expert.csv", cross, args.seed)
    common.write_json(f"{prefix}.json", {
        "args": {k: str(v) for k, v in vars(args).items()}, "notes": notes, "sampled_tensors": sample,
        "ecsq_verdict": verdict,
        "ecsq": rd.where(rd.notna(), None).to_dict("records"),
        "context": ctx.where(ctx.notna(), None).to_dict("records"),
        "cross_expert": cross.to_dict("records")}, args.seed)

    md = [f"# Phase 1b results ({'quick' if args.quick else 'full'})\n",
          *(f"- **{k}**: {v}" for k, v in notes.items()), "",
          "## Idea 1: entropy-coded uniform quantization vs NF4\n",
          rd.drop(columns=["note"]).to_markdown(index=False, floatfmt=".4f"), "",
          "Summary:\n", *(f"- {k}: {v if v is None else round(v, 4)}" for k, v in verdict.items()), "",
          "## Idea 3: structure shared across experts\n", cross.to_markdown(index=False, floatfmt=".4f"), "",
          "## Idea 4: context modelling\n", ctx.to_markdown(index=False, floatfmt=".4f"), ""]
    (common.RESULTS / f"{prefix}_table.md").write_text("\n".join(md))
    plot(rd, prefix)
    print("\n".join(md))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
