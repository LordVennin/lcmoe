#!/usr/bin/env python
"""Phase 1 (llama.cpp part): how much does lossless compression add on real GGUF quantized experts?

  python experiments/phase1_gguf_quants.py --quick   # 1 file, 2 tensors, ~40 MB fetched
  python experiments/phase1_gguf_quants.py           # 3 files, ~150 MB fetched each

Does NOT download whole GGUF files. For each file it fetches the header with an
HTTP range request, then a byte range from a seeded sample of expert tensors
(blk.N.ffn_{gate,up,down}_exps.weight). GGUF blocks have a fixed size, so any
block-aligned range of a tensor is valid on its own.

For each quantization type found it reports, as ratio = raw bytes / compressed:
  zstd-19 raw            zstd on the block bytes as stored
  zstd-19 fields         each field of the block (codes, scales, ...) as its own stream
  order-0 bound          sum of the order-0 entropies of the fields (codes counted as
                         single symbols of their own bit width); the limit for any
                         coder that models each field's symbols independently
plus the entropy of the quantized codes themselves, in bits per code.

Outputs (results/, prefixed phase1_gguf_quants or phase1_gguf_quants_quick): .csv, .json, _table.md, .png
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import codecs as C  # noqa: E402
from lcmoe import common  # noqa: E402

REPO_ID = "allenai/OLMoE-1B-7B-0924-GGUF"
FILES = ["olmoe-1b-7b-0924-q4_k_m.gguf", "olmoe-1b-7b-0924-q4_0.gguf", "olmoe-1b-7b-0924-q8_0.gguf"]
HEADER_BYTES = 24 << 20


def nibbles(b: np.ndarray) -> np.ndarray:
    return np.concatenate([b & 0x0F, b >> 4])


def fields(qtype: str, raw: np.ndarray) -> tuple[int, dict[str, np.ndarray], dict[str, tuple[np.ndarray, int]]]:
    """Split fixed-size blocks into fields.

    Returns (weights per block, {field: bytes}, {code field: (symbols, bits per symbol)}).
    Layouts follow ggml's block_q4_0 / block_q8_0 / block_q4_K / block_q5_K / block_q6_K structs.
    """
    if qtype == "Q4_0":      # f16 scale | 32 x 4-bit
        b = raw.reshape(-1, 18)
        return 32, {"scale": b[:, :2], "codes": b[:, 2:]}, {"codes": (nibbles(b[:, 2:].ravel()), 4)}
    if qtype == "Q8_0":      # f16 scale | 32 x int8
        b = raw.reshape(-1, 34)
        return 32, {"scale": b[:, :2], "codes": b[:, 2:]}, {"codes": (b[:, 2:].ravel(), 8)}
    if qtype == "Q4_K":      # f16 d | f16 dmin | 12 B packed 6-bit scales+mins | 256 x 4-bit
        b = raw.reshape(-1, 144)
        return 256, {"d_dmin": b[:, :4], "scales": b[:, 4:16], "codes": b[:, 16:]}, \
            {"codes": (nibbles(b[:, 16:].ravel()), 4)}
    if qtype == "Q5_K":      # f16 d | f16 dmin | 12 B scales | 32 B high bits | 128 B low nibbles
        b = raw.reshape(-1, 176)
        return 256, {"d_dmin": b[:, :4], "scales": b[:, 4:16], "codes_hi": b[:, 16:48], "codes_lo": b[:, 48:]}, \
            {"codes_lo": (nibbles(b[:, 48:].ravel()), 4)}
    if qtype == "Q6_K":      # 128 B low nibbles | 64 B high 2-bit | 16 x int8 scales | f16 d
        b = raw.reshape(-1, 210)
        ql, qh = b[:, :128], b[:, 128:192]
        # rebuild the 6-bit codes exactly as ggml's dequantize_row_q6_K does
        q = np.empty((b.shape[0], 256), np.uint8)
        for half in range(2):
            l, h = ql[:, 64 * half:64 * half + 64], qh[:, 32 * half:32 * half + 32]
            o = 128 * half
            q[:, o:o + 32] = (l[:, :32] & 0xF) | ((h & 3) << 4)
            q[:, o + 32:o + 64] = (l[:, 32:] & 0xF) | (((h >> 2) & 3) << 4)
            q[:, o + 64:o + 96] = (l[:, :32] >> 4) | (((h >> 4) & 3) << 4)
            q[:, o + 96:o + 128] = (l[:, 32:] >> 4) | (((h >> 6) & 3) << 4)
        return 256, {"codes_lo": ql, "codes_hi": qh, "scales": b[:, 192:208], "d": b[:, 208:]}, \
            {"codes(6-bit, rebuilt)": (q.ravel(), 6)}
    raise KeyError(qtype)


BLOCK = {"Q4_0": 18, "Q8_0": 34, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}


def zsize(a: np.ndarray, level=19) -> int:
    return len(zstandard.ZstdCompressor(level=level).compress(np.ascontiguousarray(a).tobytes()))


def byte_entropy_bits(a: np.ndarray) -> float:
    return C.entropy_bits(np.bincount(a.ravel(), minlength=256)) * a.size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--files", nargs="+", default=FILES)
    ap.add_argument("--tensors", type=int, default=9, help="expert tensors sampled per file")
    ap.add_argument("--sample-mb", type=float, default=16, help="bytes fetched per sampled tensor")
    ap.add_argument("--header-dir", type=Path, default=common.REPO / "cache" / "gguf-headers")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    common.set_seed(args.seed)
    from gguf import GGUFReader
    from huggingface_hub import HfFileSystem
    prefix = "phase1_gguf_quants_quick" if args.quick else "phase1_gguf_quants"
    files, n_t, sample = (args.files[:1], 2, 8e6) if args.quick else (args.files, args.tensors, args.sample_mb * 1e6)
    fs = HfFileSystem()
    args.header_dir.mkdir(parents=True, exist_ok=True)

    acc = defaultdict(lambda: defaultdict(float))   # (file, qtype) -> sums
    hists = defaultdict(lambda: None)
    fetched = 0
    for fname in files:
        remote = f"{args.repo}/{fname}"
        size = fs.info(remote)["size"]
        local = args.header_dir / fname
        if not local.exists() or local.stat().st_size != size:
            with fs.open(remote, "rb") as r, open(local, "wb") as w:
                w.write(r.read(HEADER_BYTES))
                w.truncate(size)        # sparse: only the header is really on disk
            fetched += HEADER_BYTES
        reader = GGUFReader(local)
        experts = [t for t in reader.tensors if "_exps." in t.name]
        if not experts:
            sys.exit(f"{fname}: no expert tensors found")
        if max(t.data_offset for t in reader.tensors[:1]) > size:
            sys.exit(f"{fname}: header not fully fetched")
        rng = np.random.default_rng(args.seed)
        # sample evenly across the three expert matrices
        by_kind = defaultdict(list)
        for t in experts:
            by_kind[t.name.split(".")[2]].append(t)
        picked = []
        for kind in sorted(by_kind):
            ts = by_kind[kind]
            picked += [ts[i] for i in rng.choice(len(ts), size=min(len(ts), -(-n_t // len(by_kind))), replace=False)]
        picked = picked[:n_t]
        if True:
            for t in picked:
                q = t.tensor_type.name
                if q not in BLOCK:
                    print(f"[gguf] {fname} {t.name}: type {q} not analysed, skipped")
                    continue
                bs = BLOCK[q]
                n_blocks_total = int(t.n_bytes) // bs
                n_blocks = min(n_blocks_total, int(sample // bs))
                start = int(rng.integers(0, n_blocks_total - n_blocks + 1))
                off = int(t.data_offset) + start * bs
                raw = np.frombuffer(fs.cat_file(remote, start=off, end=off + n_blocks * bs), dtype=np.uint8)
                fetched += raw.nbytes
                wpb, fl, codes = fields(q, raw)
                a = acc[(fname, q)]
                a["raw"] += raw.nbytes
                a["weights"] += n_blocks * wpb
                a["zstd_raw"] += zsize(raw)
                a["zstd_fields"] += sum(zsize(v) for v in fl.values())
                bound = 0.0
                for k, v in fl.items():
                    if k in codes:
                        continue
                    bound += byte_entropy_bits(v) if not k.startswith("codes") else 0
                    a[f"bytes_{k}"] += v.size
                    a[f"zstd_{k}"] += zsize(v)
                for k, (sym, bits) in codes.items():
                    h = np.bincount(sym, minlength=1 << bits).astype(np.int64)
                    key = (fname, q, k)
                    hists[key] = h if hists[key] is None else hists[key] + h
                    a["code_bits"] = bits
                if q == "Q5_K":   # high bits kept as bytes
                    bound += byte_entropy_bits(fl["codes_hi"])
                a["bound_other_bits"] += bound
                a["tensors"] += 1
                print(f"[gguf] {fname} {t.name} {q}: {raw.nbytes / 1e6:.1f} MB sampled", flush=True)

    rows = []
    for (fname, q), a in acc.items():
        (k, h), = [(k[2], v) for k, v in hists.items() if k[:2] == (fname, q)]
        H = C.entropy_bits(h)
        n_codes = int(h.sum())
        if q == "Q6_K":   # the rebuilt 6-bit codes replace both stored code fields
            code_bits_stored = 6 * n_codes
        else:
            code_bits_stored = a["code_bits"] * n_codes
        bound_bits = H * n_codes + a["bound_other_bits"]
        rows.append({
            "file": fname.replace("olmoe-1b-7b-0924-", "").replace(".gguf", ""), "tensor_type": q,
            "tensors": int(a["tensors"]), "sampled_mb": a["raw"] / 1e6,
            "bits_per_weight_stored": 8 * a["raw"] / a["weights"],
            "code_bits": a["code_bits"], "H_code_bits": H, "codes_share_of_bytes": code_bits_stored / (8 * a["raw"]),
            "ratio_zstd19_raw": a["raw"] / a["zstd_raw"],
            "ratio_zstd19_fields": a["raw"] / a["zstd_fields"],
            "ratio_order0_bound": 8 * a["raw"] / bound_bits,
            "bits_per_weight_at_bound": bound_bits / a["weights"],
            "code_histogram": h.tolist()})
    df = pd.DataFrame(rows)
    notes = {
        "source": f"{args.repo}; header plus a block-aligned range of up to {sample / 1e6:.0f} MB from each sampled "
                  f"expert tensor, fetched with HTTP range requests ({fetched / 1e6:.0f} MB in total, whole files not downloaded)",
        "ratio": "raw sampled bytes / compressed bytes; 1.000 = no gain",
        "zstd19_fields": "codes, scales and block constants compressed as separate streams",
        "order0_bound": "codes entropy-coded as single symbols of their bit width plus byte-wise entropy of the "
                        "other fields; no real coder was run for this column",
        "scope": "OLMoE expert tensors only. Other models and other 4-bit formats (for example Halogen's .hgn) "
                 "were not measured",
    }
    show = df.drop(columns=["code_histogram"])
    common.write_csv(f"{prefix}.csv", show, args.seed)
    common.write_json(f"{prefix}.json", {"args": {k: str(v) for k, v in vars(args).items()}, "notes": notes,
                                         "rows": df.to_dict("records")}, args.seed)
    md = ["# Lossless compression on top of GGUF quantized experts" + (" (quick)" if args.quick else "") + "\n",
          *(f"- **{k}**: {v}" for k, v in notes.items()), "", show.to_markdown(index=False, floatfmt=".3f"), ""]
    (common.RESULTS / f"{prefix}_table.md").write_text("\n".join(md))
    plot(df, prefix)
    print("\n".join(md))


def plot(df: pd.DataFrame, prefix: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, blue, grid = "#191919", "#666666", "#257de0", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})
    fig, axes = plt.subplots(1, len(df), figsize=(3.3 * len(df), 3.0), squeeze=False)
    for ax, r in zip(axes[0], df.itertuples()):
        h = np.array(r.code_histogram, dtype=float)
        ax.bar(range(len(h)), 100 * h / h.sum(), color=blue, width=0.8 if len(h) <= 64 else 1.0)
        ax.axhline(100 / len(h), color=ink2, lw=1, ls="--")
        ax.set_title(f"{r.file}: {r.tensor_type}\n{r.H_code_bits:.2f} of {int(r.code_bits)} bits, "
                     f"best case {r.ratio_order0_bound:.3f}x", loc="left", fontsize=9, color=ink)
        ax.set_xlabel("quantized code value")
        ax.grid(axis="y", color=grid, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("% of weights (dashed = uniform)")
    fig.suptitle("How evenly GGUF quantized expert weights use their code values", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(common.RESULTS / f"{prefix}.png", dpi=160)


if __name__ == "__main__":
    main()
