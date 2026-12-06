#!/usr/bin/env python
"""Survey a model on the Hugging Face Hub without downloading it: would it fit in memory, compressed?

  python experiments/remote_model_survey.py                       # Qwen/Qwen3.8-Flash-Next
  python experiments/remote_model_survey.py --quick               # fewer, smaller samples
  python experiments/remote_model_survey.py --repo ORG/NAME --budget-gb 128

Reads only safetensors headers (parameter counts per tensor group) and a few
16 MB byte ranges of BF16 tensors (to measure the lossless ratio on this
model's own weights), plus file sizes of GGUF quantizations if --gguf-repo is
given. Fetches about 150 MB; nothing is kept on disk.

Outputs (results/, prefixed survey_<name>[_quick]): .csv, .json, _table.md, .png
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import codecs as C  # noqa: E402
from lcmoe import common  # noqa: E402


def group_of(name: str) -> str:
    if "mlp.experts." in name:
        return "expert FFN"
    if "ngram_embedding" in name:
        return "n-gram embedding table"
    if "embed_tokens" in name or name.startswith("lm_head"):
        return "token embeddings"
    if "visual" in name or "vision" in name:
        return "vision"
    return "everything else"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="Qwen/Qwen3.8-Flash-Next")
    ap.add_argument("--gguf-repo", default="ggml-org/Qwen3.8-Flash-Next-GGUF")
    ap.add_argument("--budget-gb", type=float, default=128, help="memory of the target machine")
    ap.add_argument("--samples", type=int, default=3, help="16 MB samples per tensor group")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    common.set_seed(args.seed)
    from huggingface_hub import HfApi, HfFileSystem
    api, fs = HfApi(), HfFileSystem()
    short = args.repo.split("/")[-1].lower().replace(".", "")
    prefix = f"survey_{short}" + ("_quick" if args.quick else "")
    n_samples, sample_bytes = (1, 4 << 20) if args.quick else (args.samples, 16 << 20)

    # ---- parameter counts per group, from headers only -----------------------
    md = api.get_safetensors_metadata(args.repo)
    params, tensors, where = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    for fname, fm in md.files_metadata.items():
        for name, t in fm.tensors.items():
            g = group_of(name)
            params[g] += int(np.prod(t.shape)) if t.shape else 1
            tensors[g] += 1
            if t.dtype == "BF16" and int(np.prod(t.shape)) * 2 >= sample_bytes:
                where[g].append((fname, name))
    config = json.loads(fs.cat_file(f"{args.repo}/config.json"))
    text = config.get("text_config", config)
    moe = {k: text.get(k) for k in ("num_hidden_layers", "num_experts", "num_experts_per_tok",
                                    "hidden_size", "moe_intermediate_size")}

    # ---- lossless ratio on sampled byte ranges ------------------------------
    rng = np.random.default_rng(args.seed)
    bs, fsplit = C.TensorCodec("bytesplit", C.Zstd(19)), C.TensorCodec("fieldsplit", C.Zstd(19))
    headers = {}

    def header(fname):
        if fname not in headers:
            path = f"{args.repo}/{fname}"
            n = struct.unpack("<Q", fs.cat_file(path, start=0, end=8))[0]
            headers[fname] = (8 + n, json.loads(fs.cat_file(path, start=8, end=8 + n)))
        return headers[fname]

    rows = []
    for g in sorted(params, key=params.get, reverse=True):
        raw = c_bs = c_fs = 0
        hist = np.zeros(65536, np.int64)
        cands = where.get(g, [])
        for i in rng.permutation(len(cands))[:n_samples]:
            fname, name = cands[i]
            base, hdr = header(fname)
            a, b = hdr[name]["data_offsets"]
            off = int(rng.integers(0, (b - a - sample_bytes) // 2 + 1)) * 2
            u16 = np.frombuffer(fs.cat_file(f"{args.repo}/{fname}", start=base + a + off,
                                            end=base + a + off + sample_bytes), dtype=np.uint16)
            raw += u16.nbytes
            c_bs += sum(map(len, bs.compress(u16)))
            c_fs += sum(map(len, fsplit.compress(u16)))
            hist += np.bincount(u16, minlength=65536)
            print(f"[survey] sampled {name}", flush=True)
        gb = params[g] * 2 / 1e9
        r = {"group": g, "tensors": tensors[g], "params_b": params[g] / 1e9, "bf16_gb": gb,
             "sampled_mb": raw / 1e6}
        if raw:
            r.update({"ratio_bytesplit_zstd19": raw / c_bs, "ratio_fieldsplit_zstd19": raw / c_fs,
                      "order0_bound_ratio": 16 / C.entropy_bits(hist),
                      "H_exponent_bits": C.entropy_bits(C.field_hists(hist)["exponent"]),
                      "compressed_gb": gb * c_bs / raw})
        else:
            r["compressed_gb"] = gb  # too small to sample: counted uncompressed
        rows.append(r)
    df = pd.DataFrame(rows)
    total_bf16, total_comp = df.bf16_gb.sum(), df.compressed_gb.sum()

    # ---- GGUF quantization sizes, for comparison ----------------------------
    quants = {}
    if args.gguf_repo:
        info = api.model_info(args.gguf_repo, files_metadata=True)
        for s in info.siblings:
            m = re.match(r"(?:.*/)?" + re.escape(args.repo.split("/")[-1]) + r"-(.+?)-\d{5}-of-\d{5}\.gguf$", s.rfilename)
            if m:
                quants[m.group(1)] = quants.get(m.group(1), 0) + (s.size or 0) / 1e9
    layout = [("BF16, as published", total_bf16), ("BF16, lossless (bytesplit+zstd-19)", total_comp)]
    layout += [(f"GGUF {q}", gb) for q, gb in sorted(quants.items(), key=lambda kv: -kv[1])]
    fit = pd.DataFrame([{"format": k, "size_gb": v, "fits_in_budget": v <= args.budget_gb,
                         "times_budget": v / args.budget_gb} for k, v in layout])

    notes = {
        "source": f"{args.repo}: safetensors headers for parameter counts; {n_samples} x {sample_bytes >> 20} MB "
                  "byte ranges per tensor group for ratios. The model was not downloaded or run",
        "compressed_gb": "group size x the bytesplit+zstd-19 ratio measured on that group's samples; "
                         "groups too small to sample are counted uncompressed",
        "budget": f"{args.budget_gb:.0f} GB is the machine's total memory; the OS, context and working "
                  "buffers also come out of it, so 'fits' here is optimistic",
        "gguf sizes": f"file sizes listed by {args.gguf_repo}; not measured here",
        "moe": json.dumps(moe),
    }
    common.write_csv(f"{prefix}.csv", df, args.seed)
    common.write_json(f"{prefix}.json", {"args": {k: str(v) for k, v in vars(args).items()}, "notes": notes,
                                         "groups": df.where(df.notna(), None).to_dict("records"),
                                         "formats": fit.to_dict("records"), "config_moe": moe}, args.seed)
    out = [f"# Survey of {args.repo}" + (" (quick)" if args.quick else "") + "\n",
           *(f"- **{k}**: {v}" for k, v in notes.items()), "",
           "## Parameters and lossless ratio by tensor group\n", df.to_markdown(index=False, floatfmt=".3f"), "",
           f"Total: {total_bf16:.1f} GB as BF16, {total_comp:.1f} GB losslessly compressed "
           f"({total_bf16 / total_comp:.3f}x).", "",
           f"## Size against a {args.budget_gb:.0f} GB machine\n", fit.to_markdown(index=False, floatfmt=".2f"), ""]
    (common.RESULTS / f"{prefix}_table.md").write_text("\n".join(out))
    plot(fit, args.budget_gb, args.repo, prefix)
    print("\n".join(out))


def plot(fit: pd.DataFrame, budget: float, repo: str, prefix: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, blue, grid = "#191919", "#666666", "#257de0", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink})
    d = fit.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(d) + 1.5))
    ax.barh(d.format, d.size_gb, color=blue, height=0.6)
    for y, r in enumerate(d.itertuples()):
        ax.text(r.size_gb, y, f"  {r.size_gb:.0f} GB", va="center", fontsize=8, color=ink)
    ax.axvline(budget, color=ink, lw=1, ls="--")
    ax.text(budget, len(d) - 0.35, f" {budget:.0f} GB of memory", fontsize=8, color=ink, va="bottom")
    ax.set_xlim(0, d.size_gb.max() * 1.12)
    ax.set_ylim(-0.6, len(d) + 0.1)
    ax.set_xlabel("size of the weights, GB")
    ax.grid(axis="x", color=grid, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    fig.suptitle(f"{repo}: weight size by format", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(common.RESULTS / f"{prefix}.png", dpi=160)


if __name__ == "__main__":
    main()
