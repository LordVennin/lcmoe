#!/usr/bin/env python
"""Convert a trace written by experiments/llama_cpp_trace/moe-trace.cpp into the Phase 2 trace format.

  python experiments/phase2_import_llama_trace.py cache/traces/trace_flashnext.bin --tag flashnext \\
      --model "Qwen3.8-Flash-Next UD-Q4_K_XL (huihui abliterated v2), llama.cpp 918fe468d, Strix Halo"

The prompts are the 300 of phase2_trace.py in the same order (75 per category),
so prompt p belongs to category p // per_category.

Outputs: results/phase2_<tag>_traces.npz, results/phase2_<tag>_trace.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import common  # noqa: E402

CATEGORIES = ("code", "math", "prose", "chat")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--per-category", type=int, default=75)
    ap.add_argument("--n-experts", type=int, default=512)
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    d = np.fromfile(args.trace, dtype="<i4")
    recs, o = {}, 0
    while o < len(d):
        p, layer, k, n = d[o:o + 4]
        recs[(int(p), int(layer))] = d[o + 4:o + 4 + k * n].reshape(n, k)
        o += 4 + k * n
    assert o == len(d), "truncated trace"
    n_prompts = max(p for p, _ in recs) + 1
    n_layers = max(l for _, l in recs) + 1
    assert len(recs) == n_prompts * n_layers, "missing records"
    idx, pid, cat = [], [], []
    for p in range(n_prompts):
        a = np.stack([recs[(p, l)] for l in range(n_layers)], 1)  # [tokens, layers, k]
        assert a.min() >= 0 and a.max() < args.n_experts
        assert all(len(set(row)) == a.shape[2] for row in a[0]), "duplicate experts in a selection"
        idx.append(a.astype(np.uint16))
        pid.append(np.full(len(a), p, np.int32))
        cat.append(np.full(len(a), p // args.per_category, np.uint8))
    idx, pid, cat = np.concatenate(idx), np.concatenate(pid), np.concatenate(cat)
    np.savez_compressed(common.RESULTS / f"phase2_{args.tag}_traces.npz", idx=idx, prompt_id=pid, category=cat,
                        categories=np.array(CATEGORIES), n_experts=args.n_experts)
    per_cat = {c: int((cat == i).sum()) for i, c in enumerate(CATEGORIES)}
    common.write_json(f"phase2_{args.tag}_trace.json", {
        "args": {k: str(v) for k, v in vars(args).items()}, "model": args.model,
        "note": "env below is the machine that converted the trace, not the one that produced it",
        "shape": list(idx.shape), "tokens": int(len(idx)), "tokens_per_category": per_cat}, args.seed)
    print(idx.shape, per_cat)


if __name__ == "__main__":
    main()
