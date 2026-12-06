#!/usr/bin/env python
"""Phase 2, step 2: analyse routing traces and simulate a cache of decompressed experts.

  python experiments/phase2_analyze.py --quick   # uses results/phase2_quick_traces.npz
  python experiments/phase2_analyze.py           # uses results/phase2_traces.npz (under a minute, CPU only)
  python experiments/phase2_analyze.py --tag flashnext --model-name "Qwen3.8-Flash-Next (Q4)" --expert-mb 9.83

Needs the traces from phase2_trace.py. Prompts are split in two halves by a
seeded shuffle: "train" is used only to fit things that must not see the test
data (the fixed hot set, the layer-to-layer predictor); everything is reported
on "test".

  usage      how unevenly experts are used, overall and per category
  reuse      share of a token's experts already used by the previous W tokens
  predict    does layer N's choice predict layer N+1's?
  cache      hit rate of a cache holding k decompressed experts (of all
             layers x experts), token by token as in generation:
             LRU, LFU, a fixed set of the most used experts, and the
             best possible policy (Belady, needs the future) as a bound

Outputs (results/, prefixed phase2_ or phase2_quick_):
  usage.csv  reuse.csv  predict.csv  cache.csv  analysis.json  table.md
  cache.png  usage.png
"""
from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import common  # noqa: E402

EXPERT_MB = 12.58          # one OLMoE expert, BF16 (3 x 2048 x 1024 x 2 bytes)
RATIO = 1.495              # bytesplit + zstd-19, measured in Phase 1
FETCH_MS = {"zstd, 8 CPU threads": 2.0, "nvCOMP ANS on GPU": 0.8}  # warm fetch per expert, store_mmap results
WINDOWS = (1, 4, 16, 64)


# ---- cache policies ----------------------------------------------------------
def sim_lru(stream, cap):
    c, hits = OrderedDict(), 0
    for e in stream:
        if e in c:
            hits += 1
            c.move_to_end(e)
        else:
            if len(c) >= cap:
                c.popitem(last=False)
            c[e] = None
    return hits


def sim_lfu(stream, cap, n):
    """Evicts the cached expert with the fewest uses so far (counts kept after eviction); ties: least recent."""
    big = np.iinfo(np.int64).max
    key, count, cached, size, hits = np.full(n, big), [0] * n, [False] * n, 0, 0
    for t, e in enumerate(stream):
        count[e] += 1
        if cached[e]:
            hits += 1
        else:
            if size >= cap:
                v = int(key.argmin())
                cached[v], key[v] = False, big
            else:
                size += 1
            cached[e] = True
        key[e] = (count[e] << 32) | t
    return hits


def sim_belady(stream, nxt, cap, n):
    """Evicts the cached expert whose next use is furthest away. Needs the future: an upper bound."""
    nu, cached, size, hits = np.full(n, -1, np.int64), [False] * n, 0, 0
    for e, x in zip(stream, nxt):
        if cached[e]:
            hits += 1
        else:
            if size >= cap:
                v = int(nu.argmax())
                cached[v], nu[v] = False, -1
            else:
                size += 1
            cached[e] = True
        nu[e] = x
    return hits


def next_use(stream: np.ndarray) -> np.ndarray:
    nxt, last = np.empty(len(stream), np.int64), {}
    far = len(stream) + 1
    for i in range(len(stream) - 1, -1, -1):
        e = stream[i]
        nxt[i] = last.get(e, far)
        last[e] = i
    return nxt


_S = {}


def _job(a):
    policy, cap = a
    s, n = _S["stream"], _S["n"]
    h = sim_lru(s, cap) if policy == "LRU" else sim_lfu(s, cap, n) if policy == "LFU" else \
        sim_belady(s, _S["nxt"], cap, n)
    return policy, cap, h / len(s)


# ---- analyses ----------------------------------------------------------------
def onehot(idx_l, E):
    """One layer at a time ([tokens, k] -> [tokens, E]), to keep memory small for models with many experts."""
    m = np.zeros((idx_l.shape[0], E), np.float32)
    np.put_along_axis(m, idx_l.astype(np.int64), 1, axis=1)
    return m


def usage(idx, cat, cats, E):
    T, L, K = idx.shape
    rows = []
    for name, sel in [("all", np.ones(T, bool))] + [(c, cat == i) for i, c in enumerate(cats)]:
        cnt = np.stack([np.bincount(idx[sel, l].ravel(), minlength=E) for l in range(L)])  # [L, E]
        share = np.sort(cnt / cnt.sum(1, keepdims=True), axis=1)[:, ::-1]
        cum = share.cumsum(1)
        g = np.sort(cnt.ravel())[::-1].cumsum() / cnt.sum()
        p = cnt / cnt.sum(1, keepdims=True)
        H = -(np.where(p > 0, p * np.log2(np.maximum(p, 1e-30)), 0)).sum(1)
        rows.append({"category": name, "tokens": int(sel.sum()),
                     "share_top8_per_layer": cum[:, 7].mean(), "share_top16_per_layer": cum[:, 15].mean(),
                     "share_top32_per_layer": cum[:, 31].mean(),
                     "uniform_top8": 8 / E, "uniform_top16": 16 / E, "uniform_top32": 32 / E,
                     "effective_experts_per_layer": float((2 ** H).mean()),
                     "experts_never_used": int((cnt == 0).sum()), "experts_used": int((cnt > 0).sum()),
                     **{f"experts_for_{q}pct_of_uses": int(np.searchsorted(g, q / 100) + 1) for q in (50, 80, 90, 95, 99)}})
    all_cnt = np.stack([np.bincount(idx[:, l].ravel(), minlength=E) for l in range(L)])
    return pd.DataFrame(rows), all_cnt


def reuse(idx, pid, E, rng):
    T, L, K = idx.shape
    perm = rng.permutation(T)
    rows = []
    for l in range(L):
        m = onehot(idx[:, l], E)
        mp = m[perm]
        seen, base, done = np.zeros_like(m), np.zeros_like(m), 0
        for W in WINDOWS:
            for d in range(done + 1, W + 1):
                same = np.zeros(T, bool)
                same[d:] = pid[d:] == pid[:-d]
                seen[d:] = np.maximum(seen[d:], m[:-d] * same[d:, None])
                base[d:] = np.maximum(base[d:], mp[:-d])
            done = W
            ok = np.zeros(T, bool)
            ok[W:] = pid[W:] == pid[:-W]                     # only tokens with a full window behind them
            rows.append({"window_tokens": W, "layer": l, "reused_share": (m * seen).sum(1)[ok].mean() / K,
                         "shuffled_baseline": (m * base).sum(1)[W:].mean() / K})
    return pd.DataFrame(rows).sort_values(["window_tokens", "layer"])


def predict(idx, pid, train, E):
    tr, te = train[pid], ~train[pid]
    T, L, K = idx.shape
    rows = []
    for l in range(L - 1):
        m0, m1 = onehot(idx[:, l], E), onehot(idx[:, l + 1], E)
        a, b = m0[tr], m1[tr]
        P = (a.T @ b) / np.maximum(a.sum(0)[:, None], 1)     # P(e in layer l+1 | f in layer l)
        score = m0[te] @ P
        truth = m1[te]
        freq_order = np.argsort(-b.sum(0))
        r = {"layer_pair": f"{l}->{l + 1}"}
        for n in (K, 2 * K, 4 * K):
            top = np.argpartition(-score, n - 1, axis=1)[:, :n]
            r[f"recall_predicted_{n}"] = np.take_along_axis(truth, top, 1).sum(1).mean() / K
            r[f"recall_most_used_{n}"] = truth[:, freq_order[:n]].sum(1).mean() / K
            r[f"chance_{n}"] = n / E
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", help="analyse results/phase2_<tag>_traces.npz (a trace of another model)")
    ap.add_argument("--model-name", default="OLMoE")
    ap.add_argument("--expert-mb", type=float, default=EXPERT_MB, help="size of one expert as BF16")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    common.set_seed(args.seed)
    prefix = f"phase2_{args.tag}" if args.tag else "phase2_quick" if args.quick else "phase2"
    expert_mb = args.expert_mb
    fetch_ms = {} if args.tag else FETCH_MS      # fetch times were measured for OLMoE experts only
    z = np.load(common.RESULTS / f"{prefix}_traces.npz")
    idx, pid, cat, cats = z["idx"], z["prompt_id"], z["category"], [str(c) for c in z["categories"]]
    T, L, K = idx.shape
    E = int(z["n_experts"]) if "n_experts" in z else 64
    N = L * E
    rng = np.random.default_rng(args.seed)
    n_prompts = int(pid.max()) + 1
    order = rng.permutation(n_prompts)               # mixed order of prompts, as a server would see them
    train = np.zeros(n_prompts, bool)
    train[order[: n_prompts // 2]] = True
    test_order = [p for p in order if not train[p]]

    use_df, _ = usage(idx, cat, cats, E)
    reuse_df = reuse(idx, pid, E, rng)
    pred_df = predict(idx, pid, train, E)

    # ---- cache simulation on the test half -----------------------------------
    gid = idx.astype(np.int64) + (np.arange(L) * E)[None, :, None]       # global expert id
    starts = {p: np.flatnonzero(pid == p) for p in range(n_prompts)}
    tok_order = np.concatenate([starts[p] for p in test_order])
    stream = gid[tok_order].reshape(-1)
    train_cnt = np.bincount(gid[train[pid]].ravel(), minlength=N)
    hot = np.argsort(-train_cnt)
    breakeven = int(N * (1 - 1 / RATIO))
    caps = sorted({L * K, breakeven} | {int(N * f) for f in (.2, .25, .4, .5, .6, .75, .9)}
                  | ({int(N * f) for f in (.05, .1, .15)} if L * K < N * .05 else set()))
    _S.update(stream=stream.tolist(), n=N, nxt=next_use(stream).tolist())
    with ProcessPoolExecutor(args.workers) as ex:    # fork: workers inherit _S
        res = list(ex.map(_job, [(p, c) for p in ("LRU", "LFU", "Belady") for c in caps]))
    for c in caps:
        res.append(("fixed hot set", c, float(np.isin(stream, hot[:c]).mean())))
    raw_gb = N * expert_mb / 1e3
    rows = []
    for policy, c, hr in res:
        mem = raw_gb / RATIO + c * expert_mb / 1e3
        r = {"policy": policy, "cache_experts": c, "cache_pct_of_experts": 100 * c / N,
             "cache_gb": c * expert_mb / 1e3, "hit_rate": hr, "misses_per_token": (1 - hr) * L * K,
             "total_expert_memory_gb": mem, "saved_vs_uncompressed_gb": raw_gb - mem}
        r.update({f"ms_per_token_{k}": (1 - hr) * L * K * v for k, v in fetch_ms.items()})
        rows.append(r)
    cache_df = pd.DataFrame(rows).sort_values(["policy", "cache_experts"])

    # LRU at break-even, one category at a time (a workload of a single kind)
    by_cat = {}
    for ci, c in enumerate(cats):
        ps = [p for p in test_order if cat[starts[p][0]] == ci]
        s = gid[np.concatenate([starts[p] for p in ps])].reshape(-1).tolist()
        by_cat[c] = sim_lru(s, breakeven) / len(s)

    notes = {
        "traces": f"{T} tokens, {n_prompts} prompts, {L} layers x {E} experts, {K} per token; "
                  f"test half: {len(tok_order)} tokens",
        "cache unit": f"one expert of one layer ({expert_mb} MB as BF16); {N} in total",
        "request order": "token by token, layer by layer, as in generation with batch size 1; prompts in a "
                         "seeded mixed order; the cache is not cleared between prompts",
        "break-even": f"with all experts compressed at {RATIO}x and k decompressed copies cached, memory equals the "
                      f"uncompressed model at k = {breakeven} ({100 * breakeven / N:.0f}% of experts)",
        "ms_per_token": f"misses per token x warm fetch time per expert from Phase 1 ({fetch_ms}); "
                        "not measured during inference" if fetch_ms else "not estimated for this model",
        "LFU": "counts every use so far, including while not cached",
        "Belady": "evicts the expert needed furthest in the future; not realisable, shown as the upper bound",
        "fixed hot set": "the k most used experts on the train half, never changed",
        "reuse baseline": "the same measurement after shuffling tokens across prompts",
    }
    common.write_csv(f"{prefix}_usage.csv", use_df, args.seed)
    common.write_csv(f"{prefix}_reuse.csv", reuse_df, args.seed)
    common.write_csv(f"{prefix}_predict.csv", pred_df, args.seed)
    common.write_csv(f"{prefix}_cache.csv", cache_df, args.seed)
    reuse_w = reuse_df.groupby("window_tokens")[["reused_share", "shuffled_baseline"]].mean().reset_index()
    pred_mean = pred_df.drop(columns="layer_pair").mean().to_dict()
    common.write_json(f"{prefix}_analysis.json", {
        "args": {k: str(v) for k, v in vars(args).items()}, "notes": notes, "breakeven_experts": breakeven,
        "usage": use_df.to_dict("records"), "reuse_by_window": reuse_w.to_dict("records"),
        "predict_mean": pred_mean, "lru_hit_rate_at_breakeven_by_category": by_cat,
        "cache": cache_df.to_dict("records")}, args.seed)
    piv = cache_df.pivot(index=["cache_experts", "cache_pct_of_experts", "total_expert_memory_gb"],
                         columns="policy", values="hit_rate").reset_index()
    lru = cache_df[cache_df.policy == "LRU"].drop(columns=["policy"])
    md = [f"# Phase 2 results ({'quick' if args.quick else 'full'})\n", *(f"- **{k}**: {v}" for k, v in notes.items()),
          "", "## Expert usage\n", use_df.to_markdown(index=False, floatfmt=".3f"), "",
          "## Reuse across consecutive tokens (mean over layers)\n", reuse_w.to_markdown(index=False, floatfmt=".3f"),
          "", "## Reuse from the previous token, by layer\n",
          reuse_df[reuse_df.window_tokens == 1].drop(columns="window_tokens").to_markdown(index=False, floatfmt=".3f"),
          "", "## Does layer N predict layer N+1? (mean over layer pairs)\n",
          pd.DataFrame([pred_mean]).to_markdown(index=False, floatfmt=".3f"), "",
          "## Cache hit rate by policy\n", piv.to_markdown(index=False, floatfmt=".3f"), "",
          "## LRU in detail\n", lru.to_markdown(index=False, floatfmt=".3f"), "",
          f"## LRU hit rate at break-even ({breakeven} experts), one category at a time\n",
          pd.DataFrame([by_cat]).to_markdown(index=False, floatfmt=".3f"), ""]
    (common.RESULTS / f"{prefix}_table.md").write_text("\n".join(md))
    plots(cache_df, idx, cat, cats, E, breakeven, N, prefix, args.model_name)
    print("\n".join(md))


def plots(cache_df, idx, cat, cats, E, breakeven, N, prefix, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"LRU": "#257de0", "LFU": "#f47230", "fixed hot set": "#1a9a7a", "Belady": "#8a8a8a"}
    labels = {"Belady": "best possible (needs the future)"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})

    def clean(ax):
        ax.grid(color=grid, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for p, c in colors.items():
        d = cache_df[cache_df.policy == p].sort_values("cache_experts")
        ax.plot(d.cache_pct_of_experts, 100 * d.hit_rate, color=c, lw=2, marker="o", ms=4,
                ls="--" if p == "Belady" else "-", label=labels.get(p, p))
    ax.axvline(100 * breakeven / N, color=ink, lw=1, ls=":")
    ax.text(100 * breakeven / N + 1, 3, "break-even:\nabove this, more memory\nthan the uncompressed model",
            fontsize=8, color=ink, va="bottom")
    ax.set_xlabel("decompressed experts held in the cache, % of all experts")
    ax.set_ylabel("expert requests served from the cache, %")
    ax.set_ylim(0, 101); ax.set_xlim(0, 92)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"{model}: cache hit rate against cache size", loc="left", fontsize=10.5)
    clean(ax); fig.tight_layout(); fig.savefig(common.RESULTS / f"{prefix}_cache.png", dpi=160)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    L = idx.shape[1]
    cnt = np.concatenate([np.bincount(idx[:, l].ravel(), minlength=E) for l in range(L)])
    g = np.sort(cnt)[::-1].cumsum() / cnt.sum()
    x = 100 * np.arange(1, N + 1) / N
    ax.plot(x, 100 * g, color="#257de0", lw=2, label="measured, all prompts")
    ax.plot([0, 100], [0, 100], color="#8a8a8a", lw=1.5, ls="--", label="if all experts were used equally")
    ax.set_xlabel("most used experts, % of all experts")
    ax.set_ylabel("share of all expert uses, %")
    ax.set_xlim(0, 100); ax.set_ylim(0, 101)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"{model}: how concentrated expert use is", loc="left", fontsize=10.5)
    clean(ax); fig.tight_layout(); fig.savefig(common.RESULTS / f"{prefix}_usage.png", dpi=160)


if __name__ == "__main__":
    main()
