#!/usr/bin/env python
"""Phase 2, step 1: record which experts every token selects at every layer.

  python experiments/phase2_trace.py --quick     # 8 prompts per category, 64 tokens
  python experiments/phase2_trace.py             # 75 prompts per category, 256 tokens

Runs OLMoE over a mixed prompt set (code, math, prose, chat) and logs the
router's top-k expert indices. Each text is a prompt followed by its reference
continuation, run in one forward pass: the model is causal, so the routing of
token t is the same as it would be when generating that token.

Prompt sources (about 15 MB, fetched once into cache/datasets):
  code   openai/openai_humaneval      prompt + canonical solution
  math   openai/gsm8k (main, test)    question + worked answer
  prose  Salesforce/wikitext (wikitext-2-raw, test)   paragraphs
  chat   databricks/databricks-dolly-15k   "User: ... Assistant: ..."

Outputs (results/, prefixed phase2_ or phase2_quick_):
  traces.npz   idx uint8 [tokens, layers, top_k], prompt_id, category per token
  trace.json   prompts used, dtype, device, determinism check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcmoe import common  # noqa: E402

CATEGORIES = ("code", "math", "prose", "chat")


def load_texts(cache: Path) -> dict[str, list[str]]:
    from huggingface_hub import hf_hub_download

    def get(repo, fname):
        return hf_hub_download(repo, fname, repo_type="dataset", local_dir=cache / repo.replace("/", "__"))

    he = pd.read_parquet(get("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"))
    gs = pd.read_parquet(get("openai/gsm8k", "main/test-00000-of-00001.parquet"))
    wt = pd.read_parquet(get("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet"))
    dolly = pd.read_json(get("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl"), lines=True)
    dolly = dolly[dolly.context.str.len() == 0]
    return {
        "code": [p + s for p, s in zip(he.prompt, he.canonical_solution)],
        "math": [f"Question: {q}\nAnswer: {a}" for q, a in zip(gs.question, gs.answer)],
        "prose": [t.strip() for t in wt.text if len(t) > 1200 and not t.strip().startswith("=")],
        "chat": [f"User: {i}\nAssistant: {r}" for i, r in zip(dolly.instruction, dolly.response) if len(r) > 600],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--per-category", type=int, default=75)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=common.SEED)
    args = ap.parse_args()
    common.set_seed(args.seed)
    if args.quick:
        args.per_category, args.max_tokens = 8, 64
    prefix = "phase2_quick" if args.quick else "phase2"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.olmoe.modeling_olmoe import OlmoeTopKRouter

    texts = load_texts(common.REPO / "cache" / "datasets")
    rng = np.random.default_rng(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    device, dtype = "cuda", torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype).to(device).eval()
    cfg = model.config

    captured = []
    hooks = [m.register_forward_hook(lambda _m, _i, out: captured.append(out[2].detach()))
             for m in model.modules() if isinstance(m, OlmoeTopKRouter)]
    assert len(hooks) == cfg.num_hidden_layers

    @torch.no_grad()
    def trace(ids):
        captured.clear()
        model(ids.to(device))
        assert len(captured) == cfg.num_hidden_layers
        return torch.stack(captured, 1).cpu().numpy().astype(np.uint8)  # [tokens, layers, k]

    idx, pid, cat, prompts, t0 = [], [], [], [], time.time()
    for ci, c in enumerate(CATEGORIES):
        pool = texts[c]
        for j in rng.permutation(len(pool))[:args.per_category]:
            ids = tok(pool[j], return_tensors="pt").input_ids[:, :args.max_tokens]
            a = trace(ids)
            if len(prompts) < 4:  # routing must be reproducible for traces to be reusable
                assert np.array_equal(a, trace(ids)), "routing is not deterministic"
            idx.append(a)
            pid.append(np.full(len(a), len(prompts), np.int32))
            cat.append(np.full(len(a), ci, np.uint8))
            prompts.append({"category": c, "source_row": int(j), "tokens": int(len(a)),
                            "start": pool[j][:60]})
        print(f"[trace] {c}: {args.per_category} prompts, {time.time() - t0:.0f}s", flush=True)
    idx, pid, cat = np.concatenate(idx), np.concatenate(pid), np.concatenate(cat)
    np.savez_compressed(common.RESULTS / f"{prefix}_traces.npz", idx=idx, prompt_id=pid, category=cat,
                        categories=np.array(CATEGORIES))
    per_cat = {c: int((cat == i).sum()) for i, c in enumerate(CATEGORIES)}
    common.write_json(f"{prefix}_trace.json", {
        "args": {k: str(v) for k, v in vars(args).items()},
        "model": {k: getattr(cfg, k) for k in ("num_hidden_layers", "num_experts", "num_experts_per_tok")},
        "dtype": str(dtype), "device": torch.cuda.get_device_name(0), "batching": "one prompt per forward pass",
        "determinism": "first 4 prompts traced twice, indices identical",
        "tokens": int(len(idx)), "tokens_per_category": per_cat, "prompts": prompts}, args.seed)
    print(json.dumps({"tokens": int(len(idx)), "per_category": per_cat, "shape": list(idx.shape)}))


if __name__ == "__main__":
    main()
