# Handoff: continue lcmoe on the RTX 4090 PC

You are picking up a research project partway through. Phase 1 is finished and
was run on a GPU-less cloud VM. The owner is moving the work to their own PC
with an RTX 4090 (24 GB VRAM). Your job is to set up there, fill in the GPU
gaps in Phase 1, then do Phases 2 and 3.

Read `README.md` first: it has the layout, the reproduction commands and the
Phase 1 findings. This file covers what the README does not: the remaining
brief, decisions already made, and things to watch for.

## Target hardware (added 2026-12-06, from the owner)

The owner also expects to use this on an AMD Strix Halo unified-memory
system, not only on the RTX 4090. No CUDA there, and no VRAM/RAM split. See
"Target hardware" in the README. The design must not depend on CUDA: CPU zstd
is the required backend, GPU codecs are optional. Not yet known: that
machine's OS and which model it should run. Known: it has 128 GB; it will run
llama.cpp and Halogen. Halogen is a closed binary under a proprietary licence
with its own model format and no plugin interface, so llama.cpp is the only
engine there that can be modified.

The model and the compressed cache live on the SATA SSD labelled E
(`models` and `cache` are symlinks). The owner asked not to fill the OS NVMe
drive.

## Project goal

Measure whether keeping MoE expert weights losslessly compressed in memory,
and decompressing them on demand when the router selects them, saves
meaningful memory without changing model outputs, and what it costs in speed.

## State

| Item | Status |
|---|---|
| Repo scaffold, pinned requirements, README | done |
| Phase 1: compressibility (CPU) | done, results in `results/phase1_*` |
| Phase 1: re-run on the 4090 PC, GPU codec speeds, real `dfloat11` run | done, results in `results/phase1_gpu_*` |
| Phase 1b: ideas beyond the lossless floor | done, results in `results/phase1b_*`, findings in the README |
| Phase 2: routing traces and cache simulation | done on OLMoE, results in `results/phase2_*`, findings in the README (negative: 63% LRU hit rate at break-even). Also done for Qwen3.8-Flash-Next (Q4 GGUF traced on the Strix Halo, `results/phase2_flashnext_*`): much more local, 85% LRU hit rate with a quarter of experts held |
| Q8 GGUF (163 GB) memory-mapped on the Strix Halo CPU, kernel paging | done: 12 tokens/s against 13.3 for Q4 on CPU and 26.9 for Q4 on GPU, `results/strix_paging_bench*.json` |
| Phase 3: working prototype and benchmarks | **not started** |

**Owner's verdict (2026-12-07):** on the Strix Halo, llama.cpp at 27 tokens/s
(Q4 on GPU, no draft head) is too slow to use; Halogen runs Q4 at 60+ (owner's
figure). CPU inference is out. The llama.cpp routes measured here (Q8 paged on
CPU, Q5 on GPU with the table paged) are not being pursued. See the README
sections "Q8 larger than memory" and "On the GPU".

**Correction (2026-12-07, from Halogen's server docs, `docs/gguf.md` at
0.22.2):** an earlier note here said Halogen accepts only 4-bit experts. That
came from the weights repo's README and is out of date. The server reads
`Q8_0`, `Q6_K`, `Q5_K`, `Q5_1` and `Q4_K` GGUF tensors losslessly (not `Q5_0`
on gate/up experts, not `Q4_1`, `Q2_K`, `Q3_K`, IQ2, IQ1). So a
higher-precision GGUF may load in Halogen; whether one fits in memory there
is untested. The same docs give Halogen's own serial decode as 25 to 35
tokens/s and 42 to 57 with the draft head and prompt lookup on coding turns,
so the gap to llama.cpp's 27 is mostly drafting and prompt caching, not raw
speed. An agent report on this is at
`/mnt/27226bc0-2e10-43f7-bbd7-38fd7bad30c6/lcmoe/agent_report.txt`.

All work so far is on branch `ccr-344cc9d5-tkxqip`; the default branch is
empty. Ask the owner which branch they want you to continue on.

## First steps on the new machine

1. Check and report hardware: GPU model and VRAM, system RAM, CPU cores, free
   disk. Say what it supports.
2. Create the environment. `requirements.txt` pins the **CPU** build of torch
   (`torch==2.15.0+cpu` plus an extra index line). On the 4090, install the
   CUDA build instead, then re-freeze `requirements.txt` so the pins match
   what actually ran. Note the change in the README.
3. Confirm with the owner before downloading, then fetch the model (13.8 GB):
   `hf download allenai/OLMoE-1B-7B-0924 --local-dir models/OLMoE-1B-7B-0924`
   (`models/` is gitignored).
4. Sanity check: `python experiments/phase1_compressibility.py --quick`
   should reproduce an expert ratio of about 1.51 for `fieldsplit+zstd-19`.

## Remaining brief (the owner's requirements)

General rules for every experiment:

- Each experiment is its own script under `experiments/`, runnable with one
  command, writing CSV/JSON and plots to `results/`.
- Fix random seeds and record hardware and library versions in every results
  file. `lcmoe/common.py` already does this: use `set_seed`, `write_json`,
  `write_csv`.
- Keep experiments small and fast first (a handful of layers or prompts, a
  `--quick` flag), then scale up.
- After each phase, write a short findings section in the README, including
  negative results, and **show the owner the results before starting the next
  phase**.
- Confirm before downloading anything large.

### Phase 1 leftovers (do these first, they are small)

- Re-run Phase 1 on the PC so the speed numbers come from the machine the
  rest of the work runs on.
- Add GPU compress/decompress speeds where possible. The CSV already has
  empty `gpu_compress_mb_s` / `gpu_decompress_mb_s` columns. Options: nvCOMP
  (zstd, ANS, bitcomp), and `dfloat11`.
- Try the real `dfloat11` package. It installs but imports CuPy at import
  time, so it needs CUDA. If it works, add it as a measured row; its ratio
  should be close to the computed 1.509x. If it does not install cleanly,
  note that and move on.

### Phase 2: routing traces

- Run the model on a few hundred prompts from a mixed set (code, math, prose,
  chat). Log which experts each token selects at every layer.
- Analyze: expert usage frequency; how often consecutive tokens reuse the same
  experts per layer; whether layer N's routing predicts layer N+1's.
- Simulate caching decompressed experts using the traces, with LRU and LFU
  policies at several cache sizes. Report hit rate against cache memory used.

### Phase 3: working prototype

- Implement inference where non-expert weights stay uncompressed on the GPU,
  experts are stored compressed (best method from Phase 1), and a cache of
  decompressed experts is filled on demand.
- Verify correctness: under greedy decoding, output tokens **and logits** must
  be bit-identical to the uncompressed baseline. Fail loudly if they are not.
- Benchmark tokens/sec, peak VRAM and peak RAM against:
  a. the full uncompressed model,
  b. plain expert offloading to CPU RAM with no compression,
  c. a 4-bit quantized model.
- Try prefetching: predict the next layer's experts and decompress them in a
  background thread or CUDA stream while the current layer runs.

### Later step

Qwen3-30B-A3B, if hardware allows. It is about 61 GB in BF16, so it does not
fit in 24 GB VRAM, which makes it the realistic test of this idea. Check disk
and RAM, and confirm with the owner before downloading.

## Facts about the model

- OLMoE-1B-7B-0924: 16 layers, 64 experts per layer, 8 active per token,
  hidden size 2048, expert intermediate size 1024, stored as BF16.
- Loads in transformers as `OlmoeForCausalLM`.
- Tensor names:
  - experts: `model.layers.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}.weight`
  - router: `model.layers.{L}.mlp.gate.weight`
  - attention: `model.layers.{L}.self_attn.{q,k,v,o}_proj.weight`
  - embeddings: `model.embed_tokens.weight`, `lm_head.weight` (not tied)
- One expert is 3 matrices of 1024 x 2048 BF16 values: 12.6 MB. There are
  1024 experts, 12.88 GB in total, 93% of the model.

## Decisions already made

- **Superseded, see the README's Phase 1 "Choice for Phase 3"**: on the 4090,
  nvCOMP ANS (16-bit float mode) decoding in VRAM is the optional CUDA backend and
  chunked bytesplit+zstd-19 on CPU threads is the required portable one. The original decision was: `bytesplit+zstd-19`. It is 0.8% larger than
  `fieldsplit+zstd-19` but about 40% faster to decode on CPU, and compression
  happens once offline so level 19's slow compression does not matter.
  Revisit if GPU decoding changes the picture (a GPU codec such as nvCOMP ANS
  or DFloat11 may be the better choice when experts must end up on the GPU).
- Each tensor is compressed independently, so one expert can be decompressed
  without touching others.
- Codecs live in `lcmoe/codecs.py` (`TensorCodec(transform, compressor)` with
  `compress(u16) -> list[bytes]` and `decompress(blobs, n_values) -> u16`),
  operating on flat little-endian `uint16` views of BF16 tensors. Reuse them.
- `lcmoe/quant.py` has CPU-only int8 / int4 / NF4 quantizers used to study
  compressibility. They are not an inference path; for the Phase 3 4-bit
  baseline use a real quantized model (for example bitsandbytes NF4).

## Phase 1 numbers that shape the next phases

- Best lossless ratio on experts is 1.51x; the order-0 entropy bound is
  1.525x. Experts go from 12.88 GB to about 8.55 GB, saving about 4.3 GB.
- CPU decompression is roughly 1 to 1.5 GB/s per core, so about 8 to 12 ms per
  expert. A token uses 16 x 8 = 128 experts, so cache hit rate decides
  whether this is practical.
- Compression saves about 4.2 MB per expert; a cached decompressed expert
  costs 12.6 MB. If compressed copies stay in memory, net savings reach zero
  when the cache holds about 34% of experts (about 345 of 1024). Phase 2's
  cache-size sweep should be reported against this break-even.
- Lossless compression adds almost nothing on top of NF4 (1.03x).

## Things to watch for

- **OLMoE fits entirely in 24 GB VRAM.** Compression is not needed to run it
  on the 4090, so a plain comparison will only show overhead. Benchmark under
  an explicit memory budget (for example a cap on VRAM used for experts) and
  state the budget in the results. Agree the budget with the owner.
- **Decide where compressed experts live** (CPU RAM or VRAM) and say so in
  the results: it changes what "memory saved" means and which decompressor
  is usable. Report VRAM and RAM separately.
- **Bit-exactness is fragile.** The baseline and the prototype must use the
  same dtype, device and the same sequence of operations. Changing how
  tokens are grouped per expert, or the order experts are summed in, can
  change logits in the last bit even with identical weights. Compare weights
  after decompression with an exact integer comparison, and compare logits
  with exact equality, not `allclose`.
- **Routing traces are only reusable if routing is deterministic.** Record
  the dtype and device used to produce the traces.
- For prefetching, Python threads only help where the work releases the GIL
  (zstd decompression does; numpy merges mostly do).
- Phase 1 CPU speeds varied by about 30% between runs on the shared VM. On
  the PC, repeat timings and report the spread.
