# lcmoe: lossless compression of MoE expert weights

Experiments on keeping the expert weights of a mixture-of-experts LLM
compressed in memory and decompressing them on demand when the router selects
them. The question: does this save meaningful memory without changing model
outputs, and what does it cost in speed?

Model: [OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924)
(16 layers, 64 experts per layer, 8 active per token, 13.8 GB in BF16; 93% of
the bytes are expert FFN weights). Qwen3-30B-A3B is a planned later step on
bigger hardware.

| Phase | Question | Status |
|---|---|---|
| 1 | How compressible are the weights, and how fast do they decode (CPU and GPU)? | done, see findings below |
| 1b | Can anything beat the lossless floor? | done, see findings below |
| 2 | How predictable is routing, and how well does an expert cache work? | done, see findings below |
| 3 | Working prototype: compressed experts + on-demand cache, bit-exact | not started |

## Target hardware

Two kinds of machine, and the design has to work on both:

| | Discrete GPU (RTX 4090, used for all runs so far) | Unified memory (AMD Strix Halo, planned) |
|---|---|---|
| Memory | 24 GB VRAM + separate system RAM | one pool shared by CPU and GPU |
| What compression saves | VRAM, if compressed experts live in VRAM | total memory |
| Moving an expert to the GPU | a copy over PCIe, or a decode in VRAM | no copy |
| CUDA (nvCOMP, `dfloat11` kernel) | yes | no |
| Decoder that works | GPU entropy coders, or CPU zstd | CPU zstd on many cores (a GPU decoder would need porting) |

Consequences:

- The codec is a pluggable backend. **CPU zstd (byte split, chunked) is the
  portable backend and must always work**; nvCOMP ANS is an optional
  CUDA-only backend. Nothing in the cache, the routing analysis or the
  correctness checks may depend on CUDA.
- On unified memory there is no "offload experts to CPU RAM" baseline and no
  VRAM/RAM split: compressed experts and the decoded cache come out of the
  same pool, so the cache break-even (finding 6) is the binding constraint
  and results must report total memory.
- Nothing has been run on a Strix Halo yet. Its numbers below are absent, not
  estimated.

## Target model on the unified-memory machine: Qwen3.8-Flash-Next

```bash
.venv/bin/python experiments/remote_model_survey.py   # headers + ~150 MB of samples, nothing downloaded to disk
```

The owner's Strix Halo (128 GB) mainly runs Qwen3.8-Flash-Next at 4 bits. The
survey reads the published model's headers and samples its weights; the model
itself was not downloaded or run. Results: `results/survey_qwen38-flash-next*`.

![size by format](results/survey_qwen38-flash-next.png)

- 180 billion parameters, 360 GB as BF16: 48 layers of 512 experts with 10
  active per token (expert FFN weights are 247 GB, 69%), plus a 102 GB n-gram
  embedding table (28%) and 11 GB of everything else.
- Its BF16 weights compress exactly like OLMoE's: 1.50x with bytesplit +
  zstd-19, 1.51x with fieldsplit, order-0 bound 1.53x.
- **Negative: losslessly compressed it is 241 GB, 1.9 times the machine's
  memory.** Lossless BF16 cannot be held in memory there. The published Q8_0
  GGUF (163 GB) does not fit either; only the 4-bit and smaller files do.
- What remains possible is to keep only part of the model in memory: each
  token uses 10 of 512 experts per layer (2%), and the n-gram table is read
  by lookup. Whether the experts in actual use fit in about 100 GB is a
  routing question (Phase 2), and has not been measured on this model.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# model weights (13.8 GB) go to models/, which is gitignored
.venv/bin/hf download allenai/OLMoE-1B-7B-0924 --local-dir models/OLMoE-1B-7B-0924
```

`requirements.txt` pins the CUDA build of torch (2.15.0, CUDA 13.2), frozen
from the RTX 4090 machine the GPU work runs on. The original Phase 1 results
were produced with the CPU build (`torch==2.15.0+cpu`) on a machine without a
GPU; all other pins are unchanged.

## Layout

```
experiments/   one script per experiment, each runnable with one command
lcmoe/         shared code: codecs, quantizers, seeding, environment capture
results/       CSV / JSON / PNG / Markdown outputs, committed
models/        downloaded weights (gitignored)
```

Every script fixes its random seed (`--seed`, default 0) and records hardware,
library versions and the git commit in each results file: under the `env` key
in JSON, and as a leading `# env:` comment line in CSV (read those with
`pd.read_csv(path, comment="#")`).

## Phase 1: compressibility

```bash
.venv/bin/python experiments/phase1_compressibility.py --quick   # 2 layers, ~1 min -> results/phase1_quick_*
.venv/bin/python experiments/phase1_compressibility.py           # all layers       -> results/phase1_*
.venv/bin/python experiments/phase1_compressibility.py --sample-mb 0   # codecs on every tensor (hours)
.venv/bin/python experiments/phase1_gpu_codecs.py --quick        # GPU codecs, 3 tensors, ~10 s -> results/phase1_gpu_quick_*
.venv/bin/python experiments/phase1_gpu_codecs.py                # GPU codecs, 12 tensors   -> results/phase1_gpu_*
.venv/bin/python experiments/phase1_cpu_threads.py --quick       # CPU thread scaling, ~20 s -> results/phase1_cpu_threads_quick*
.venv/bin/python experiments/phase1_cpu_threads.py               # CPU thread scaling, ~1 min -> results/phase1_cpu_threads*
```

What it does:

- Reads the safetensors shards one tensor at a time (peak RAM is a few GB) and
  groups tensors into expert FFN, attention, embeddings (input embedding and
  LM head), router and norm.
- **Entropy**: exact histograms over every tensor in the group; Shannon entropy
  of the sign (1 bit), exponent (8 bits) and mantissa (7 bits) fields, and of
  the whole 16-bit value.
- **Codecs**, on a seeded sample of each group (128 MB by default), each
  tensor compressed independently, round-trip checked for bit-exactness:
  - `lz4`, `zstd-3`, `zstd-19` on the raw bytes
  - `bytesplit+*`: high bytes and low bytes as two streams
  - `fieldsplit+*`: exponent byte and sign+mantissa byte as two streams
    (the DFloat11 layout)
  - `dfloat11-style huffman(exp) [computed]`: exact size of a Huffman code on
    the exponent with sign and mantissa stored raw. Size only, no speed. The
    `dfloat11` package itself is measured by the GPU script.
- **Quantized experts**: the same sampled expert tensors quantized to int8
  (per-row absmax), int4 (per-row absmax, uniform) and NF4
  (bitsandbytes-style), then compressed, to see what lossless compression adds
  on top of quantization.
- Speeds are single-threaded CPU, in MB/s of uncompressed data, including the
  split/merge transform; fastest and slowest of 5 runs are both recorded.
  The `gpu_*` columns of `phase1_compression.csv` stay empty: GPU codecs are
  different codecs, measured separately (next point).
- **GPU codecs** (`phase1_gpu_codecs.py`), on 12 seeded expert tensors, each
  timed alone with a device sync either side, 15 runs, every method ending
  with the BF16 tensor in a preallocated VRAM buffer and checked for exact
  equality: nvCOMP (ANS, Bitcomp, zstd, GDeflate, LZ4), the `dfloat11`
  package's Huffman coder and CUDA kernel, CPU zstd followed by a host-to-GPU
  copy, and a plain host-to-GPU copy of the uncompressed tensor.

- **CPU thread scaling** (`phase1_cpu_threads.py`), the portable path: 8
  seeded experts, zstd-19, each stream cut into independent chunks, one job
  per chunk decoding into per-thread buffers and merging into the output,
  on 1 to 16 Python threads. Measures one expert alone (latency) and all 8
  together (throughput), median of 9 runs. Needs no GPU.

Outputs: `phase1_cpu_threads.csv`, `.json`, `_table.md`, `.png`;
`results/phase1_table.md` (all tables), `phase1_entropy.csv`,
`phase1_compression.csv`, `phase1_expert_layers.csv`, `phase1.json`,
`phase1_ratio.png`, `phase1_quant.png`; `phase1_gpu_table.md`,
`phase1_gpu_codecs.csv`, `phase1_gpu.json`, `phase1_gpu_speed.png`.

### Findings

Run on a Ryzen 7 5800X3D (16 threads), 62 GB RAM, RTX 4090 (24 GB), CUDA 13.2.
Ratios are identical to the first run on a GPU-less cloud VM; CPU speeds are
about 1.5 to 2x higher here. Full tables:
[`results/phase1_table.md`](results/phase1_table.md),
[`results/phase1_gpu_table.md`](results/phase1_gpu_table.md).

![ratio by group](results/phase1_ratio.png)
![on top of quantization](results/phase1_quant.png)

Expert weights, BF16 (12.88 GB, 93% of the model; codecs measured on a 130 MB
sample, entropy on all of it). CPU, one thread; decompress is fastest and
slowest of 5 runs:

| method | ratio | size | compress MB/s | decompress MB/s |
|---|---|---|---|---|
| order-0 entropy bound (computed) | 1.525 | 65.6% | | |
| Huffman on exponent, DFloat11-style (computed) | 1.509 | 66.3% | | |
| fieldsplit + zstd-19 | 1.508 | 66.3% | 6 | 1670 to 2330 |
| bytesplit + zstd-19 | 1.496 | 66.9% | 6 | 1800 to 2030 |
| fieldsplit + zstd-3 | 1.422 | 70.3% | 326 | 1170 to 1490 |
| bytesplit + zstd-3 | 1.411 | 70.9% | 308 | 1210 to 1410 |
| zstd-19, no split | 1.295 | 77.2% | 8 | 800 to 850 |
| zstd-3, no split | 1.285 | 77.8% | 972 | 1220 to 1250 |
| bytesplit + lz4 | 1.195 | 83.7% | 711 | 2100 to 2430 |
| lz4, no split | 0.996 | 100.4% | 21100 | 22200 to 27100 |

Getting an expert tensor into VRAM (12 expert tensors, 50 MB; median of 15
runs; "ms per expert" is the time for one 12.6 MB expert at that speed):

![GPU decode speed](results/phase1_gpu_speed.png)

| method | compressed bytes live in | ratio | MB/s into VRAM | ms per expert |
|---|---|---|---|---|
| dfloat11 package (Huffman, CUDA kernel; 3 tensors) | VRAM | 1.481 | 157000 | 0.08 |
| nvCOMP ANS, 16-bit float mode, compaction | VRAM | 1.497 | 54000 | 0.23 |
| nvCOMP ANS, 16-bit float mode | VRAM | 1.457 | 54400 | 0.23 |
| nvCOMP ANS, 16-bit float, 1 MiB chunks, compaction | VRAM | 1.512 | 27600 | 0.46 |
| nvCOMP Bitcomp (u16) | VRAM | 1.323 | 29300 | 0.43 |
| uncompressed copy from pinned RAM | RAM | 1.000 | 24800 | 0.51 |
| nvCOMP ANS, 16-bit float mode | pinned RAM | 1.457 | 20600 | 0.61 |
| uncompressed copy from pageable RAM | RAM | 1.000 | 17600 | 0.71 |
| nvCOMP GDeflate | VRAM | 1.279 | 3060 | 4.1 |
| CPU fieldsplit + zstd-19, then copy | RAM | 1.507 | 1890 | 6.6 |
| CPU bytesplit + zstd-19, then copy | RAM | 1.496 | 1670 | 7.5 |
| nvCOMP zstd | VRAM | 1.283 | 1440 | 8.7 |

1. **About one third of the bytes can go, and no more.** All of the
   redundancy is in the exponent: 2.57 bits of entropy out of 8. The sign
   (1.000 of 1 bit) and mantissa (6.972 of 7 bits) are effectively random.
   That caps any order-0 method at 1.525x, and the best real codec reaches
   1.508x. Experts would shrink from 12.88 GB to about 8.55 GB, saving 4.3 GB.
2. **Splitting the streams matters more than the compressor.** Plain zstd
   gets 1.29x; separating exponent from mantissa first gets 1.41 to 1.51x.
   Field split beats byte split by under 1% in size, and its (unoptimized
   numpy) merge step makes it slower to decode.
3. **zstd-19 buys 6% over zstd-3 for 100x the compression time**, with no
   decompression penalty. Compression is done once offline, so level 19 is
   the right choice for Phase 3.
4. **Compressibility is uniform.** Expert exponent entropy is 2.55 to 2.57
   bits in every layer, and attention, embeddings and router all land between
   1.47x and 1.51x. There is no especially compressible part of the model.
5. **CPU decompression is roughly 2 GB/s per core** on this machine (1 to
   1.5 GB/s on the first VM), so one 12.6 MB expert takes about 6 ms, or 7 ms
   including the copy to the GPU. A token uses 16 x 8 = 128 experts; with no
   cache that is about 0.9 s of decompression per token on one core.
6. **The cache eats the savings quickly.** Compression saves about 4.2 MB per
   expert, and a decompressed expert in the cache costs 12.6 MB. If the
   compressed copies stay in memory, net savings reach zero when the cache
   holds about 34% of the experts (around 345 of 1024).

7. **Decoding on the GPU is 15 to 90 times faster than on the CPU, at the
   same ratio.** nvCOMP's ANS coder in 16-bit float mode reaches 1.50x (1.51x
   with 1 MiB chunks, at half the speed) and delivers an expert in 0.23 ms.
   The `dfloat11` kernel is faster still, 0.08 ms, at 1.48x. With no cache at
   all, 128 experts per token would cost roughly 30 ms (ANS) or 10 ms
   (dfloat11) per token, against 0.9 s on one CPU core. This is an estimate
   from single-tensor timings, not a measured token rate. It makes the cache
   much less critical than finding 5 suggested, and it means the cache
   break-even in finding 6 can be approached from the other side: keep the
   cache small.
8. **Decoding from VRAM is faster than copying uncompressed weights from
   RAM.** A plain copy of an expert from pinned RAM takes 0.51 ms (0.71 ms
   from pageable RAM); ANS-decoding it from compressed bytes already in VRAM
   takes 0.23 ms. Compressed bytes held in pinned RAM and decoded on the GPU
   take 0.61 ms, about the same as the plain copy.
9. **The real `dfloat11` package works** and gives 1.481x per tensor, a little
   under the computed 1.509x because of its per-tensor lookup tables and
   block position metadata. Its encoder is a pure-Python loop: 8.5 MB/s, so
   about 25 minutes for all experts.

10. **On the CPU alone, threads bring an expert down from 6 ms to about
    1.5 ms.** Byte split + zstd-19 in 256 KiB chunks: 6.2 ms on 1 thread,
    1.9 ms on 4, 1.5 ms on 8, 1.4 ms on 16; batched throughput goes from
    1.9 to about 9 GB/s. Chunking costs no ratio (1.495 against 1.496). That
    is the speed available without CUDA: about 6 times slower than nvCOMP
    ANS, and roughly 0.2 s per token with no cache, so on a machine without
    CUDA the cache hit rate matters again.

![CPU thread scaling](results/phase1_cpu_threads.png)

Negative results:

- **CPU decoding stops scaling at about 8 threads** on this 8-core, 16-thread
  CPU, at 4 to 5 times the single-thread speed, and without chunks it stops
  at 4. The limit is probably memory bandwidth (not verified).
- **Field split scales worse than byte split across threads** (best 7.3 GB/s
  against 9.8 GB/s, and erratic at 16 threads), because its numpy merge makes
  several passes over the data. Byte split is the better CPU choice once
  threads are used, reversing the single-thread result.
- **General-purpose codecs gain nothing from the GPU.** nvCOMP zstd (1.28x,
  1.4 GB/s) and GDeflate (1.28x, 3 GB/s) are no faster than one CPU core
  running zstd, and nvCOMP compresses in 64 KiB chunks at a low level, so the
  ratio is worse. Only the entropy coders (ANS, Huffman) are fast.
- **Field split is not slower than byte split on this machine** (it was 40%
  slower on the first VM). The reason given for choosing byte split no longer
  holds; on the CPU path field split is now both smaller and faster.
- nvCOMP ANS on raw bytes gets only 1.24x; it needs the 16-bit float mode,
  which separates the exponent, to reach 1.5x.
- **lz4 does nothing on raw weights** (0.996x, slightly larger than the
  input) and only 1.2x with a split. It has no entropy coder, and there are no
  repeated byte sequences to match.
- **Nothing to gain on top of NF4**: 1.026x. NF4 levels are quantiles of a
  normal distribution, so the codes are already near uniform (3.88 of 4 bits).
- **Little on top of int8**: 1.10x (7.18 of 8 bits).
- Uniform int4 compresses 1.31x (to 3.06 bits per weight), but only because
  uniform levels fit bell-shaped weights badly; that format is lower quality
  than NF4 at the same size, so this is not a real win.
- zstd-19 on the split streams matches a plain Huffman code on the exponent.
  Match finding contributes nothing, which confirms there is no structure
  beyond the exponent's skewed distribution.

Caveats:

- GPU timings are per 4.2 MB tensor, one at a time. At 50 GB/s that is under
  100 microseconds, close to kernel launch overhead, and the slowest of 15
  runs was up to 4x slower than the median for some methods (see the table).
  Batched decoding of several experts, and decoding while the model is also
  using the GPU, were not measured; Phase 3 will.
- `dfloat11` was measured on 3 tensors, the others on 12.
- CPU speeds are best and worst of 5 runs; the spread is 10 to 30%.
  Multi-threaded CPU decompression was not tested.
- GPU compression speed was recorded but does not matter: compression is done
  once, offline.

### On top of real llama.cpp quantization (GGUF)

```bash
.venv/bin/python experiments/phase1_gguf_quants.py --quick   # 1 file, ~40 MB fetched
.venv/bin/python experiments/phase1_gguf_quants.py           # 3 files, ~490 MB fetched
```

The quantized-expert numbers above came from this repo's own quantizers. This
checks them on the official OLMoE GGUF files, fetching only the header and a
16 MB range from 9 expert tensors per file (not the whole files).

| GGUF file | tensor type | bits per weight | code entropy | zstd-19 as stored | zstd-19, fields split | order-0 bound |
|---|---|---|---|---|---|---|
| Q4_K_M | Q4_K (8 of 9 sampled tensors) | 4.50 | 3.87 of 4 bits | 1.023 | 1.044 | 1.047 |
| Q4_K_M | Q6_K (1 of 9) | 6.56 | 5.80 of 6 bits | 1.005 | 1.028 | 1.045 |
| Q4_0 | Q4_0 | 4.50 | 3.77 of 4 bits | 1.055 | 1.098 | 1.102 |
| Q8_0 | Q8_0 | 8.50 | 7.68 of 8 bits | 1.039 | 1.064 | 1.059 |

![GGUF code histograms](results/phase1_gguf_quants.png)

- **Negative: lossless compression adds 4 to 5% on Q4_K_M experts**, and
  splitting the block fields already reaches the order-0 bound. On a 4-bit
  model that is roughly 0.2 bits per weight. The older Q4_0 format gives 10%,
  Q8_0 6%.
- This confirms the earlier estimate (1.03x on NF4) with real files. The
  16 code values are used unevenly (bell-shaped), but not unevenly enough to
  matter.
- Limits: OLMoE only; order-0 coding only (a coder that models dependencies
  between codes or on the block scale could do somewhat better, untested);
  other 4-bit formats, such as Halogen's, were not measured. The Q6_K
  histogram has an unexplained spike at codes 0 and 1 from a single tensor.

### Memory-mapped cache of compressed experts

```bash
.venv/bin/python experiments/store_mmap.py --quick                    # 8 experts, ~1 min
.venv/bin/python experiments/store_mmap.py --tag hdd                  # full cache in ./cache (gitignored, 17 GB)
.venv/bin/python experiments/store_mmap.py --tag nvme --cache-root /path/on/ssd
```

`lcmoe/store.py` compresses every expert once into a cache directory
(`data.bin` plus a small `index.json` of offsets, found again by a fingerprint
of the source files) and reads it back through a memory map. The compressed
bytes then sit in the OS page cache rather than in the process: the kernel can
drop them under memory pressure and re-read them from disk. Two formats:
`zstd` (portable, CPU decode) and `ans` (nvCOMP, CUDA only).

Whole model: 12.88 GB of experts become 8.62 GB (zstd, 1.495x; built in 5
minutes on 16 threads) or 8.61 GB (ANS, 1.496x; built in 10 seconds on the
GPU). The index is 1.2 MB and 0.3 MB.

Time to fetch one expert (12.6 MB) from the mapped file into VRAM, 48 experts,
median (90th percentile):

| source | warm (in page cache) | cold, NVMe SSD | cold, SATA SSD | cold, spinning disk |
|---|---|---|---|---|
| zstd cache, decode on 8 CPU threads, copy to GPU | 2.0 ms (2.1) | 10.6 ms (12.7) | 16.9 ms (17.2) | 277 ms (527) |
| ANS cache, copy compressed to GPU, decode there | 0.8 ms (0.9) | 5.4 ms (10.3) | 26.5 ms (32.2) | 146 ms (156) |
| uncompressed safetensors, copy to GPU | 0.7 ms (0.7) | 7.8 ms (8.2) | 37.3 ms (37.6) | 145 ms (170) |

The model and cache now live on the SATA SSD (`models` and `cache` in the repo
are symlinks to it); results are in `results/store_mmap_{nvme,ssd,hdd}*`.

![fetch from mmap, NVMe](results/store_mmap_nvme.png)

- **It works on the NVIDIA machine.** Warm, the ANS cache delivers an expert
  in 0.8 ms, about the same as copying uncompressed weights (0.7 ms), while
  holding a third less memory. The portable zstd path takes 2.0 ms.
- **Cold from an SSD, the ANS cache is faster than uncompressed weights**
  (5.4 against 7.8 ms on NVMe, 26.5 against 37.3 ms on SATA), because there
  is a third less to read. The zstd path is the fastest cold source on SATA
  (16.9 ms, its 8 threads read in parallel) and the slowest on NVMe (10.6 ms);
  the cause was not investigated.
- **Cold reads straight after a large write are much slower.** The first SATA
  run, made right after writing 47 GB to that drive, gave 130 to 190 ms per
  expert; a minute later the same run gave the figures above. The table uses
  the second run.
- **Negative: a spinning disk is unusable cold**, 150 to 280 ms per expert
  for every source. The cache belongs on an SSD, or the machine needs enough
  RAM to keep it in the page cache.
- **Negative: warm, compression buys no speed here.** Uncompressed weights
  in the page cache are as fast or faster. The gain is memory only: 4.3 GB
  less page cache for this model, and for a model larger than RAM, the
  difference between fitting in the page cache and reading from disk.
- The process's own memory (RssAnon) stayed at 490 MB with the whole cache
  mapped. A cold run evicts the file once and times each expert's first
  touch, a single run each, so cold numbers are rougher than warm ones.

Choice for Phase 3 (changed twice: the first run picked bytesplit + zstd-19
on one CPU thread, the GPU run picked nvCOMP ANS): two backends behind one
interface.

- **Portable, required: bytesplit + zstd-19 in 256 KiB chunks, decoded on CPU
  threads.** Works on any machine, including unified memory. 1.495x, about
  1.5 ms per expert on 8 threads here.
- **Optional, CUDA only: nvCOMP ANS in 16-bit float mode with compaction,
  compressed experts in VRAM.** 1.497x, 0.23 ms per expert. The `dfloat11`
  kernel (0.08 ms, 1.481x) is the alternative.

The two use different stored formats, so a model is compressed once per
backend.

Both are read from a memory-mapped cache file (previous section) instead of
being held in process memory or permanently in VRAM. On the 4090 this leaves
VRAM for the non-expert weights and the cache of decoded experts.

## Phase 1b: beyond the lossless floor

```bash
.venv/bin/python experiments/phase1b_beyond_lossless.py --quick   # 4 tensors, layer 0 -> results/phase1b_quick_*
.venv/bin/python experiments/phase1b_beyond_lossless.py           # 24 tensors, layers 0,5,10,15 -> results/phase1b_*
.venv/bin/python experiments/phase1b_beyond_lossless.py --tensors 96 --layers all
```

No inference and no GPU needed. Tests three ideas on the expert weights:

- **Idea 1, entropy-coded uniform quantization.** Quantizes to a uniform grid
  (step swept from 0.15 to 1.25 row standard deviations), Huffman-codes the
  result, and compares bits per weight against relative weight MSE with NF4
  and row-max int4/int8. The summary reports how many bits the uniform grid
  needs to match NF4's error, and how much lower its error is at 4 bits.
  Weight MSE is a proxy: a real claim needs perplexity on the quantized model.
- **Idea 3, shared component across experts.** Per layer and projection:
  cosine similarity between experts, variance explained by the mean expert
  and by the top shared components (against the value expected for
  independent experts), and whether another expert's exponent at the same
  position lowers the exponent entropy.
- **Idea 4, context modelling.** Conditional entropy of the BF16 exponent,
  the NF4 code and the uniform-grid code given the left or upper neighbour,
  the row and column scale, and a per-tensor table.

Outputs: `phase1b_table.md`, `phase1b_ecsq.csv`, `phase1b_cross_expert.csv`,
`phase1b_context.csv`, `phase1b.json`, `phase1b_rd.png`.

### Findings

Run on the 4090 PC (CPU only, 3 minutes): 24 expert tensors for ideas 1 and
4, all 64 experts of layers 0, 5, 10 and 15 for idea 3. Tables are in
`results/phase1b_table.md`.

![error against size](results/phase1b_rd.png)

1. **Idea 1 works, modestly.** A uniform grid with Huffman coding matches
   NF4's weight error at 3.72 bits per weight instead of 4.0 (7% smaller), or
   at 4.0 bits has 1.45x lower error. Counting NF4's block scales (4.13 bits
   with double quantization, 4.5 without) the saving is 10 to 17%. zstd-19 on
   the codes lands within 0.02 bits of Huffman.
2. **Plain 4-bit integers with a per-row maximum are much worse** than either:
   2.8x the error of NF4 at the same 4 bits, because the row maximum wastes
   most of the 15 levels (the codes carry only 3.0 bits of information).
3. **Negative: experts share nothing (idea 3).** Cosine similarity between
   experts of a layer is 0.000 for `up_proj` and `down_proj` and at most 0.011
   on average for `gate_proj`. The mean expert explains 1.6 to 2.6% of the
   energy, against 1.6% expected for unrelated experts; the top 8 shared
   components explain 13 to 16% against 12.5%. Another expert's exponent at
   the same position lowers the entropy by 0.0001 bits or less. A base plus
   residual scheme has nothing to work with.
4. **Negative: context modelling gains nothing (idea 4).** The best context
   (row and column scale together) lowers the BF16 exponent entropy by 0.013
   of 2.57 bits (0.5%), and that estimate is biased towards overstating the
   gain. Neighbouring weights give 0.1% or less. For NF4 and uniform-grid
   codes every context gives under 0.1%. The order-0 bound of Phase 1 is the
   practical limit for lossless coding.

Limits:

- Idea 1 is judged on relative weight error, not on model output. Whether
  1.45x lower weight error at 4 bits improves perplexity was not measured.
- The comparison is with NF4, not with llama.cpp's Q4_K (4.5 bits per weight,
  two-level scales, optionally importance-weighted), which is what the Strix
  Halo machine actually runs. Q4_K error was not measured here.
- Entropy-coded weights have to be decoded before use, so idea 1 needs the
  same decode-on-demand machinery as the lossless path, in an engine that can
  be modified.
- Idea 3 does not test similarity up to a reordering of neurons.
- OLMoE only.

## Phase 2: routing traces and cache simulation

```bash
.venv/bin/python experiments/phase2_trace.py --quick     # 32 prompts, 64 tokens each (GPU)
.venv/bin/python experiments/phase2_trace.py             # 300 prompts, 256 tokens each (GPU, under a minute)
.venv/bin/python experiments/phase2_analyze.py [--quick] # CPU only, under a minute
```

`phase2_trace.py` runs OLMoE (BF16, on the GPU, one prompt per forward pass)
over 75 texts each of code (HumanEval), math (GSM8K), prose (WikiText-2) and
chat-style question and answer (Dolly), 60,530 tokens in all, and records the
8 experts chosen at each of the 16 layers. The traces are in
`results/phase2_traces.npz` (5.5 MB), so the analysis can be re-run without a
GPU. Routing was checked to be identical across two runs.

`phase2_analyze.py` splits the prompts in two halves: one to fit the fixed hot
set and the layer predictor, the other to report on. The cache holds
decompressed experts (one expert of one layer, 12.6 MB, is the unit; there are
1,024) and is driven token by token, layer by layer, as in generation.
Tables are in `results/phase2_table.md`.

![cache hit rate](results/phase2_cache.png)

(The LFU line is hidden under the fixed hot set line: they differ by less
than 0.2 points.)

| cache size, experts | % of experts | expert memory in total | LRU hit rate | LFU | fixed hot set | best possible | misses per token (LRU) |
|---|---|---|---|---|---|---|---|
| 128 | 12.5 | 10.2 GB | 27% | 25% | 25% | 58% | 93 |
| 256 | 25 | 11.8 GB | 53% | 41% | 41% | 76% | 60 |
| 339 (break-even) | 33 | 12.9 GB | 63% | 50% | 50% | 83% | 47 |
| 512 | 50 | 15.1 GB | 78% | 66% | 66% | 92% | 28 |
| 768 | 75 | 18.3 GB | 94% | 86% | 86% | 98% | 7 |

### Findings

1. **Negative: on OLMoE the cache does not pay.** At the break-even size
   (339 experts, where compressed experts plus the cache use as much memory
   as the plain model, 12.9 GB) LRU serves 63% of requests. The other 37% are
   47 decompressions per token: about 38 ms per token with the GPU decoder or
   95 ms with 8 CPU threads, by the Phase 1 fetch times. Saving 1 GB (256
   experts cached) costs 60 decompressions per token.
2. **Expert use is only mildly uneven.** Over all prompts the most used third
   of experts take half of all uses; 826 of 1,024 are needed to cover 90%.
   Every expert was used. Per layer, the effective number of experts in use is
   58 of 64.

   ![usage concentration](results/phase2_usage.png)
3. **A single kind of work is more concentrated.** Code alone: the top 8
   experts of a layer take 49% of uses (25% over all prompts), 131 experts
   cover half of all uses, and LRU at break-even reaches 75%. Math 66%, prose
   57%, chat 57%.
4. **Consecutive tokens share experts, but not enough.** A token reuses 40% of
   the previous token's experts in the same layer (16% if tokens are
   shuffled), highest in layers 4 to 8 (46 to 48%). 64% were used within the
   previous 4 tokens. Beyond 16 tokens the reuse is no higher than in
   shuffled text: the locality is short-range.
5. **LRU beats LFU by 13 points at break-even**, and LFU is no better than a
   fixed set of the most used experts. Recency matters more than frequency
   here.
6. **The best possible policy reaches 83% at break-even**, 20 points above
   LRU. Even with perfect knowledge of the future that is 22 decompressions
   per token.
7. **Layer N predicts layer N+1 fairly well.** From the 8 experts chosen in
   one layer, a table of co-occurrence counts names 56% of the next layer's 8
   experts in 8 guesses, 77% in 16 and 92% in 32 (the most used experts give
   25%, 41% and 66%). This is what prefetching in Phase 3 would use; it turns
   misses into background work but does not reduce them.

Limits:

- OLMoE activates 8 of 64 experts per layer (12.5%). Qwen3.8-Flash-Next
  activates 10 of 512 (2%), so its routing may be far more concentrated.
  These results do not transfer; that model's routing has not been measured.
- The cost per token uses Phase 1 fetch times for one expert at a time,
  not measured during inference. Batched decoding could be cheaper.
- Batch size 1 generation only. Processing a long prompt in one pass needs
  the union of experts over all its tokens at each layer, which is nearly all
  of them.
- Texts are run with their reference continuations, not the model's own
  generations. 300 prompts, 256 tokens at most.

### Qwen3.8-Flash-Next, traced on the Strix Halo

```bash
# on the Strix Halo: build experiments/llama_cpp_trace/ as an extra llama.cpp example, then run_trace.sh
.venv/bin/python experiments/phase2_import_llama_trace.py cache/traces/trace_flashnext.bin --tag flashnext
.venv/bin/python experiments/phase2_analyze.py --tag flashnext --model-name "Qwen3.8-Flash-Next (Q4)" --expert-mb 9.83
```

The same 300 prompts were run through the owner's 4-bit GGUF
(UD-Q4_K_XL, 104 GB, the "huihui abliterated v2" build) with llama.cpp on the
Strix Halo. `experiments/llama_cpp_trace/moe-trace.cpp` reads the expert
choices through llama.cpp's eval callback; llama.cpp itself is not modified
(commit 918fe468d, built in the machine's existing Vulkan container). 61,844
tokens, 48 layers, 10 of 512 experts per layer per token; 24,576 experts in
all. The model loaded in one minute and the run took four. Tables are in
`results/phase2_flashnext_table.md`.

![cache hit rate, Flash Next](results/phase2_flashnext_cache.png)

| experts held, % of all | LRU hit rate | best possible | fixed hot set | experts fetched per token (LRU) | OLMoE LRU hit rate, same % |
|---|---|---|---|---|---|
| 5 | 50% | 70% | 22% | 239 | n/a |
| 10 | 65% | 81% | 34% | 169 | n/a |
| 25 | 85% | 92% | 59% | 73 | 53% |
| 33 | 89% | 95% | 69% | 51 | 63% |
| 50 | 94% | 98% | 84% | 29 | 78% |
| 75 | 98.2% | 99.3% | 97% | 8.8 | 94% |
| 90 | 99.6% | 99.8% | 99.6% | 2.1 | 99% |

1. **Routing is far more local than on OLMoE.** With a quarter of the experts
   held, LRU serves 85% of requests (OLMoE: 53%). A token reuses 36% of the
   previous token's experts in the same layer, against 4% for shuffled
   tokens (OLMoE: 40% against 16%).
2. **But a token touches 480 experts, so misses stay numerous.** At 50% held
   there are still 29 fetches per token, at 75% about 9.
3. **No expert is dead weight.** 24,451 of 24,576 were used at least once in
   61,844 tokens; one category alone uses 94 to 97% of them. Nothing can be
   left out.
4. **Use is uneven but with a long tail**: 18% of experts take half of all
   uses, 58% take 90%, 84% take 99%.
5. **LRU beats a fixed hot set by a wide margin** (85% against 59% at a
   quarter held). Which experts are hot depends on the text at hand.
6. **The next layer is harder to predict** than on OLMoE: 39% of the next
   layer's 10 experts in 10 guesses, 56% in 20, 72% in 40.

What this means for running a higher-precision model in 128 GB (arithmetic
from the table, not measured):

| experts as | all experts | share that fits in 100 GB | LRU hit rate there | read from SSD per token |
|---|---|---|---|---|
| Q4 (now) | about 70 GB | all | 100% | none |
| Q8_0 | 128 GB | 78% | about 98.5% | about 7 experts, 38 MB |
| BF16 | 242 GB | 41% | about 92% | about 39 experts, 380 MB (255 MB if stored compressed) |

- **Q8 with paging looks feasible, BF16 does not.** 38 MB per token is on the
  order of 10 to 20 ms from an NVMe drive; 380 MB per token is not usable.
- Lossless compression plays a small part here: 6% on Q8. The gain comes
  from paging, which the routing locality makes possible.
- The 100 GB for experts is an assumption: it leaves about 22 GB for
  everything else and requires the n-gram table (102 GB as BF16) to be read
  from the SSD by lookup, which was not tested.
- llama.cpp's default memory-mapped loading already pages weights this way
  on the CPU backend, with the kernel as the cache. On the GPU backend the
  weights are copied into GPU buffers and cannot be paged. So the cheap test
  is the Q8 GGUF, memory-mapped, CPU only: not yet run (163 GB download).

Limits:

- Routing was measured on the 4-bit, abliterated build. The original model
  at Q8 or BF16 may route somewhat differently.
- 300 texts of at most 256 tokens, in a mixed order. Long single-topic
  sessions should do better, frequent topic changes worse.
- Prompt processing in a batch needs the union of experts over the batch;
  these figures are for token-by-token generation.
- Whether the run used the GPU was not recorded (`-ngl 999` was requested).

## Q8 larger than memory, paged by the kernel (measured on the Strix Halo)

```bash
# on the Strix Halo, in ~/lcmoe-work (needs the llama.cpp build and both GGUF files)
python3 strix_paging_bench.py --quick
python3 strix_paging_bench.py                     # -> results/strix_paging_bench.json, 12 minutes
python3 strix_paging_bench.py --configs q8-cpu --keep-cache --passes 1 --n-predict 400 \
    --prompt-ids 2,77,152,227,3,78,153,228,40,110,190,260 --out paging_bench_new_prompts
```

`experiments/strix_paging_bench.py` generates text with llama.cpp's
`llama-completion` (greedy, 600-character prompts from the Phase 2 set) in
three configurations. The Q8_0 GGUF is 162.6 GB; the machine has 122 GB
usable. Memory-mapped on the CPU backend, the kernel keeps what fits in the
page cache and reads the rest from the NVMe drive on demand.

| configuration | generation, tokens/s | prompt processing, tokens/s | read from disk per generated token |
|---|---|---|---|
| Q4, GPU (how the machine runs llama.cpp today) | 26.9 (2 runs) | 214 | none after loading |
| Q4, CPU, memory-mapped, fits in memory | 13.3 (7 runs: 12.2 to 13.7) | 67 | none once warm |
| Q8, CPU, memory-mapped, first pass from a cold cache | 9.1 (5 runs: 6.2 to 11.0) | 22 | 63 MB (median) |
| Q8, same 8 prompts again | 12.1 (5 runs: 11.7 to 12.2) | 42 | 3.9 MB |
| Q8, 12 prompts not seen before, 400 tokens | 11.9 (10 runs: 10.9 to 12.3) | 44 | 3.7 MB |

Speeds are over runs that generated at least 50 tokens; some runs ended early
at an end-of-text token.

1. **Q8 runs on this machine, at 12 tokens per second on the CPU**, although
   the file is 40 GB larger than memory. That is 90% of the speed of Q4 on
   the same CPU backend (13.3), where everything fits.
2. **Paging costs little once warm**: 2 to 14 MB read per generated token on
   prompts the cache had not seen, less than the 38 MB estimated from the
   routing traces. (The figure includes reads during loading and prompt
   processing, so it overstates generation alone.)
3. **Warm-up takes a few prompts.** From a cold cache the first prompts ran
   at 6 to 8 tokens per second, with 150 GB read over the first 8 prompts.
4. **Negative: it is less than half the speed of Q4 on the GPU** (26.9).
   The GPU backend copies weights into GPU buffers and cannot page them, so
   Q8 does not load there. Paging on the GPU would need engine changes.
5. Prompt processing is slower with Q8 paged (44 against 67 tokens per
   second on the CPU), as expected: a batch needs many more experts at once.

Not measured: whether Q8 output is better than Q4 (the reason to want it);
Halogen's speed with its own 4-bit format; contexts longer than about 550
tokens; behaviour when other programs want memory; long sessions. No
lossless compression is involved in this test: on Q8 it would shrink the
file by 6% (Phase 1), which would cut disk reads slightly and no more.

### On the GPU (the owner's requirement: CPU speeds are too slow)

Two follow-ups with llama.cpp's existing `--override-tensor` option, same
script (`--configs q8-hyb12,q8-hyb16` and `--configs q4-gpu-tablecpu,q4-gpu`),
results in `results/strix_paging_bench_{hybrid,tablecpu}.json`:

| configuration | generation, tokens/s | prompt processing, tokens/s |
|---|---|---|
| Q8, GPU, experts of the last 12 layers and the n-gram table memory-mapped on the CPU side | 12.6 to 14.8 | 14 |
| Q8, same with 16 layers on the CPU side | 11.3 to 13.2 | 10 |
| Q4, GPU, only the n-gram table memory-mapped on the CPU side | 26.4, 26.2 | 189 to 216 |
| Q4, GPU, everything on the GPU (same prompts) | 27.0, 26.6 | 198 to 227 |

1. **Negative: splitting Q8 between GPU and CPU by layer is no faster than
   the CPU alone** (12 to 15 tokens per second) and prompt processing is
   slower than on the CPU. One of the first runs also crashed with a Vulkan
   "device lost" error. Each load took a minute and read the file again.
2. **The n-gram table can leave the GPU at almost no cost**: 26.4 against
   27.0 tokens per second. It is read by lookup, so it can stay memory-mapped
   and paged from the SSD. In the Q4 file it is 28.8 GB.
3. That frees GPU memory for higher-precision experts. From the headers of
   the published files (not downloaded):

   | file (unsloth) | size | experts | n-gram table | must be on the GPU (experts + rest) |
   |---|---|---|---|---|
   | UD-Q4_K_XL (in use now) | 111 GB | 77 GB | 28.8 GB (4-bit) | 82.5 GB |
   | UD-Q5_K_XL | 158 GB | 98 GB | 54.4 GB (Q8) | 103.9 GB |
   | UD-Q6_K_XL | 169 GB | 109 GB | 54.4 GB (Q8) | 114.8 GB |

   With 122 GB usable, UD-Q5_K_XL would leave about 18 GB for the system,
   the context and the page cache of the table; UD-Q6_K_XL about 7 GB. Not
   yet tested: whether the part of the table in use fits in what is left.

