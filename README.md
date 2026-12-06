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
| 1 | How compressible are the weights? | done, see findings below |
| 1b | Can anything beat the lossless floor? | script written, not yet run in full |
| 2 | How predictable is routing, and how well does an expert cache work? | not started |
| 3 | Working prototype: compressed experts + on-demand cache, bit-exact | not started |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# model weights (13.8 GB) go to models/, which is gitignored
.venv/bin/hf download allenai/OLMoE-1B-7B-0924 --local-dir models/OLMoE-1B-7B-0924
```

`requirements.txt` pins the CPU build of torch, because the first runs were
on a machine without a GPU. On a CUDA machine follow the comment at the top of
that file.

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
    `dfloat11` package itself installs but cannot be imported without CuPy and
    a CUDA GPU, so it was not run.
- **Quantized experts**: the same sampled expert tensors quantized to int8
  (per-row absmax), int4 (per-row absmax, uniform) and NF4
  (bitsandbytes-style), then compressed, to see what lossless compression adds
  on top of quantization.
- Speeds are single-threaded CPU, in MB/s of uncompressed data, including the
  split/merge transform. GPU speeds are recorded as empty: no GPU was
  available.

Outputs: `results/phase1_table.md` (all tables), `phase1_entropy.csv`,
`phase1_compression.csv`, `phase1_expert_layers.csv`, `phase1.json`,
`phase1_ratio.png`, `phase1_quant.png`.

### Findings

Run on a 4-core Xeon VM (AVX, no GPU), 15 GB RAM. Full tables:
[`results/phase1_table.md`](results/phase1_table.md).

![ratio by group](results/phase1_ratio.png)
![on top of quantization](results/phase1_quant.png)

Expert weights, BF16 (12.88 GB, 93% of the model; codecs measured on a 130 MB
sample, entropy on all of it):

| method | ratio | size | compress MB/s | decompress MB/s |
|---|---|---|---|---|
| order-0 entropy bound (computed) | 1.525 | 65.6% | | |
| Huffman on exponent, DFloat11-style (computed) | 1.509 | 66.3% | | |
| fieldsplit + zstd-19 | 1.508 | 66.3% | 3 | 1060 |
| bytesplit + zstd-19 | 1.496 | 66.9% | 3 | 1500 |
| fieldsplit + zstd-3 | 1.422 | 70.3% | 294 | 850 |
| bytesplit + zstd-3 | 1.411 | 70.9% | 296 | 1130 |
| zstd-19, no split | 1.295 | 77.2% | 3 | 720 |
| zstd-3, no split | 1.285 | 77.8% | 820 | 1080 |
| bytesplit + lz4 | 1.195 | 83.7% | 506 | 1460 |
| lz4, no split | 0.996 | 100.4% | 4900 | 6300 |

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
5. **Decompression is roughly 1 to 1.5 GB/s per core**, so one 12.6 MB expert
   takes about 8 to 12 ms. A token uses 16 x 8 = 128 experts; with no cache
   that is over a second of decompression per token on one core. Whether the
   idea is practical therefore depends on the cache hit rate (Phase 2).
6. **The cache eats the savings quickly.** Compression saves about 4.2 MB per
   expert, and a decompressed expert in the cache costs 12.6 MB. If the
   compressed copies stay in memory, net savings reach zero when the cache
   holds about 34% of the experts (around 345 of 1024).

Negative results:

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

Not measured:

- **GPU compression and decompression speeds**: no GPU on this machine.
- **The `dfloat11` package**: it needs CuPy and CUDA to import. Its ratio
  should be the computed 1.509x.
- Speeds are single runs on a shared VM and moved by about 30% between runs;
  treat them as rough. Multi-threaded decompression was not tested.

Choice for Phase 3: **bytesplit + zstd-19** (0.8% larger than field split,
about 40% faster to decode), to be revisited if a faster field merge is written.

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

Not yet run in full. Run the default command, then write the findings here,
including negative results.
