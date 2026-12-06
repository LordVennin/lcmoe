# Survey of Qwen/Qwen3.8-Flash-Next

- **source**: Qwen/Qwen3.8-Flash-Next: safetensors headers for parameter counts; 3 x 16 MB byte ranges per tensor group for ratios. The model was not downloaded or run
- **compressed_gb**: group size x the bytesplit+zstd-19 ratio measured on that group's samples; groups too small to sample are counted uncompressed
- **budget**: 128 GB is the machine's total memory; the OS, context and working buffers also come out of it, so 'fits' here is optimistic
- **gguf sizes**: file sizes listed by ggml-org/Qwen3.8-Flash-Next-GGUF; not measured here
- **moe**: {"num_hidden_layers": 48, "num_experts": 512, "num_experts_per_tok": 10, "hidden_size": 2560, "moe_intermediate_size": 640}

## Parameters and lossless ratio by tensor group

| group                  |   tensors |   params_b |   bf16_gb |   sampled_mb |   ratio_bytesplit_zstd19 |   ratio_fieldsplit_zstd19 |   order0_bound_ratio |   H_exponent_bits |   compressed_gb |
|:-----------------------|----------:|-----------:|----------:|-------------:|-------------------------:|--------------------------:|---------------------:|------------------:|----------------:|
| expert FFN             |        98 |    123.313 |   246.625 |       50.332 |                    1.498 |                     1.509 |                1.526 |             2.558 |         164.645 |
| n-gram embedding table |       128 |     51.200 |   102.400 |       50.332 |                    1.487 |                     1.509 |                1.527 |             2.554 |          68.860 |
| everything else        |      1097 |      3.767 |     7.534 |       50.332 |                    1.487 |                     1.500 |                1.514 |             2.634 |           5.066 |
| token embeddings       |         2 |      1.271 |     2.543 |       33.554 |                    1.490 |                     1.505 |                1.517 |             2.619 |           1.707 |
| vision                 |       333 |      0.449 |     0.898 |       33.554 |                    1.613 |                     1.616 |                1.529 |             2.547 |           0.557 |

Total: 360.0 GB as BF16, 240.8 GB losslessly compressed (1.495x).

## Size against a 128 GB machine

| format                             |   size_gb | fits_in_budget   |   times_budget |
|:-----------------------------------|----------:|:-----------------|---------------:|
| BF16, as published                 |    360.00 | False            |           2.81 |
| BF16, lossless (bytesplit+zstd-19) |    240.83 | False            |           1.88 |
| GGUF Q8_0                          |    162.62 | False            |           1.27 |
| GGUF NVFP4                         |    128.59 | False            |           1.00 |
| GGUF IQ4_NL                        |    102.05 | True             |           0.80 |
| GGUF Q2_K                          |     83.13 | True             |           0.65 |
