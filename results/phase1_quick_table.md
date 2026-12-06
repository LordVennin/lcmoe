# Phase 1 results (quick)

- **speeds**: single-threaded CPU, MB/s of uncompressed input, split/merge transform included; compress = best of N (1 run for zstd-19), decompress = best of N
- **gpu**: GPU codec speeds not measured: no CUDA device on this machine
- **dfloat11**: not usable (ModuleNotFoundError: No module named 'cupy'); replaced by computed Huffman-on-exponent size
- **sampling**: entropy on all tensors; codecs on <= 16 MB per group (seeded), each tensor compressed independently
- **quantized**: codes only (scales excluded); int8/int4 = per-row absmax uniform, nf4 = bitsandbytes-style blocks of 64

## Bit-field entropy (all tensors)

| group      |   tensors |   size_mb |   H_sign_bits(of 1) |   H_exponent_bits(of 8) |   H_mantissa_bits(of 7) |   H_sum_fields(of 16) |   H_joint16_bits(of 16) |   distinct_exponents |   order0_bound_ratio |
|:-----------|----------:|----------:|--------------------:|------------------------:|------------------------:|----------------------:|------------------------:|---------------------:|---------------------:|
| expert     |       384 |  1610.613 |               1.000 |                   2.561 |                   6.972 |                10.534 |                  10.484 |                   53 |                1.526 |
| attention  |        12 |    67.125 |               1.000 |                   3.446 |                   6.972 |                11.418 |                  11.397 |                   45 |                1.404 |
| embeddings |         2 |   412.090 |               1.000 |                   2.785 |                   6.972 |                10.757 |                  10.727 |                   56 |                1.492 |
| router     |         2 |     0.524 |               1.000 |                   2.692 |                   6.970 |                10.663 |                  10.617 |                   24 |                1.507 |
| norm       |         5 |     0.020 |               0.009 |                   2.653 |                   6.843 |                 9.505 |                   8.739 |                   21 |                1.831 |

## Quantized expert codes

| variant   |   code_bits |   H_code_bits |   order0_bound_ratio |
|:----------|------------:|--------------:|---------------------:|
| int8      |           8 |         7.226 |                1.107 |
| int4      |           4 |         3.063 |                1.306 |
| nf4       |           4 |         3.880 |                1.031 |

## Compression (ratio = original / compressed)

### expert / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound, 16-bit symbols [computed] |     1610.613 |   1.526 |           65.524 |         nan     |           nan     |            10.484 |
| dfloat11-style huffman(exp) [computed]           |     1610.613 |   1.510 |           66.228 |         nan     |           nan     |            10.596 |
| fieldsplit+zstd-19                               |       16.800 |   1.510 |           66.243 |           3.477 |           749.571 |            10.599 |
| bytesplit+zstd-19                                |       16.800 |   1.498 |           66.771 |           3.358 |          1248.324 |            10.683 |
| fieldsplit+zstd-3                                |       16.800 |   1.423 |           70.292 |         272.533 |           633.579 |            11.247 |
| bytesplit+zstd-3                                 |       16.800 |   1.413 |           70.763 |         270.496 |          1018.141 |            11.322 |
| zstd-19                                          |       16.800 |   1.303 |           76.762 |           3.449 |           642.686 |            12.282 |
| zstd-3                                           |       16.800 |   1.287 |           77.714 |         775.213 |          1068.247 |            12.434 |
| fieldsplit+lz4                                   |       16.800 |   1.211 |           82.566 |         401.194 |           828.733 |            13.211 |
| bytesplit+lz4                                    |       16.800 |   1.198 |           83.445 |         445.666 |          1104.641 |            13.351 |
| lz4                                              |       16.800 |   0.996 |          100.392 |        2774.139 |          5019.333 |            16.063 |

### expert / int8

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |        8.389 |   1.107 |           90.323 |         nan     |           nan     |             7.226 |
| zstd-3                           |        8.400 |   1.098 |           91.081 |         935.849 |          1167.305 |             7.286 |
| zstd-19                          |        8.400 |   1.097 |           91.126 |          11.051 |          1084.431 |             7.290 |
| lz4                              |        8.400 |   0.996 |          100.392 |        4176.878 |          5319.126 |             8.031 |

### expert / int4

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |        4.194 |   1.306 |           76.574 |         nan     |           nan     |             3.063 |
| zstd-3                           |        4.200 |   1.292 |           77.425 |         945.345 |          1226.112 |             3.097 |
| zstd-19                          |        4.200 |   1.290 |           77.534 |           9.336 |          1087.183 |             3.101 |
| lz4                              |        4.200 |   0.996 |          100.392 |        4860.437 |          7811.989 |             4.016 |

### expert / nf4

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |        4.194 |   1.031 |           97.008 |         nan     |           nan     |             3.880 |
| zstd-19                          |        4.200 |   1.026 |           97.459 |          17.419 |          1089.725 |             3.898 |
| zstd-3                           |        4.200 |   1.026 |           97.508 |         605.674 |          1201.163 |             3.900 |
| lz4                              |        4.200 |   0.996 |          100.392 |        4318.775 |          8082.975 |             4.016 |

### attention / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| fieldsplit+zstd-19                               |       16.800 |   1.447 |           69.120 |           2.796 |           362.281 |            11.059 |
| bytesplit+zstd-19                                |       16.800 |   1.445 |           69.199 |           2.854 |           928.157 |            11.072 |
| order-0 entropy bound, 16-bit symbols [computed] |       67.125 |   1.404 |           71.233 |         nan     |           nan     |            11.397 |
| fieldsplit+zstd-3                                |       16.800 |   1.397 |           71.581 |         277.621 |           664.203 |            11.453 |
| dfloat11-style huffman(exp) [computed]           |       67.125 |   1.393 |           71.808 |         nan     |           nan     |            11.489 |
| bytesplit+zstd-3                                 |       16.800 |   1.388 |           72.070 |         285.016 |           936.712 |            11.531 |
| zstd-19                                          |       16.800 |   1.266 |           79.015 |           2.943 |           711.018 |            12.642 |
| zstd-3                                           |       16.800 |   1.262 |           79.222 |         697.241 |          1051.219 |            12.676 |
| fieldsplit+lz4                                   |       16.800 |   1.177 |           84.947 |         458.143 |           636.184 |            13.591 |
| bytesplit+lz4                                    |       16.800 |   1.160 |           86.179 |         480.687 |          1414.665 |            13.789 |
| lz4                                              |       16.800 |   0.996 |          100.392 |        3359.729 |          5220.782 |            16.063 |

### embeddings / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound, 16-bit symbols [computed] |      412.090 |   1.492 |           67.041 |         nan     |           nan     |            10.727 |
| dfloat11-style huffman(exp) [computed]           |      412.090 |   1.477 |           67.707 |         nan     |           nan     |            10.833 |
| fieldsplit+zstd-19                               |       67.100 |   1.476 |           67.766 |           1.431 |           286.958 |            10.843 |
| bytesplit+zstd-19                                |       67.100 |   1.452 |           68.882 |           1.345 |           652.046 |            11.021 |
| fieldsplit+zstd-3                                |       67.100 |   1.416 |           70.635 |         192.910 |           396.730 |            11.302 |
| bytesplit+zstd-3                                 |       67.100 |   1.402 |           71.347 |         181.256 |           298.896 |            11.415 |
| zstd-19                                          |       67.100 |   1.295 |           77.243 |           1.657 |           559.943 |            12.359 |
| zstd-3                                           |       67.100 |   1.276 |           78.355 |         461.629 |           664.451 |            12.537 |
| fieldsplit+lz4                                   |       67.100 |   1.206 |           82.898 |         203.906 |           371.669 |            13.264 |
| bytesplit+lz4                                    |       67.100 |   1.187 |           84.258 |         213.929 |           691.163 |            13.481 |
| lz4                                              |       67.100 |   0.996 |          100.392 |         715.963 |           892.785 |            16.063 |

### router / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound, 16-bit symbols [computed] |        0.524 |   1.507 |           66.356 |         nan     |           nan     |            10.617 |
| dfloat11-style huffman(exp) [computed]           |        0.524 |   1.490 |           67.128 |         nan     |           nan     |            10.741 |
| fieldsplit+zstd-19                               |        0.500 |   1.489 |           67.165 |           5.313 |           623.336 |            10.746 |
| bytesplit+zstd-19                                |        0.500 |   1.476 |           67.734 |           5.616 |          1069.639 |            10.837 |
| fieldsplit+zstd-3                                |        0.500 |   1.413 |           70.791 |         252.647 |           770.703 |            11.327 |
| bytesplit+zstd-3                                 |        0.500 |   1.402 |           71.302 |         236.225 |          1094.465 |            11.408 |
| zstd-19                                          |        0.500 |   1.277 |           78.306 |           7.345 |           623.134 |            12.529 |
| zstd-3                                           |        0.500 |   1.272 |           78.634 |         587.136 |           901.336 |            12.581 |
| fieldsplit+lz4                                   |        0.500 |   1.183 |           84.532 |         473.345 |           828.304 |            13.525 |
| bytesplit+lz4                                    |        0.500 |   1.163 |           86.013 |         504.919 |          1741.740 |            13.762 |
| lz4                                              |        0.500 |   0.996 |          100.393 |        2627.510 |          6263.446 |            16.063 |

### norm / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| fieldsplit+zstd-19                               |        0.000 |   2.020 |           49.497 |           5.128 |           181.382 |             7.920 |
| bytesplit+zstd-19                                |        0.000 |   2.019 |           49.531 |           4.551 |           146.553 |             7.925 |
| bytesplit+zstd-3                                 |        0.000 |   1.945 |           51.406 |         146.723 |           276.873 |             8.225 |
| fieldsplit+zstd-3                                |        0.000 |   1.930 |           51.821 |         147.876 |           216.241 |             8.291 |
| order-0 entropy bound, 16-bit symbols [computed] |        0.020 |   1.831 |           54.621 |         nan     |           nan     |             8.739 |
| zstd-19                                          |        0.000 |   1.679 |           59.561 |          10.246 |           316.827 |             9.530 |
| zstd-3                                           |        0.000 |   1.650 |           60.615 |         120.831 |           295.714 |             9.698 |
| bytesplit+lz4                                    |        0.000 |   1.533 |           65.249 |         185.701 |           343.676 |            10.440 |
| dfloat11-style huffman(exp) [computed]           |        0.020 |   1.491 |           67.049 |         nan     |           nan     |            10.728 |
| fieldsplit+lz4                                   |        0.000 |   1.390 |           71.919 |         168.069 |           261.849 |            11.507 |
| lz4                                              |        0.000 |   1.061 |           94.233 |         318.042 |           685.133 |            15.077 |
