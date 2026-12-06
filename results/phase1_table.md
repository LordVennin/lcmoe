# Phase 1 results (full)

- **speeds**: single-threaded CPU, MB/s of uncompressed input, split/merge transform included; compress = best of N (1 run for zstd-19), decompress = best of N
- **gpu**: GPU codec speeds not measured: no CUDA device on this machine
- **dfloat11**: not usable (ModuleNotFoundError: No module named 'cupy'); replaced by computed Huffman-on-exponent size
- **sampling**: entropy on all tensors; codecs on <= 128 MB per group (seeded), each tensor compressed independently
- **quantized**: codes only (scales excluded); int8/int4 = per-row absmax uniform, nf4 = bitsandbytes-style blocks of 64

## Bit-field entropy (all tensors)

| group      |   tensors |   size_mb |   H_sign_bits(of 1) |   H_exponent_bits(of 8) |   H_mantissa_bits(of 7) |   H_sum_fields(of 16) |   H_joint16_bits(of 16) |   distinct_exponents |   order0_bound_ratio |
|:-----------|----------:|----------:|--------------------:|------------------------:|------------------------:|----------------------:|------------------------:|---------------------:|---------------------:|
| expert     |      3072 | 12884.902 |               1.000 |                   2.567 |                   6.972 |                10.539 |                  10.490 |                   54 |                1.525 |
| attention  |        96 |   537.002 |               1.000 |                   3.017 |                   6.972 |                10.989 |                  10.955 |                  128 |                1.461 |
| embeddings |         2 |   412.090 |               1.000 |                   2.785 |                   6.972 |                10.757 |                  10.727 |                   56 |                1.492 |
| router     |        16 |     4.194 |               1.000 |                   2.755 |                   6.971 |                10.726 |                  10.695 |                   29 |                1.496 |
| norm       |        33 |     0.135 |               0.002 |                   2.884 |                   6.898 |                 9.783 |                   9.351 |                   21 |                1.711 |

## Quantized expert codes

| variant   |   code_bits |   H_code_bits |   order0_bound_ratio |
|:----------|------------:|--------------:|---------------------:|
| int8      |           8 |         7.183 |                1.114 |
| int4      |           4 |         3.020 |                1.325 |
| nf4       |           4 |         3.879 |                1.031 |

## Compression (ratio = original / compressed)

### expert / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound, 16-bit symbols [computed] |    12884.902 |   1.525 |           65.563 |         nan     |           nan     |            10.490 |
| dfloat11-style huffman(exp) [computed]           |    12884.902 |   1.509 |           66.279 |         nan     |           nan     |            10.605 |
| fieldsplit+zstd-19                               |      130.000 |   1.508 |           66.328 |           3.152 |          1061.293 |            10.613 |
| bytesplit+zstd-19                                |      130.000 |   1.496 |           66.867 |           3.101 |          1499.194 |            10.699 |
| fieldsplit+zstd-3                                |      130.000 |   1.422 |           70.336 |         294.328 |           847.684 |            11.254 |
| bytesplit+zstd-3                                 |      130.000 |   1.411 |           70.881 |         296.119 |          1127.209 |            11.341 |
| zstd-19                                          |      130.000 |   1.295 |           77.216 |           3.008 |           720.856 |            12.355 |
| zstd-3                                           |      130.000 |   1.285 |           77.812 |         820.224 |          1081.875 |            12.450 |
| fieldsplit+lz4                                   |      130.000 |   1.210 |           82.638 |         442.172 |           941.063 |            13.222 |
| bytesplit+lz4                                    |      130.000 |   1.195 |           83.687 |         506.456 |          1464.200 |            13.390 |
| lz4                                              |      130.000 |   0.996 |          100.392 |        4912.178 |          6270.657 |            16.063 |

### expert / int8

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |       65.012 |   1.114 |           89.781 |         nan     |           nan     |             7.183 |
| zstd-3                           |       65.000 |   1.104 |           90.559 |         985.239 |          1259.307 |             7.245 |
| zstd-19                          |       65.000 |   1.104 |           90.617 |           9.704 |          1128.093 |             7.249 |
| lz4                              |       65.000 |   0.996 |          100.392 |        5562.950 |          6580.582 |             8.031 |

### expert / int4

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |       32.506 |   1.325 |           75.493 |         nan     |           nan     |             3.020 |
| zstd-3                           |       32.500 |   1.310 |           76.365 |         989.167 |          1329.323 |             3.055 |
| zstd-19                          |       32.500 |   1.305 |           76.617 |           7.886 |          1102.626 |             3.065 |
| lz4                              |       32.500 |   0.996 |          100.377 |        6488.950 |         10114.383 |             4.015 |

### expert / nf4

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |       32.506 |   1.031 |           96.969 |         nan     |           nan     |             3.879 |
| zstd-19                          |       32.500 |   1.026 |           97.420 |          14.636 |          1131.304 |             3.897 |
| zstd-3                           |       32.500 |   1.026 |           97.462 |         639.393 |          1229.419 |             3.898 |
| lz4                              |       32.500 |   0.996 |          100.392 |        6254.658 |          8336.393 |             4.016 |

### attention / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| fieldsplit+zstd-19                               |      134.300 |   1.486 |           67.291 |           2.447 |           772.660 |            10.767 |
| bytesplit+zstd-19                                |      134.300 |   1.474 |           67.820 |           2.410 |          1198.415 |            10.851 |
| order-0 entropy bound, 16-bit symbols [computed] |      537.002 |   1.461 |           68.468 |         nan     |           nan     |            10.955 |
| dfloat11-style huffman(exp) [computed]           |      537.002 |   1.447 |           69.124 |         nan     |           nan     |            11.060 |
| fieldsplit+zstd-3                                |      134.300 |   1.415 |           70.681 |         274.978 |           664.544 |            11.309 |
| bytesplit+zstd-3                                 |      134.300 |   1.404 |           71.205 |         275.711 |          1040.198 |            11.393 |
| zstd-19                                          |      134.300 |   1.289 |           77.571 |           2.393 |           682.850 |            12.411 |
| zstd-3                                           |      134.300 |   1.277 |           78.320 |         750.557 |          1053.793 |            12.531 |
| fieldsplit+lz4                                   |      134.300 |   1.201 |           83.234 |         448.023 |           935.234 |            13.317 |
| bytesplit+lz4                                    |      134.300 |   1.185 |           84.377 |         486.754 |          1456.401 |            13.500 |
| lz4                                              |      134.300 |   0.996 |          100.392 |        4597.064 |          5671.345 |            16.063 |

### embeddings / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| fieldsplit+zstd-19                               |      134.200 |   1.493 |           66.969 |           1.532 |           389.080 |            10.715 |
| order-0 entropy bound, 16-bit symbols [computed] |      412.090 |   1.492 |           67.041 |         nan     |           nan     |            10.727 |
| dfloat11-style huffman(exp) [computed]           |      412.090 |   1.477 |           67.707 |         nan     |           nan     |            10.833 |
| bytesplit+zstd-19                                |      134.200 |   1.472 |           67.916 |           1.447 |           752.190 |            10.867 |
| fieldsplit+zstd-3                                |      134.200 |   1.418 |           70.503 |         213.132 |           421.502 |            11.281 |
| bytesplit+zstd-3                                 |      134.200 |   1.403 |           71.280 |         225.151 |           694.371 |            11.405 |
| zstd-19                                          |      134.200 |   1.300 |           76.948 |           1.758 |           535.554 |            12.312 |
| zstd-3                                           |      134.200 |   1.279 |           78.164 |         542.073 |           785.584 |            12.506 |
| fieldsplit+lz4                                   |      134.200 |   1.209 |           82.733 |         268.011 |           408.394 |            13.237 |
| bytesplit+lz4                                    |      134.200 |   1.187 |           84.274 |         311.683 |           576.944 |            13.484 |
| lz4                                              |      134.200 |   0.996 |          100.392 |         929.440 |           957.291 |            16.063 |

### router / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound, 16-bit symbols [computed] |        4.194 |   1.496 |           66.845 |         nan     |           nan     |            10.695 |
| fieldsplit+zstd-19                               |        4.200 |   1.491 |           67.060 |           5.536 |          1531.497 |            10.730 |
| dfloat11-style huffman(exp) [computed]           |        4.194 |   1.481 |           67.512 |         nan     |           nan     |            10.802 |
| bytesplit+zstd-19                                |        4.200 |   1.478 |           67.680 |           5.838 |          1662.687 |            10.829 |
| fieldsplit+zstd-3                                |        4.200 |   1.414 |           70.724 |         301.769 |          1394.986 |            11.316 |
| bytesplit+zstd-3                                 |        4.200 |   1.405 |           71.154 |         284.042 |          1197.268 |            11.385 |
| zstd-19                                          |        4.200 |   1.274 |           78.475 |           7.503 |           831.747 |            12.556 |
| zstd-3                                           |        4.200 |   1.273 |           78.538 |         753.665 |          1041.474 |            12.566 |
| fieldsplit+lz4                                   |        4.200 |   1.186 |           84.294 |         580.405 |          1932.483 |            13.487 |
| bytesplit+lz4                                    |        4.200 |   1.171 |           85.422 |         588.423 |          2010.306 |            13.668 |
| lz4                                              |        4.200 |   0.996 |          100.392 |       11400.756 |         21563.658 |            16.063 |

### norm / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| bytesplit+zstd-19                                |        0.100 |   2.410 |           41.485 |           4.755 |           453.645 |             6.638 |
| fieldsplit+zstd-19                               |        0.100 |   2.389 |           41.863 |           4.406 |           331.710 |             6.698 |
| bytesplit+zstd-3                                 |        0.100 |   2.327 |           42.974 |         282.427 |           450.207 |             6.876 |
| fieldsplit+zstd-3                                |        0.100 |   2.302 |           43.444 |         242.088 |           334.416 |             6.951 |
| zstd-19                                          |        0.100 |   1.962 |           50.962 |           9.002 |           536.884 |             8.154 |
| zstd-3                                           |        0.100 |   1.882 |           53.129 |         176.030 |           520.159 |             8.501 |
| order-0 entropy bound, 16-bit symbols [computed] |        0.135 |   1.711 |           58.441 |         nan     |           nan     |             9.351 |
| bytesplit+lz4                                    |        0.100 |   1.681 |           59.494 |         687.081 |           816.725 |             9.519 |
| fieldsplit+lz4                                   |        0.100 |   1.578 |           63.385 |         476.820 |           512.215 |            10.142 |
| dfloat11-style huffman(exp) [computed]           |        0.135 |   1.461 |           68.454 |         nan     |           nan     |            10.953 |
| lz4                                              |        0.100 |   1.157 |           86.394 |         616.313 |          1826.076 |            13.823 |
