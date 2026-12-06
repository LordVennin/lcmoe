# Phase 1 results (quick)

- **speeds**: single-threaded CPU, MB/s of uncompressed input, split/merge transform included; compress = best of N (1 run for zstd-19), decompress = best of N
- **gpu**: GPU codec speeds not measured: needs nvCOMP, not wired up in Phase 1
- **dfloat11**: installed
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
| fieldsplit+zstd-19                               |       16.800 |   1.510 |           66.243 |           6.244 |          1823.642 |            10.599 |
| bytesplit+zstd-19                                |       16.800 |   1.498 |           66.771 |           6.253 |          1940.098 |            10.683 |
| fieldsplit+zstd-3                                |       16.800 |   1.423 |           70.292 |         326.835 |          1284.498 |            11.247 |
| bytesplit+zstd-3                                 |       16.800 |   1.413 |           70.763 |         291.415 |          1268.808 |            11.322 |
| zstd-19                                          |       16.800 |   1.303 |           76.762 |           9.047 |           718.974 |            12.282 |
| zstd-3                                           |       16.800 |   1.287 |           77.714 |         944.185 |          1178.481 |            12.434 |
| fieldsplit+lz4                                   |       16.800 |   1.211 |           82.566 |         686.490 |          1987.241 |            13.211 |
| bytesplit+lz4                                    |       16.800 |   1.198 |           83.445 |         633.999 |          2309.573 |            13.351 |
| lz4                                              |       16.800 |   0.996 |          100.392 |        9629.328 |         21985.376 |            16.063 |

### expert / int8

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |        8.389 |   1.107 |           90.323 |         nan     |           nan     |             7.226 |
| zstd-3                           |        8.400 |   1.098 |           91.081 |        1070.599 |          1384.210 |             7.286 |
| zstd-19                          |        8.400 |   1.097 |           91.126 |          19.848 |          1349.950 |             7.290 |
| lz4                              |        8.400 |   0.996 |          100.392 |       16301.854 |         13105.603 |             8.031 |

### expert / int4

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |        4.194 |   1.306 |           76.574 |         nan     |           nan     |             3.063 |
| zstd-3                           |        4.200 |   1.292 |           77.425 |        1111.048 |          1490.708 |             3.097 |
| zstd-19                          |        4.200 |   1.290 |           77.534 |          15.926 |          1406.422 |             3.101 |
| lz4                              |        4.200 |   0.996 |          100.392 |       13335.656 |         24138.629 |             4.016 |

### expert / nf4

| method                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:---------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound [computed] |        4.194 |   1.031 |           97.008 |         nan     |           nan     |             3.880 |
| zstd-19                          |        4.200 |   1.026 |           97.459 |          27.818 |          1316.442 |             3.898 |
| zstd-3                           |        4.200 |   1.026 |           97.508 |         669.711 |          1383.035 |             3.900 |
| lz4                              |        4.200 |   0.996 |          100.392 |       14032.513 |         23358.918 |             4.016 |

### attention / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| fieldsplit+zstd-19                               |       16.800 |   1.447 |           69.120 |           6.058 |          1035.867 |            11.059 |
| bytesplit+zstd-19                                |       16.800 |   1.445 |           69.199 |           5.980 |          1315.326 |            11.072 |
| order-0 entropy bound, 16-bit symbols [computed] |       67.125 |   1.404 |           71.233 |         nan     |           nan     |            11.397 |
| fieldsplit+zstd-3                                |       16.800 |   1.397 |           71.581 |         312.080 |          1188.549 |            11.453 |
| dfloat11-style huffman(exp) [computed]           |       67.125 |   1.393 |           71.808 |         nan     |           nan     |            11.489 |
| bytesplit+zstd-3                                 |       16.800 |   1.388 |           72.070 |         299.399 |          1120.205 |            11.531 |
| zstd-19                                          |       16.800 |   1.266 |           79.015 |           8.055 |           796.754 |            12.642 |
| zstd-3                                           |       16.800 |   1.262 |           79.222 |         850.889 |          1188.015 |            12.676 |
| fieldsplit+lz4                                   |       16.800 |   1.177 |           84.947 |         716.325 |          1736.673 |            13.591 |
| bytesplit+lz4                                    |       16.800 |   1.160 |           86.179 |         691.163 |          2413.338 |            13.789 |
| lz4                                              |       16.800 |   0.996 |          100.392 |        9266.917 |         18151.437 |            16.063 |

### embeddings / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound, 16-bit symbols [computed] |      412.090 |   1.492 |           67.041 |         nan     |           nan     |            10.727 |
| dfloat11-style huffman(exp) [computed]           |      412.090 |   1.477 |           67.707 |         nan     |           nan     |            10.833 |
| fieldsplit+zstd-19                               |       67.100 |   1.476 |           67.766 |           3.630 |           646.268 |            10.843 |
| bytesplit+zstd-19                                |       67.100 |   1.452 |           68.882 |           3.710 |           773.077 |            11.021 |
| fieldsplit+zstd-3                                |       67.100 |   1.416 |           70.635 |         274.873 |           627.549 |            11.302 |
| bytesplit+zstd-3                                 |       67.100 |   1.402 |           71.347 |         279.710 |           760.851 |            11.415 |
| zstd-19                                          |       67.100 |   1.295 |           77.243 |           5.079 |           565.235 |            12.359 |
| zstd-3                                           |       67.100 |   1.276 |           78.355 |         696.918 |           795.756 |            12.537 |
| fieldsplit+lz4                                   |       67.100 |   1.206 |           82.898 |         395.628 |           587.170 |            13.264 |
| bytesplit+lz4                                    |       67.100 |   1.187 |           84.258 |         491.780 |           730.483 |            13.481 |
| lz4                                              |       67.100 |   0.996 |          100.392 |        1108.663 |          1087.183 |            16.063 |

### router / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| order-0 entropy bound, 16-bit symbols [computed] |        0.524 |   1.507 |           66.356 |         nan     |           nan     |            10.617 |
| dfloat11-style huffman(exp) [computed]           |        0.524 |   1.490 |           67.128 |         nan     |           nan     |            10.741 |
| fieldsplit+zstd-19                               |        0.500 |   1.489 |           67.165 |           6.128 |          1792.376 |            10.746 |
| bytesplit+zstd-19                                |        0.500 |   1.476 |           67.734 |           6.268 |          1776.104 |            10.837 |
| fieldsplit+zstd-3                                |        0.500 |   1.413 |           70.791 |         362.061 |          1363.313 |            11.327 |
| bytesplit+zstd-3                                 |        0.500 |   1.402 |           71.302 |         311.005 |          1396.433 |            11.408 |
| zstd-19                                          |        0.500 |   1.277 |           78.306 |          11.580 |           757.031 |            12.529 |
| zstd-3                                           |        0.500 |   1.272 |           78.634 |         686.062 |          1122.461 |            12.581 |
| fieldsplit+lz4                                   |        0.500 |   1.183 |           84.532 |         708.308 |          1976.663 |            13.525 |
| bytesplit+lz4                                    |        0.500 |   1.163 |           86.013 |         704.974 |          2266.721 |            13.762 |
| lz4                                              |        0.500 |   0.996 |          100.393 |        6099.280 |          9370.820 |            16.063 |

### norm / bf16

| method                                           |   sampled_mb |   ratio |   compressed_pct |   compress_mb_s |   decompress_mb_s |   bits_per_weight |
|:-------------------------------------------------|-------------:|--------:|-----------------:|----------------:|------------------:|------------------:|
| fieldsplit+zstd-19                               |        0.000 |   2.020 |           49.497 |           5.380 |           188.410 |             7.920 |
| bytesplit+zstd-19                                |        0.000 |   2.019 |           49.531 |           4.689 |           265.148 |             7.925 |
| bytesplit+zstd-3                                 |        0.000 |   1.945 |           51.406 |         177.377 |           308.946 |             8.225 |
| fieldsplit+zstd-3                                |        0.000 |   1.930 |           51.821 |         147.211 |           215.829 |             8.291 |
| order-0 entropy bound, 16-bit symbols [computed] |        0.020 |   1.831 |           54.621 |         nan     |           nan     |             8.739 |
| zstd-19                                          |        0.000 |   1.679 |           59.561 |          10.400 |           403.229 |             9.530 |
| zstd-3                                           |        0.000 |   1.650 |           60.615 |         153.466 |           348.596 |             9.698 |
| bytesplit+lz4                                    |        0.000 |   1.533 |           65.249 |         381.378 |           487.619 |            10.440 |
| dfloat11-style huffman(exp) [computed]           |        0.020 |   1.491 |           67.049 |         nan     |           nan     |            10.728 |
| fieldsplit+lz4                                   |        0.000 |   1.390 |           71.919 |         230.164 |           286.073 |            11.507 |
| lz4                                              |        0.000 |   1.061 |           94.233 |         526.478 |          1029.663 |            15.077 |
