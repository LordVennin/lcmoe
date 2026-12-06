# Phase 1: multi-threaded CPU decompression (quick)

- **what**: 2 experts (25 MB), zstd-19; each job decodes one chunk of both streams and merges it into a preallocated uint16 array; exact round trip checked
- **threads**: Python ThreadPoolExecutor; zstd and numpy release the GIL. Machine has 16 logical CPUs
- **one_expert_ms**: median of 3 runs per expert, averaged over experts; _best/_worst = mean of the fastest/slowest run per expert
- **batch**: all 2 experts submitted together; median of 3 runs, _best/_worst = fastest/slowest
- **chunk_kib**: uncompressed bytes per stream per chunk; empty = one zstd frame per stream (parallelism then limited to the 3 tensors of an expert)

| transform   |   level |   chunk_kib |   threads |   ratio |   one_expert_ms |   one_expert_ms_best |   one_expert_ms_worst |   one_expert_mb_s |   batch_mb_s |   batch_mb_s_best |   batch_mb_s_worst |   batch_ms_per_expert |
|:------------|--------:|------------:|----------:|--------:|----------------:|---------------------:|----------------------:|------------------:|-------------:|------------------:|-------------------:|----------------------:|
| fieldsplit  |      19 |     nan     |         1 |   1.506 |          10.867 |               10.764 |                15.082 |          1157.866 |     1155.589 |          1169.805 |           1131.710 |                10.889 |
| fieldsplit  |      19 |     nan     |         2 |   1.506 |           4.715 |                3.897 |                 6.768 |          2668.659 |     3803.402 |          3927.996 |           3219.374 |                 3.308 |
| fieldsplit  |      19 |     nan     |         4 |   1.506 |           5.063 |                3.999 |                 6.256 |          2485.319 |     3618.853 |          3994.083 |           3614.154 |                 3.477 |
| fieldsplit  |      19 |     nan     |         8 |   1.506 |           5.545 |                4.918 |                 6.250 |          2269.082 |     2535.967 |          2856.295 |           2485.810 |                 4.962 |
| fieldsplit  |      19 |     nan     |        16 |   1.506 |           5.833 |                4.885 |                 6.723 |          2157.316 |     2930.503 |          2943.893 |           2768.027 |                 4.294 |
| fieldsplit  |      19 |     256.000 |         1 |   1.506 |           5.810 |                5.763 |                 6.340 |          2165.557 |     2180.881 |          2189.997 |           2161.623 |                 5.770 |
| fieldsplit  |      19 |     256.000 |         2 |   1.506 |           3.590 |                3.422 |                 4.049 |          3505.410 |     3640.820 |          3731.183 |           3097.901 |                 3.456 |
| fieldsplit  |      19 |     256.000 |         4 |   1.506 |           2.232 |                2.059 |                 2.589 |          5637.781 |     6053.706 |          6179.264 |           5914.436 |                 2.079 |
| fieldsplit  |      19 |     256.000 |         8 |   1.506 |           2.208 |                2.147 |                 2.697 |          5697.696 |     6199.189 |          6665.195 |           5721.557 |                 2.030 |
| fieldsplit  |      19 |     256.000 |        16 |   1.506 |           2.356 |                2.112 |                 3.107 |          5339.843 |     6093.502 |          6187.224 |           5716.398 |                 2.065 |
| bytesplit   |      19 |     nan     |         1 |   1.494 |           6.953 |                6.572 |                 7.289 |          1809.788 |     1940.985 |          1978.399 |           1869.225 |                 6.483 |
| bytesplit   |      19 |     nan     |         2 |   1.494 |           4.774 |                4.217 |                 5.536 |          2635.889 |     3722.055 |          3979.097 |           3466.097 |                 3.381 |
| bytesplit   |      19 |     nan     |         4 |   1.494 |           2.297 |                2.183 |                 2.972 |          5478.859 |     5885.100 |          5967.730 |           5516.293 |                 2.138 |
| bytesplit   |      19 |     nan     |         8 |   1.494 |           2.552 |                2.351 |                 2.647 |          4931.018 |     7355.675 |          7819.864 |           6314.193 |                 1.711 |
| bytesplit   |      19 |     nan     |        16 |   1.494 |           2.364 |                2.287 |                 2.572 |          5323.093 |     9006.950 |          9094.998 |           7182.458 |                 1.397 |
| bytesplit   |      19 |     256.000 |         1 |   1.493 |           6.368 |                6.249 |                 6.642 |          1975.869 |     2023.633 |          2024.235 |           2014.421 |                 6.218 |
| bytesplit   |      19 |     256.000 |         2 |   1.493 |           3.627 |                3.423 |                 3.836 |          3469.542 |     3772.618 |          3848.613 |           3723.779 |                 3.335 |
| bytesplit   |      19 |     256.000 |         4 |   1.493 |           2.233 |                2.108 |                 2.467 |          5634.335 |     6372.521 |          6485.442 |           6277.528 |                 1.975 |
| bytesplit   |      19 |     256.000 |         8 |   1.493 |           1.461 |                1.417 |                 1.760 |          8613.613 |    11283.600 |         11471.020 |          10341.628 |                 1.115 |
| bytesplit   |      19 |     256.000 |        16 |   1.493 |           1.613 |                1.479 |                 2.177 |          7799.699 |    10150.911 |         11092.619 |           9771.439 |                 1.240 |
