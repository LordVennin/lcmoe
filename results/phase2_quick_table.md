# Phase 2 results (quick)

- **traces**: 2048 tokens, 32 prompts, 16 layers x 64 experts, 8 per token; test half: 1024 tokens
- **cache unit**: one expert of one layer (12.58 MB as BF16); 1024 in total
- **request order**: token by token, layer by layer, as in generation with batch size 1; prompts in a seeded mixed order; the cache is not cleared between prompts
- **break-even**: with all experts compressed at 1.495x and k decompressed copies cached, memory equals the uncompressed model at k = 339 (33% of experts)
- **ms_per_token**: misses per token x warm fetch time per expert from Phase 1 ({'zstd, 8 CPU threads': 2.0, 'nvCOMP ANS on GPU': 0.8}); not measured during inference
- **LFU**: counts every use so far, including while not cached
- **Belady**: evicts the expert needed furthest in the future; not realisable, shown as the upper bound
- **fixed hot set**: the k most used experts on the train half, never changed
- **reuse baseline**: the same measurement after shuffling tokens across prompts

## Expert usage

| category   |   tokens |   share_top8_per_layer |   share_top16_per_layer |   share_top32_per_layer |   uniform_top8 |   uniform_top16 |   uniform_top32 |   effective_experts_per_layer |   experts_never_used |   experts_for_50pct_of_uses |   experts_for_80pct_of_uses |   experts_for_90pct_of_uses |   experts_for_95pct_of_uses |   experts_for_99pct_of_uses |
|:-----------|---------:|-----------------------:|------------------------:|------------------------:|---------------:|----------------:|----------------:|------------------------------:|---------------------:|----------------------------:|----------------------------:|----------------------------:|----------------------------:|----------------------------:|
| all        |     2048 |                  0.242 |                   0.408 |                   0.675 |          0.125 |           0.250 |           0.500 |                        57.198 |                    0 |                         336 |                         661 |                         805 |                         893 |                         985 |
| code       |      512 |                  0.452 |                   0.627 |                   0.840 |          0.125 |           0.250 |           0.500 |                        37.811 |                   46 |                         155 |                         449 |                         614 |                         729 |                         870 |
| math       |      512 |                  0.295 |                   0.481 |                   0.753 |          0.125 |           0.250 |           0.500 |                        51.052 |                    2 |                         270 |                         568 |                         721 |                         829 |                         953 |
| prose      |      512 |                  0.265 |                   0.443 |                   0.716 |          0.125 |           0.250 |           0.500 |                        54.212 |                    0 |                         302 |                         612 |                         758 |                         853 |                         961 |
| chat       |      512 |                  0.259 |                   0.434 |                   0.711 |          0.125 |           0.250 |           0.500 |                        54.482 |                    2 |                         310 |                         614 |                         760 |                         856 |                         961 |

## Reuse across consecutive tokens (mean over layers)

|   window_tokens |   reused_share |   shuffled_baseline |
|----------------:|---------------:|--------------------:|
|           1.000 |          0.384 |               0.164 |
|           4.000 |          0.631 |               0.469 |
|          16.000 |          0.897 |               0.882 |
|          64.000 |        nan     |               0.997 |

## Reuse from the previous token, by layer

|   layer |   reused_share |   shuffled_baseline |
|--------:|---------------:|--------------------:|
|   0.000 |          0.336 |               0.214 |
|   1.000 |          0.302 |               0.151 |
|   2.000 |          0.363 |               0.145 |
|   3.000 |          0.364 |               0.156 |
|   4.000 |          0.446 |               0.161 |
|   5.000 |          0.451 |               0.163 |
|   6.000 |          0.456 |               0.176 |
|   7.000 |          0.439 |               0.171 |
|   8.000 |          0.421 |               0.164 |
|   9.000 |          0.352 |               0.160 |
|  10.000 |          0.326 |               0.150 |
|  11.000 |          0.384 |               0.166 |
|  12.000 |          0.389 |               0.172 |
|  13.000 |          0.373 |               0.153 |
|  14.000 |          0.354 |               0.156 |
|  15.000 |          0.390 |               0.168 |

## Does layer N predict layer N+1? (mean over layer pairs)

|   recall_predicted_8 |   recall_most_used_8 |   chance_8 |   recall_predicted_16 |   recall_most_used_16 |   chance_16 |   recall_predicted_32 |   recall_most_used_32 |   chance_32 |
|---------------------:|---------------------:|-----------:|----------------------:|----------------------:|------------:|----------------------:|----------------------:|------------:|
|                0.532 |                0.214 |      0.125 |                 0.743 |                 0.375 |       0.250 |                 0.906 |                 0.643 |       0.500 |

## Cache hit rate by policy

|   cache_experts |   cache_pct_of_experts |   total_expert_memory_gb |   Belady |   LFU |   LRU |   fixed hot set |
|----------------:|-----------------------:|-------------------------:|---------:|------:|------:|----------------:|
|         128.000 |                 12.500 |                   10.227 |    0.559 | 0.229 | 0.254 |           0.221 |
|         204.000 |                 19.922 |                   11.183 |    0.679 | 0.330 | 0.417 |           0.319 |
|         256.000 |                 25.000 |                   11.837 |    0.737 | 0.394 | 0.500 |           0.379 |
|         339.000 |                 33.105 |                   12.881 |    0.806 | 0.488 | 0.592 |           0.472 |
|         409.000 |                 39.941 |                   13.762 |    0.851 | 0.561 | 0.662 |           0.544 |
|         512.000 |                 50.000 |                   15.058 |    0.901 | 0.662 | 0.751 |           0.643 |
|         614.000 |                 59.961 |                   16.341 |    0.936 | 0.751 | 0.830 |           0.734 |
|         768.000 |                 75.000 |                   18.278 |    0.969 | 0.868 | 0.917 |           0.856 |
|         921.000 |                 89.941 |                   20.203 |    0.987 | 0.956 | 0.973 |           0.955 |

## LRU in detail

|   cache_experts |   cache_pct_of_experts |   cache_gb |   hit_rate |   misses_per_token |   total_expert_memory_gb |   saved_vs_uncompressed_gb |   ms_per_token_zstd, 8 CPU threads |   ms_per_token_nvCOMP ANS on GPU |
|----------------:|-----------------------:|-----------:|-----------:|-------------------:|-------------------------:|---------------------------:|-----------------------------------:|---------------------------------:|
|         128.000 |                 12.500 |      1.610 |      0.254 |             95.471 |                   10.227 |                      2.655 |                            190.941 |                           76.377 |
|         204.000 |                 19.922 |      2.566 |      0.417 |             74.646 |                   11.183 |                      1.699 |                            149.293 |                           59.717 |
|         256.000 |                 25.000 |      3.220 |      0.500 |             64.040 |                   11.837 |                      1.045 |                            128.080 |                           51.232 |
|         339.000 |                 33.105 |      4.265 |      0.592 |             52.193 |                   12.881 |                      0.001 |                            104.387 |                           41.755 |
|         409.000 |                 39.941 |      5.145 |      0.662 |             43.322 |                   13.762 |                     -0.880 |                             86.645 |                           34.658 |
|         512.000 |                 50.000 |      6.441 |      0.751 |             31.885 |                   15.058 |                     -2.176 |                             63.770 |                           25.508 |
|         614.000 |                 59.961 |      7.724 |      0.830 |             21.727 |                   16.341 |                     -3.459 |                             43.453 |                           17.381 |
|         768.000 |                 75.000 |      9.661 |      0.917 |             10.598 |                   18.278 |                     -5.396 |                             21.195 |                            8.478 |
|         921.000 |                 89.941 |     11.586 |      0.973 |              3.513 |                   20.203 |                     -7.321 |                              7.025 |                            2.810 |

## LRU hit rate at break-even (339 experts), one category at a time

|   code |   math |   prose |   chat |
|-------:|-------:|--------:|-------:|
|  0.680 |  0.586 |   0.549 |  0.576 |
