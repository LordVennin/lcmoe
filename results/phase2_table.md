# Phase 2 results (full)

- **traces**: 60530 tokens, 300 prompts, 16 layers x 64 experts, 8 per token; test half: 30831 tokens
- **cache unit**: one expert of one layer (12.58 MB as BF16); 1024 in total
- **request order**: token by token, layer by layer, as in generation with batch size 1; prompts in a seeded mixed order; the cache is not cleared between prompts
- **break-even**: with all experts compressed at 1.495x and k decompressed copies cached, memory equals the uncompressed model at k = 339 (33% of experts)
- **ms_per_token**: misses per token x warm fetch time per expert from Phase 1 ({'zstd, 8 CPU threads': 2.0, 'nvCOMP ANS on GPU': 0.8}); not measured during inference
- **LFU**: counts every use so far, including while not cached
- **Belady**: evicts the expert needed furthest in the future; not realisable, shown as the upper bound
- **fixed hot set**: the k most used experts on the train half, never changed
- **reuse baseline**: the same measurement after shuffling tokens across prompts

## Expert usage

| category   |   tokens |   share_top8_per_layer |   share_top16_per_layer |   share_top32_per_layer |   uniform_top8 |   uniform_top16 |   uniform_top32 |   effective_experts_per_layer |   experts_never_used |   experts_used |   experts_for_50pct_of_uses |   experts_for_80pct_of_uses |   experts_for_90pct_of_uses |   experts_for_95pct_of_uses |   experts_for_99pct_of_uses |
|:-----------|---------:|-----------------------:|------------------------:|------------------------:|---------------:|----------------:|----------------:|------------------------------:|---------------------:|---------------:|----------------------------:|----------------------------:|----------------------------:|----------------------------:|----------------------------:|
| all        |    60530 |                  0.248 |                   0.409 |                   0.664 |          0.125 |           0.250 |           0.500 |                        57.764 |                    0 |           1024 |                         339 |                         679 |                         826 |                         910 |                         993 |
| code       |    13973 |                  0.489 |                   0.680 |                   0.864 |          0.125 |           0.250 |           0.500 |                        35.095 |                    4 |           1020 |                         131 |                         396 |                         575 |                         699 |                         858 |
| math       |    11615 |                  0.399 |                   0.574 |                   0.797 |          0.125 |           0.250 |           0.500 |                        43.929 |                    0 |           1024 |                         194 |                         514 |                         679 |                         794 |                         936 |
| prose      |    19104 |                  0.250 |                   0.425 |                   0.702 |          0.125 |           0.250 |           0.500 |                        55.428 |                    0 |           1024 |                         319 |                         626 |                         766 |                         856 |                         958 |
| chat       |    15838 |                  0.218 |                   0.386 |                   0.664 |          0.125 |           0.250 |           0.500 |                        58.525 |                    0 |           1024 |                         351 |                         668 |                         811 |                         899 |                         989 |

## Reuse across consecutive tokens (mean over layers)

|   window_tokens |   reused_share |   shuffled_baseline |
|----------------:|---------------:|--------------------:|
|           1.000 |          0.396 |               0.155 |
|           4.000 |          0.645 |               0.466 |
|          16.000 |          0.897 |               0.878 |
|          64.000 |          0.988 |               0.998 |

## Reuse from the previous token, by layer

|   layer |   reused_share |   shuffled_baseline |
|--------:|---------------:|--------------------:|
|   0.000 |          0.300 |               0.168 |
|   1.000 |          0.304 |               0.149 |
|   2.000 |          0.366 |               0.141 |
|   3.000 |          0.362 |               0.146 |
|   4.000 |          0.464 |               0.157 |
|   5.000 |          0.466 |               0.157 |
|   6.000 |          0.477 |               0.173 |
|   7.000 |          0.453 |               0.161 |
|   8.000 |          0.433 |               0.159 |
|   9.000 |          0.387 |               0.156 |
|  10.000 |          0.342 |               0.148 |
|  11.000 |          0.419 |               0.163 |
|  12.000 |          0.402 |               0.157 |
|  13.000 |          0.392 |               0.149 |
|  14.000 |          0.371 |               0.144 |
|  15.000 |          0.391 |               0.159 |

## Does layer N predict layer N+1? (mean over layer pairs)

|   recall_predicted_8 |   recall_most_used_8 |   chance_8 |   recall_predicted_16 |   recall_most_used_16 |   chance_16 |   recall_predicted_32 |   recall_most_used_32 |   chance_32 |
|---------------------:|---------------------:|-----------:|----------------------:|----------------------:|------------:|----------------------:|----------------------:|------------:|
|                0.564 |                0.245 |      0.125 |                 0.769 |                 0.406 |       0.250 |                 0.920 |                 0.662 |       0.500 |

## Cache hit rate by policy

|   cache_experts |   cache_pct_of_experts |   total_expert_memory_gb |   Belady |   LFU |   LRU |   fixed hot set |
|----------------:|-----------------------:|-------------------------:|---------:|------:|------:|----------------:|
|         128.000 |                 12.500 |                   10.227 |    0.581 | 0.246 | 0.274 |           0.247 |
|         204.000 |                 19.922 |                   11.183 |    0.704 | 0.346 | 0.449 |           0.346 |
|         256.000 |                 25.000 |                   11.837 |    0.761 | 0.406 | 0.533 |           0.406 |
|         339.000 |                 33.105 |                   12.881 |    0.828 | 0.496 | 0.629 |           0.496 |
|         409.000 |                 39.941 |                   13.762 |    0.870 | 0.566 | 0.696 |           0.566 |
|         512.000 |                 50.000 |                   15.058 |    0.918 | 0.661 | 0.781 |           0.661 |
|         614.000 |                 59.961 |                   16.341 |    0.951 | 0.747 | 0.857 |           0.745 |
|         768.000 |                 75.000 |                   18.278 |    0.982 | 0.860 | 0.943 |           0.859 |
|         921.000 |                 89.941 |                   20.203 |    0.996 | 0.954 | 0.988 |           0.954 |

## LRU in detail

|   cache_experts |   cache_pct_of_experts |   cache_gb |   hit_rate |   misses_per_token |   total_expert_memory_gb |   saved_vs_uncompressed_gb |   ms_per_token_zstd, 8 CPU threads |   ms_per_token_nvCOMP ANS on GPU |
|----------------:|-----------------------:|-----------:|-----------:|-------------------:|-------------------------:|---------------------------:|-----------------------------------:|---------------------------------:|
|         128.000 |                 12.500 |      1.610 |      0.274 |             92.976 |                   10.227 |                      2.655 |                            185.953 |                           74.381 |
|         204.000 |                 19.922 |      2.566 |      0.449 |             70.509 |                   11.183 |                      1.699 |                            141.017 |                           56.407 |
|         256.000 |                 25.000 |      3.220 |      0.533 |             59.837 |                   11.837 |                      1.045 |                            119.675 |                           47.870 |
|         339.000 |                 33.105 |      4.265 |      0.629 |             47.430 |                   12.881 |                      0.001 |                             94.859 |                           37.944 |
|         409.000 |                 39.941 |      5.145 |      0.696 |             38.974 |                   13.762 |                     -0.880 |                             77.947 |                           31.179 |
|         512.000 |                 50.000 |      6.441 |      0.781 |             28.014 |                   15.058 |                     -2.176 |                             56.028 |                           22.411 |
|         614.000 |                 59.961 |      7.724 |      0.857 |             18.353 |                   16.341 |                     -3.459 |                             36.706 |                           14.682 |
|         768.000 |                 75.000 |      9.661 |      0.943 |              7.357 |                   18.278 |                     -5.396 |                             14.714 |                            5.886 |
|         921.000 |                 89.941 |     11.586 |      0.988 |              1.507 |                   20.203 |                     -7.321 |                              3.014 |                            1.206 |

## LRU hit rate at break-even (339 experts), one category at a time

|   code |   math |   prose |   chat |
|-------:|-------:|--------:|-------:|
|  0.748 |  0.658 |   0.569 |  0.573 |
