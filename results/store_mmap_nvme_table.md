# Memory-mapped expert cache [nvme]

- **cache drive**: /dev/nvme0n1p2 ext4 (KINGSTON SNV2S1000G, SSD)
- **fetch**: one expert = 3 tensors, 12.6 MB; timed from request to all three in VRAM, device sync either side; checked for exact equality
- **cold**: file pages evicted with posix_fadvise(DONTNEED) once, then each expert timed on its first touch (one run each); readahead may have pre-loaded part of a neighbour
- **warm**: median of 7 runs per expert; table shows median and 90th percentile across experts
- **zstd store**: decoded on 8 CPU threads into pinned RAM, then copied to the GPU
- **ans store**: compressed bytes copied from the page cache to the GPU, decoded there by nvCOMP
- **memory**: RssFile is page cache mapped into the process (reclaimable by the kernel); RssAnon is the process's own memory

## Caches

| backend   | params                             |   tensors |   raw_gb |   compressed_gb |   ratio |   build_seconds |   index_kb |
|:----------|:-----------------------------------|----------:|---------:|----------------:|--------:|----------------:|-----------:|
| zstd      | {"level": 19, "chunk_kib": 256}    |      3072 |   12.885 |           8.616 |   1.495 |         284.300 |   1172.281 |
| ans       | {"chunk_kib": 64, "compaction": 1} |      3072 |   12.885 |           8.611 |   1.496 |           7.900 |    336.371 |

## Fetching one expert into VRAM

| source                   | page_cache   |   experts |   bytes_per_expert_mb |   ms_per_expert_median |   ms_per_expert_p90 |   ms_per_expert_min |   ms_per_expert_max |   mb_s_into_vram |
|:-------------------------|:-------------|----------:|----------------------:|-----------------------:|--------------------:|--------------------:|--------------------:|-----------------:|
| zstd store (CPU decode)  | warm         |        48 |                  8.42 |                   2.00 |                2.10 |                1.89 |                2.14 |          6305.19 |
| zstd store (CPU decode)  | cold         |        48 |                  8.42 |                  10.61 |               12.68 |                7.18 |               14.96 |          1185.82 |
| ans store (GPU decode)   | warm         |        48 |                  8.41 |                   0.81 |                0.89 |                0.78 |                1.05 |         15584.48 |
| ans store (GPU decode)   | cold         |        48 |                  8.41 |                   5.41 |               10.29 |                5.15 |               15.38 |          2324.30 |
| uncompressed safetensors | warm         |        48 |                 12.58 |                   0.68 |                0.78 |                0.64 |                0.93 |         18562.80 |
| uncompressed safetensors | cold         |        48 |                 12.58 |                   7.75 |                8.17 |                6.03 |                9.08 |          1623.48 |

## Process memory

```
{
  "before_touch_mb": {
    "RssAnon": 490.0,
    "RssFile": 1753.9,
    "RssShmem": 24.0
  },
  "after_touching_whole_zstd_store_mb": {
    "RssAnon": 490.0,
    "RssFile": 2212.6,
    "RssShmem": 24.0
  },
  "zstd_store_mb": 8616.2
}
```
