# Memory-mapped expert cache [hdd]

- **cache drive**: /dev/sdd1 ext4 (WDC WD2003FZEX-0, spinning disk)
- **fetch**: one expert = 3 tensors, 12.6 MB; timed from request to all three in VRAM, device sync either side; checked for exact equality
- **cold**: file pages evicted with posix_fadvise(DONTNEED) once, then each expert timed on its first touch (one run each); readahead may have pre-loaded part of a neighbour
- **warm**: median of 7 runs per expert; table shows median and 90th percentile across experts
- **zstd store**: decoded on 8 CPU threads into pinned RAM, then copied to the GPU
- **ans store**: compressed bytes copied from the page cache to the GPU, decoded there by nvCOMP
- **memory**: RssFile is page cache mapped into the process (reclaimable by the kernel); RssAnon is the process's own memory

## Caches

| backend   | params                             |   tensors |   raw_gb |   compressed_gb |   ratio |   build_seconds |   index_kb |
|:----------|:-----------------------------------|----------:|---------:|----------------:|--------:|----------------:|-----------:|
| zstd      | {"level": 19, "chunk_kib": 256}    |      3072 |   12.885 |           8.616 |   1.495 |         312.600 |   1172.281 |
| ans       | {"chunk_kib": 64, "compaction": 1} |      3072 |   12.885 |           8.611 |   1.496 |          10.100 |    336.372 |

## Fetching one expert into VRAM

| source                   | page_cache   |   experts |   bytes_per_expert_mb |   ms_per_expert_median |   ms_per_expert_p90 |   ms_per_expert_min |   ms_per_expert_max |   mb_s_into_vram |
|:-------------------------|:-------------|----------:|----------------------:|-----------------------:|--------------------:|--------------------:|--------------------:|-----------------:|
| zstd store (CPU decode)  | warm         |        48 |                  8.42 |                   1.98 |                2.05 |                1.84 |                2.11 |          6354.54 |
| zstd store (CPU decode)  | cold         |        48 |                  8.42 |                 277.35 |              527.26 |               59.80 |             1499.33 |            45.37 |
| ans store (GPU decode)   | warm         |        48 |                  8.41 |                   0.80 |                0.85 |                0.78 |                0.93 |         15807.66 |
| ans store (GPU decode)   | cold         |        48 |                  8.41 |                 145.92 |              156.17 |               59.50 |              195.95 |            86.23 |
| uncompressed safetensors | warm         |        48 |                 12.58 |                   0.66 |                0.69 |                0.64 |                0.74 |         19118.80 |
| uncompressed safetensors | cold         |        48 |                 12.58 |                 144.71 |              170.26 |               80.24 |              208.01 |            86.95 |

## Process memory

```
{
  "before_touch_mb": {
    "RssAnon": 489.9,
    "RssFile": 1752.3,
    "RssShmem": 24.0
  },
  "after_touching_whole_zstd_store_mb": {
    "RssAnon": 489.9,
    "RssFile": 7718.0,
    "RssShmem": 24.0
  },
  "zstd_store_mb": 8616.2
}
```
