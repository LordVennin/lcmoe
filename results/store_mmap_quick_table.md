# Memory-mapped expert cache (quick)

- **cache drive**: /dev/sdd1 ext4 (WDC WD2003FZEX-0, spinning disk)
- **fetch**: one expert = 3 tensors, 12.6 MB; timed from request to all three in VRAM, device sync either side; checked for exact equality
- **cold**: file pages evicted with posix_fadvise(DONTNEED) once, then each expert timed on its first touch (one run each); readahead may have pre-loaded part of a neighbour
- **warm**: median of 3 runs per expert; table shows median and 90th percentile across experts
- **zstd store**: decoded on 8 CPU threads into pinned RAM, then copied to the GPU
- **ans store**: compressed bytes copied from the page cache to the GPU, decoded there by nvCOMP
- **memory**: RssFile is page cache mapped into the process (reclaimable by the kernel); RssAnon is the process's own memory

## Caches

| backend   | params                             |   tensors |   raw_gb |   compressed_gb |   ratio |   build_seconds |   index_kb |
|:----------|:-----------------------------------|----------:|---------:|----------------:|--------:|----------------:|-----------:|
| zstd      | {"level": 19, "chunk_kib": 256}    |        24 |    0.101 |           0.067 |   1.496 |           2.300 |      8.982 |
| ans       | {"chunk_kib": 64, "compaction": 1} |        24 |    0.101 |           0.067 |   1.496 |           0.200 |      2.795 |

## Fetching one expert into VRAM

| source                   | page_cache   |   experts |   bytes_per_expert_mb |   ms_per_expert_median |   ms_per_expert_p90 |   ms_per_expert_min |   ms_per_expert_max |   mb_s_into_vram |
|:-------------------------|:-------------|----------:|----------------------:|-----------------------:|--------------------:|--------------------:|--------------------:|-----------------:|
| zstd store (CPU decode)  | warm         |         8 |                  8.41 |                   2.41 |                2.75 |                1.96 |                2.79 |          5231.03 |
| zstd store (CPU decode)  | cold         |         8 |                  8.41 |                  18.54 |               76.14 |                3.00 |              143.90 |           678.62 |
| ans store (GPU decode)   | warm         |         8 |                  8.41 |                   0.86 |                0.92 |                0.84 |                1.05 |         14696.18 |
| ans store (GPU decode)   | cold         |         8 |                  8.41 |                  48.24 |               63.59 |                1.10 |               78.90 |           260.85 |
| uncompressed safetensors | warm         |         8 |                 12.58 |                   0.84 |                0.98 |                0.70 |                1.16 |         14982.89 |
| uncompressed safetensors | cold         |         8 |                 12.58 |                 153.08 |              221.44 |              102.88 |              336.21 |            82.20 |

## Process memory

```
{
  "before_touch_mb": {
    "RssAnon": 468.4,
    "RssFile": 623.8,
    "RssShmem": 24.0
  },
  "after_touching_whole_zstd_store_mb": {
    "RssAnon": 468.4,
    "RssFile": 623.8,
    "RssShmem": 24.0
  },
  "zstd_store_mb": 67.3
}
```
