# Memory-mapped expert cache [ssd]

- **cache drive**: /dev/sdb1 ext4 (CT2000MX500SSD1, SSD)
- **fetch**: one expert = 3 tensors, 12.6 MB; timed from request to all three in VRAM, device sync either side; checked for exact equality
- **cold**: file pages evicted with posix_fadvise(DONTNEED) once, then each expert timed on its first touch (one run each); readahead may have pre-loaded part of a neighbour
- **warm**: median of 7 runs per expert; table shows median and 90th percentile across experts
- **zstd store**: decoded on 8 CPU threads into pinned RAM, then copied to the GPU
- **ans store**: compressed bytes copied from the page cache to the GPU, decoded there by nvCOMP
- **memory**: RssFile is page cache mapped into the process (reclaimable by the kernel); RssAnon is the process's own memory

## Caches

| backend   | params                             |   tensors |   raw_gb |   compressed_gb |   ratio |   build_seconds |   index_kb |
|:----------|:-----------------------------------|----------:|---------:|----------------:|--------:|----------------:|-----------:|
| zstd      | {"level": 19, "chunk_kib": 256}    |      3072 |   12.885 |           8.616 |   1.495 |         291.200 |   1172.281 |
| ans       | {"chunk_kib": 64, "compaction": 1} |      3072 |   12.885 |           8.611 |   1.496 |           6.400 |    336.371 |

## Fetching one expert into VRAM

| source                   | page_cache   |   experts |   bytes_per_expert_mb |   ms_per_expert_median |   ms_per_expert_p90 |   ms_per_expert_min |   ms_per_expert_max |   mb_s_into_vram |
|:-------------------------|:-------------|----------:|----------------------:|-----------------------:|--------------------:|--------------------:|--------------------:|-----------------:|
| zstd store (CPU decode)  | warm         |        48 |                  8.42 |                   2.09 |                2.15 |                1.88 |                2.22 |          6014.45 |
| zstd store (CPU decode)  | cold         |        48 |                  8.42 |                  16.85 |               17.18 |               16.48 |               22.36 |           746.56 |
| ans store (GPU decode)   | warm         |        48 |                  8.41 |                   0.87 |                0.97 |                0.80 |                1.09 |         14467.08 |
| ans store (GPU decode)   | cold         |        48 |                  8.41 |                  26.51 |               32.18 |               25.95 |               61.25 |           474.62 |
| uncompressed safetensors | warm         |        48 |                 12.58 |                   0.80 |                0.97 |                0.70 |                1.33 |         15639.46 |
| uncompressed safetensors | cold         |        48 |                 12.58 |                  37.30 |               37.60 |               36.48 |               50.25 |           337.38 |

## Process memory

```
{
  "before_touch_mb": {
    "RssAnon": 385.8,
    "RssFile": 1749.3,
    "RssShmem": 24.0
  },
  "after_touching_whole_zstd_store_mb": {
    "RssAnon": 385.8,
    "RssFile": 2208.1,
    "RssShmem": 24.0
  },
  "zstd_store_mb": 8616.2
}
```
