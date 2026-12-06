# Lossless compression on top of GGUF quantized experts (quick)

- **source**: allenai/OLMoE-1B-7B-0924-GGUF; header plus a block-aligned range of up to 8 MB from each sampled expert tensor, fetched with HTTP range requests (16 MB in total, whole files not downloaded)
- **ratio**: raw sampled bytes / compressed bytes; 1.000 = no gain
- **zstd19_fields**: codes, scales and block constants compressed as separate streams
- **order0_bound**: codes entropy-coded as single symbols of their bit width plus byte-wise entropy of the other fields; no real coder was run for this column
- **scope**: OLMoE expert tensors only. Other models and other 4-bit formats (for example Halogen's .hgn) were not measured

| file   | tensor_type   |   tensors |   sampled_mb |   bits_per_weight_stored |   code_bits |   H_code_bits |   codes_share_of_bytes |   ratio_zstd19_raw |   ratio_zstd19_fields |   ratio_order0_bound |   bits_per_weight_at_bound |
|:-------|:--------------|----------:|-------------:|-------------------------:|------------:|--------------:|-----------------------:|-------------------:|----------------------:|---------------------:|---------------------------:|
| q4_k_m | Q6_K          |         1 |        8.000 |                    6.562 |           6 |         5.798 |                  0.914 |              1.004 |                 1.027 |                1.044 |                      6.286 |
| q4_k_m | Q4_K          |         1 |        8.000 |                    4.500 |           4 |         3.864 |                  0.889 |              1.022 |                 1.043 |                1.046 |                      4.300 |
