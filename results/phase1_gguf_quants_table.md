# Lossless compression on top of GGUF quantized experts

- **source**: allenai/OLMoE-1B-7B-0924-GGUF; header plus a block-aligned range of up to 16 MB from each sampled expert tensor, fetched with HTTP range requests (482 MB in total, whole files not downloaded)
- **ratio**: raw sampled bytes / compressed bytes; 1.000 = no gain
- **zstd19_fields**: codes, scales and block constants compressed as separate streams
- **order0_bound**: codes entropy-coded as single symbols of their bit width plus byte-wise entropy of the other fields; no real coder was run for this column
- **scope**: OLMoE expert tensors only. Other models and other 4-bit formats (for example Halogen's .hgn) were not measured

| file   | tensor_type   |   tensors |   sampled_mb |   bits_per_weight_stored |   code_bits |   H_code_bits |   codes_share_of_bytes |   ratio_zstd19_raw |   ratio_zstd19_fields |   ratio_order0_bound |   bits_per_weight_at_bound |
|:-------|:--------------|----------:|-------------:|-------------------------:|------------:|--------------:|-----------------------:|-------------------:|----------------------:|---------------------:|---------------------------:|
| q4_k_m | Q4_K          |         8 |      128.000 |                    4.500 |           4 |         3.865 |                  0.889 |              1.023 |                 1.044 |                1.047 |                      4.296 |
| q4_k_m | Q6_K          |         1 |       16.000 |                    6.562 |           6 |         5.796 |                  0.914 |              1.005 |                 1.028 |                1.045 |                      6.283 |
| q4_0   | Q4_0          |         9 |      144.000 |                    4.500 |           4 |         3.765 |                  0.889 |              1.055 |                 1.098 |                1.102 |                      4.084 |
| q8_0   | Q8_0          |         9 |      144.000 |                    8.500 |           8 |         7.680 |                  0.941 |              1.039 |                 1.064 |                1.059 |                      8.023 |
