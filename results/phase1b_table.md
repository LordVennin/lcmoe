# Phase 1b results (full)

- **sample**: ideas 1 and 4: 24 expert tensors, seeded; idea 3: layers [0, 5, 10, 15], all experts
- **idea 1**: bits are per weight for the codes. huffman_bits is the exact size of one global Huffman table; zstd19_bits is measured on one byte per code. side_info_bits is the extra cost of scales (ECSQ and row-max formats: one 16-bit scale per row, under 0.02 bits). Error is relative weight MSE, a proxy for model quality
- **idea 3**: var_* are fractions of total energy; compare with the independent_baseline columns. Similarity up to a permutation of neurons is not tested
- **idea 4**: plug-in conditional entropies from joint counts; with few samples they are biased low (they overstate the gain), most for contexts with many cells

## Idea 1: entropy-coded uniform quantization vs NF4

| quantizer   |   levels_used |   fixed_bits |   entropy_bits |   huffman_bits |   zstd19_bits |   side_info_bits |   rel_mse |   snr_db |
|:------------|--------------:|-------------:|---------------:|---------------:|--------------:|-----------------:|----------:|---------:|
| nf4         |            16 |       4.0000 |         3.8774 |         3.9211 |        3.9295 |           0.5000 |    0.0085 |  20.6890 |
| int4-rowmax |            15 |       4.0000 |         3.0114 |         3.0744 |        3.0924 |           0.0000 |    0.0239 |  16.2150 |
| int8-rowmax |           255 |       8.0000 |         7.1741 |         7.2159 |        7.2426 |           0.0000 |    0.0001 |  41.3804 |
| ecsq-0.15   |           170 |     nan      |         4.7854 |         4.8125 |        4.8313 |           0.0000 |    0.0019 |  27.2728 |
| ecsq-0.2    |           136 |     nan      |         4.3714 |         4.4056 |        4.4211 |           0.0000 |    0.0033 |  24.7739 |
| ecsq-0.25   |           115 |     nan      |         4.0508 |         4.0927 |        4.1094 |           0.0000 |    0.0052 |  22.8362 |
| ecsq-0.3    |            98 |     nan      |         3.7894 |         3.8210 |        3.8396 |           0.0000 |    0.0075 |  21.2525 |
| ecsq-0.35   |            87 |     nan      |         3.5689 |         3.5862 |        3.5974 |           0.0000 |    0.0102 |  19.9133 |
| ecsq-0.4    |            79 |     nan      |         3.3785 |         3.4239 |        3.4358 |           0.0000 |    0.0133 |  18.7535 |
| ecsq-0.5    |            67 |     nan      |         3.0620 |         3.1176 |        3.1303 |           0.0000 |    0.0208 |  16.8156 |
| ecsq-0.6    |            57 |     nan      |         2.8054 |         2.8538 |        2.8667 |           0.0000 |    0.0300 |  15.2317 |
| ecsq-0.75   |            49 |     nan      |         2.4951 |         2.5306 |        2.5396 |           0.0000 |    0.0468 |  13.2932 |
| ecsq-1.0    |            38 |     nan      |         2.1050 |         2.2148 |        2.2221 |           0.0000 |    0.0833 |  10.7950 |
| ecsq-1.25   |            31 |     nan      |         1.8133 |         1.9198 |        1.9268 |           0.0000 |    0.1301 |   8.8567 |

Summary:

- nf4_rel_mse: 0.0085
- nf4_code_bits: 4.0
- nf4_entropy_coded_bits: 3.9211
- ecsq_bits_to_match_nf4_mse: 3.7222
- ecsq_mse_reduction_at_4.0_bits: 1.4477
- ecsq_mse_reduction_at_nf4_entropy_coded_bits: 1.3023
- bits_saved_vs_nf4_at_equal_mse: 0.2778
- size_reduction_pct_vs_nf4_at_equal_mse: 6.945

## Idea 3: structure shared across experts

|   layer | proj      |   experts |   cos_mean_offdiag |   cos_max_abs_offdiag |   var_explained_by_mean_expert |   var_top1_component |   var_top8_components |   independent_baseline_top1 |   independent_baseline_top8 |   H_exponent_bits |   H_exponent_given_other_expert |   gain_bits |
|--------:|:----------|----------:|-------------------:|----------------------:|-------------------------------:|---------------------:|----------------------:|----------------------------:|----------------------------:|------------------:|--------------------------------:|------------:|
|       0 | gate_proj |        64 |             0.0106 |                0.1119 |                         0.0262 |               0.0306 |                0.1447 |                      0.0156 |                      0.1250 |            2.5692 |                          2.5692 |      0.0001 |
|       0 | up_proj   |        64 |            -0.0000 |                0.0026 |                         0.0156 |               0.0202 |                0.1392 |                      0.0156 |                      0.1250 |            2.5709 |                          2.5709 |      0.0000 |
|       0 | down_proj |        64 |            -0.0000 |                0.0028 |                         0.0156 |               0.0213 |                0.1383 |                      0.0156 |                      0.1250 |            2.5637 |                          2.5637 |      0.0000 |
|       5 | gate_proj |        64 |             0.0078 |                0.0272 |                         0.0233 |               0.0253 |                0.1584 |                      0.0156 |                      0.1250 |            2.5756 |                          2.5756 |      0.0000 |
|       5 | up_proj   |        64 |            -0.0000 |                0.0029 |                         0.0156 |               0.0172 |                0.1344 |                      0.0156 |                      0.1250 |            2.5547 |                          2.5547 |      0.0000 |
|       5 | down_proj |        64 |             0.0000 |                0.0027 |                         0.0156 |               0.0168 |                0.1329 |                      0.0156 |                      0.1250 |            2.5566 |                          2.5565 |      0.0000 |
|      10 | gate_proj |        64 |             0.0024 |                0.0117 |                         0.0180 |               0.0191 |                0.1430 |                      0.0156 |                      0.1250 |            2.5782 |                          2.5782 |      0.0000 |
|      10 | up_proj   |        64 |             0.0000 |                0.0029 |                         0.0156 |               0.0180 |                0.1388 |                      0.0156 |                      0.1250 |            2.5578 |                          2.5578 |      0.0000 |
|      10 | down_proj |        64 |             0.0000 |                0.0027 |                         0.0156 |               0.0180 |                0.1379 |                      0.0156 |                      0.1250 |            2.5569 |                          2.5569 |      0.0000 |
|      15 | gate_proj |        64 |             0.0026 |                0.0117 |                         0.0181 |               0.0214 |                0.1505 |                      0.0156 |                      0.1250 |            2.5661 |                          2.5661 |      0.0000 |
|      15 | up_proj   |        64 |             0.0000 |                0.0045 |                         0.0156 |               0.0187 |                0.1388 |                      0.0156 |                      0.1250 |            2.5605 |                          2.5605 |      0.0000 |
|      15 | down_proj |        64 |             0.0000 |                0.0030 |                         0.0156 |               0.0216 |                0.1543 |                      0.0156 |                      0.1250 |            2.5646 |                          2.5645 |      0.0000 |

## Idea 4: context modelling

| symbol         | context                                |   H_order0_bits |   H_conditional_bits |   gain_bits |   gain_pct |   contexts_x_symbols_used |
|:---------------|:---------------------------------------|----------------:|---------------------:|------------:|-----------:|--------------------------:|
| bf16 exponent  | row x column scale buckets             |          2.5676 |               2.5543 |      0.0133 |     0.5169 |                 1468.0000 |
| bf16 exponent  | row scale bucket                       |          2.5676 |               2.5571 |      0.0105 |     0.4076 |                  318.0000 |
| bf16 exponent  | per-tensor table (vs one global table) |          2.5676 |               2.5626 |      0.0050 |     0.1961 |                  nan      |
| bf16 exponent  | left neighbour                         |          2.5676 |               2.5648 |      0.0028 |     0.1100 |                  755.0000 |
| bf16 exponent  | column scale bucket                    |          2.5676 |               2.5650 |      0.0027 |     0.1033 |                  353.0000 |
| bf16 exponent  | up neighbour                           |          2.5676 |               2.5675 |      0.0001 |     0.0051 |                  848.0000 |
| ecsq-0.35 code | column scale bucket                    |          3.5689 |               3.5658 |      0.0031 |     0.0870 |                  467.0000 |
| ecsq-0.35 code | per-tensor table (vs one global table) |          3.5689 |               3.5688 |      0.0001 |     0.0019 |                  nan      |
| ecsq-0.35 code | left neighbour                         |          3.5689 |               3.5689 |      0.0000 |     0.0009 |                 1361.0000 |
| ecsq-0.35 code | up neighbour                           |          3.5689 |               3.5689 |      0.0000 |     0.0009 |                 1394.0000 |
| nf4 code       | column scale bucket                    |          3.8773 |               3.8746 |      0.0027 |     0.0705 |                  197.0000 |
| nf4 code       | left neighbour                         |          3.8773 |               3.8768 |      0.0006 |     0.0145 |                  256.0000 |
| nf4 code       | per-tensor table (vs one global table) |          3.8773 |               3.8773 |      0.0001 |     0.0024 |                  nan      |
| nf4 code       | position in block of 64                |          3.8773 |               3.8773 |      0.0000 |     0.0008 |                 1024.0000 |
| nf4 code       | up neighbour                           |          3.8773 |               3.8773 |      0.0000 |     0.0003 |                  256.0000 |
