# Phase 1b results (quick)

- **sample**: ideas 1 and 4: 4 expert tensors, seeded; idea 3: layers [0], all experts
- **idea 1**: bits are per weight for the codes. huffman_bits is the exact size of one global Huffman table; zstd19_bits is measured on one byte per code. side_info_bits is the extra cost of scales (ECSQ and row-max formats: one 16-bit scale per row, under 0.02 bits). Error is relative weight MSE, a proxy for model quality
- **idea 3**: var_* are fractions of total energy; compare with the independent_baseline columns. Similarity up to a permutation of neurons is not tested
- **idea 4**: plug-in conditional entropies from joint counts; with few samples they are biased low (they overstate the gain), most for contexts with many cells

## Idea 1: entropy-coded uniform quantization vs NF4

| quantizer   |   levels_used |   fixed_bits |   entropy_bits |   huffman_bits |   zstd19_bits |   side_info_bits |   rel_mse |   snr_db |
|:------------|--------------:|-------------:|---------------:|---------------:|--------------:|-----------------:|----------:|---------:|
| nf4         |            16 |       4.0000 |         3.8812 |         3.9244 |        3.9337 |           0.5000 |    0.0085 |  20.7094 |
| int4-rowmax |            15 |       4.0000 |         3.0661 |         3.1208 |        3.1323 |           0.0000 |    0.0215 |  16.6724 |
| int8-rowmax |           255 |       8.0000 |         7.2293 |         7.2712 |        7.2934 |           0.0000 |    0.0001 |  41.8445 |
| ecsq-0.15   |            90 |     nan      |         4.7859 |         4.8135 |        4.8306 |           0.0000 |    0.0019 |  27.2754 |
| ecsq-0.2    |            70 |     nan      |         4.3720 |         4.4053 |        4.4181 |           0.0000 |    0.0033 |  24.7730 |
| ecsq-0.25   |            56 |     nan      |         4.0514 |         4.0937 |        4.1077 |           0.0000 |    0.0052 |  22.8365 |
| ecsq-0.3    |            48 |     nan      |         3.7900 |         3.8225 |        3.8361 |           0.0000 |    0.0075 |  21.2547 |
| ecsq-0.35   |            41 |     nan      |         3.5696 |         3.5868 |        3.5966 |           0.0000 |    0.0102 |  19.9125 |
| ecsq-0.4    |            37 |     nan      |         3.3792 |         3.4238 |        3.4354 |           0.0000 |    0.0133 |  18.7533 |
| ecsq-0.5    |            31 |     nan      |         3.0626 |         3.1178 |        3.1282 |           0.0000 |    0.0208 |  16.8169 |
| ecsq-0.6    |            26 |     nan      |         2.8058 |         2.8541 |        2.8643 |           0.0000 |    0.0300 |  15.2328 |
| ecsq-0.75   |            21 |     nan      |         2.4958 |         2.5316 |        2.5398 |           0.0000 |    0.0468 |  13.2955 |
| ecsq-1.0    |            16 |     nan      |         2.1053 |         2.2171 |        2.2245 |           0.0000 |    0.0833 |  10.7961 |
| ecsq-1.25   |            14 |     nan      |         1.8139 |         1.9220 |        1.9289 |           0.0000 |    0.1301 |   8.8574 |

Summary:

- nf4_rel_mse: 0.0085
- nf4_code_bits: 4.0
- nf4_entropy_coded_bits: 3.9244
- ecsq_bits_to_match_nf4_mse: 3.7267
- ecsq_mse_reduction_at_4.0_bits: 1.4391
- ecsq_mse_reduction_at_nf4_entropy_coded_bits: 1.3001
- bits_saved_vs_nf4_at_equal_mse: 0.2733
- size_reduction_pct_vs_nf4_at_equal_mse: 6.8313

## Idea 3: structure shared across experts

|   layer | proj      |   experts |   cos_mean_offdiag |   cos_max_abs_offdiag |   var_explained_by_mean_expert |   var_top1_component |   var_top8_components |   independent_baseline_top1 |   independent_baseline_top8 |   H_exponent_bits |   H_exponent_given_other_expert |   gain_bits |
|--------:|:----------|----------:|-------------------:|----------------------:|-------------------------------:|---------------------:|----------------------:|----------------------------:|----------------------------:|------------------:|--------------------------------:|------------:|
|       0 | gate_proj |        64 |             0.0106 |                0.1119 |                         0.0262 |               0.0306 |                0.1447 |                      0.0156 |                      0.1250 |            2.5692 |                          2.5692 |      0.0001 |
|       0 | up_proj   |        64 |            -0.0000 |                0.0026 |                         0.0156 |               0.0202 |                0.1392 |                      0.0156 |                      0.1250 |            2.5709 |                          2.5709 |      0.0000 |
|       0 | down_proj |        64 |            -0.0000 |                0.0028 |                         0.0156 |               0.0213 |                0.1383 |                      0.0156 |                      0.1250 |            2.5637 |                          2.5637 |      0.0000 |

## Idea 4: context modelling

| symbol         | context                                |   H_order0_bits |   H_conditional_bits |   gain_bits |   gain_pct |   contexts_x_symbols_used |
|:---------------|:---------------------------------------|----------------:|---------------------:|------------:|-----------:|--------------------------:|
| bf16 exponent  | row x column scale buckets             |          2.5574 |               2.5499 |      0.0075 |     0.2926 |                  704.0000 |
| bf16 exponent  | row scale bucket                       |          2.5574 |               2.5522 |      0.0051 |     0.1999 |                  212.0000 |
| bf16 exponent  | per-tensor table (vs one global table) |          2.5574 |               2.5550 |      0.0024 |     0.0919 |                  nan      |
| bf16 exponent  | column scale bucket                    |          2.5574 |               2.5552 |      0.0022 |     0.0851 |                  146.0000 |
| bf16 exponent  | left neighbour                         |          2.5574 |               2.5573 |      0.0001 |     0.0037 |                  364.0000 |
| bf16 exponent  | up neighbour                           |          2.5574 |               2.5573 |      0.0000 |     0.0009 |                  363.0000 |
| ecsq-0.35 code | column scale bucket                    |          3.5695 |               3.5673 |      0.0022 |     0.0626 |                  217.0000 |
| ecsq-0.35 code | left neighbour                         |          3.5695 |               3.5695 |      0.0001 |     0.0024 |                  736.0000 |
| ecsq-0.35 code | up neighbour                           |          3.5695 |               3.5695 |      0.0001 |     0.0018 |                  749.0000 |
| ecsq-0.35 code | per-tensor table (vs one global table) |          3.5695 |               3.5696 |     -0.0000 |    -0.0002 |                  nan      |
| nf4 code       | column scale bucket                    |          3.8812 |               3.8792 |      0.0020 |     0.0521 |                  127.0000 |
| nf4 code       | left neighbour                         |          3.8812 |               3.8807 |      0.0005 |     0.0126 |                  256.0000 |
| nf4 code       | position in block of 64                |          3.8812 |               3.8811 |      0.0001 |     0.0026 |                 1024.0000 |
| nf4 code       | up neighbour                           |          3.8812 |               3.8812 |      0.0000 |     0.0005 |                  256.0000 |
| nf4 code       | per-tensor table (vs one global table) |          3.8812 |               3.8812 |      0.0000 |     0.0003 |                  nan      |
