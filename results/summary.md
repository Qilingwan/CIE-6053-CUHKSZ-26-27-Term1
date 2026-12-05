# Results summary

All numbers produced by `train.py`, `quantize.py`, `run_sim.py`, `design_sweep.py`, `analyze.py`.

## 1. Accuracy (MNIST test set, 10 000 images, integer matmul + host postprocessing)

| Config | layer bits (conv1,conv2,fc1,fc2,fc3) | PTQ | QAT |
|---|---|---|---|
| FP32 | - | 98.87% | |
| INT16 | 16,16,16,16,16 | 98.87% (64-bit acc) / 82.57% (32-bit acc, overflow) | - |
| INT8 | 8,8,8,8,8 | 98.85% | 98.83% |
| INT4 | 8,4,4,4,8 | 98.36% | 98.74% |
| INT2 | 8,2,2,2,8 | 68.22% | 96.27% |

## 2. One inference on the simulator (all 5 layers, matmul part)

| Config | Implementation | Cycles | vs naive scalar | vs unrolled scalar | Instructions | Mem read (B) | Mem write (B) | MAC/cycle |
|---|---|---|---|---|---|---|---|---|
| INT16* | RV32IM scalar (naive) | 5,092,208 | 1.0x | 0.6x | 3,426,138 | 1,666,080 | 26,072 | 0.08 |
| INT16* | RV32IM scalar (unrolled) | 3,208,434 | 1.6x | 1.0x | 2,123,864 | 1,735,328 | 26,072 | 0.13 |
| INT16* | DOT (FlexBits) | 2,379,884 | 2.1x | 1.3x | 1,537,446 | 1,684,896 | 26,072 | 0.18 |
| INT16* | GEMM 4x4 | 173,805 | 29.3x | 18.5x | 5,153 | 633,152 | 34,944 | 2.40 |
| INT16* | GEMM 4x4 + blocked | 173,806 | 29.3x | 18.5x | 5,154 | 633,152 | 34,944 | 2.40 |
| INT16* | GEMM hybrid 4x4 / 1x16 | 173,806 | 29.3x | 18.5x | 5,154 | 633,152 | 34,944 | 2.40 |
| INT8 | RV32IM scalar (naive) | 5,092,208 | 1.0x | 0.6x | 3,426,138 | 833,040 | 26,072 | 0.08 |
| INT8 | RV32IM scalar (unrolled) | 3,208,434 | 1.6x | 1.0x | 2,123,864 | 867,664 | 26,072 | 0.13 |
| INT8 | DOT (FlexBits) | 1,256,190 | 4.1x | 2.6x | 822,368 | 867,664 | 26,072 | 0.33 |
| INT8 | GEMM 4x4 | 94,661 | 53.8x | 33.9x | 5,153 | 316,576 | 34,944 | 4.40 |
| INT8 | GEMM 4x4 + blocked | 94,661 | 53.8x | 33.9x | 5,153 | 316,576 | 34,944 | 4.40 |
| INT8 | GEMM hybrid 4x4 / 1x16 | 94,661 | 53.8x | 33.9x | 5,153 | 316,576 | 34,944 | 4.40 |
| INT4 | RV32IM scalar (naive) | 5,092,208 | 1.0x | 0.6x | 3,426,138 | 833,040 | 26,072 | 0.08 |
| INT4 | RV32IM scalar (unrolled) | 3,208,434 | 1.6x | 1.0x | 2,123,864 | 867,664 | 26,072 | 0.13 |
| INT4 | DOT (FlexBits) | 841,930 | 6.0x | 3.8x | 558,748 | 566,384 | 26,072 | 0.49 |
| INT4 | GEMM 4x4 | 94,661 | 53.8x | 33.9x | 5,153 | 198,496 | 34,944 | 4.40 |
| INT4 | GEMM 4x4 + blocked | 65,141 | 78.2x | 49.3x | 5,153 | 198,496 | 34,944 | 6.39 |
| INT4 | GEMM hybrid 4x4 / 1x16 | 58,029 | 87.8x | 55.3x | 4,934 | 173,736 | 32,576 | 7.18 |
| INT2 | RV32IM scalar (naive) | 5,092,208 | 1.0x | 0.6x | 3,426,138 | 833,040 | 26,072 | 0.08 |
| INT2 | RV32IM scalar (unrolled) | 3,208,434 | 1.6x | 1.0x | 2,123,864 | 867,664 | 26,072 | 0.13 |
| INT2 | DOT (FlexBits) | 644,062 | 7.9x | 5.0x | 432,832 | 422,480 | 26,072 | 0.65 |
| INT2 | GEMM 4x4 | 94,661 | 53.8x | 33.9x | 5,153 | 139,456 | 34,944 | 4.40 |
| INT2 | GEMM 4x4 + blocked | 65,141 | 78.2x | 49.3x | 5,153 | 139,456 | 34,944 | 6.39 |
| INT2 | GEMM hybrid 4x4 / 1x16 | 53,866 | 94.5x | 59.6x | 4,933 | 127,076 | 32,576 | 7.73 |

Useful MACs per inference: 416,520. Every layer of every run was checked bit-exactly against numpy with 32-bit wrap-around arithmetic (what the hardware computes). For INT8/INT4/INT2 the full inference also matches the integer reference model exactly.

\* INT16 overflows the 32-bit accumulators, so its outputs differ from the 64-bit reference (see accuracy table); its rows are kept for cost comparison only.

Naive scalar = straightforward triple loop on the GEMM data layout; unrolled scalar = contiguous rows + K loop unrolled x4 (what a good compiler would emit for RV32IM). DOT loops are not unrolled. Scalar code has no sub-byte loads, so INT4/INT2 data are stored one element per byte there (same traffic as INT8).

## 3. Per-layer view (INT8)

| Layer | M x K x N | MACs | naive scalar | unrolled scalar | DOT.B | GEMM | GEMM MAC/cycle | PE utilisation |
|---|---|---|---|---|---|---|---|---|
| conv1 | 784x25x6 | 117,600 | 1,479,419 | 1,001,179 | 408,475 | 30,983 | 3.80 | 24% |
| conv2 | 100x150x16 | 240,000 | 2,902,711 | 1,778,111 | 683,711 | 32,715 | 7.34 | 46% |
| fc1 | 1x400x120 | 48,000 | 577,694 | 349,096 | 133,096 | 24,773 | 1.94 | 12% |
| fc2 | 1x120x84 | 10,080 | 122,150 | 73,852 | 28,492 | 5,588 | 1.80 | 11% |
| fc3 | 1x84x10 | 840 | 10,234 | 6,196 | 2,416 | 602 | 1.40 | 9% |

PE utilisation = useful MACs / (16 x cycles). FC layers with batch 1 have M = 1, so 3 of 4 PE rows multiply zero padding; conv1 has N = 6 channels, padded to 8.

## 4. ASIC cost / energy estimate (CMOS 55 nm, 100 MHz, Session 2 slide data)

RI5CY baseline: 2.93 mm2, 0.94 mW. RV-GEMM (RI5CY + GEMM unit): 3.00 mm2 (+2.4%), 1.06 mW (+12.8%).

| Config / implementation | Cycles | Latency @100 MHz | Energy per inference |
|---|---|---|---|
| INT8 RV32IM scalar (unrolled) | 3,208,434 | 32.08 ms | 30.16 uJ (baseline) |
| INT8 DOT (FlexBits) | 1,256,190 | 12.56 ms | 13.32 uJ (2x lower) |
| INT8 GEMM 4x4 | 94,661 | 0.95 ms | 1.00 uJ (30x lower) |
| INT2 GEMM 4x4 + blocked | 65,141 | 0.65 ms | 0.69 uJ (44x lower) |

Baseline = unrolled scalar. Assumption: average power of the slide design is used for every accelerated case; only the matmul part of the network is counted.

## 5. Design-space sweep: data-bus width (GEMM, blocked layout)

| Config | 4 B/cycle | 8 B/cycle | 16 B/cycle |
|---|---|---|---|
| INT8 | 94,661 | 51,113 | 48,537 |
| INT4 | 65,141 | 51,113 | 48,537 |
| INT2 | 65,141 | 51,113 | 48,537 |

Once the bus delivers >= 8 B/cycle every config is limited by the 4x4 PE array (compute roof); a wider/low-bit PE array is needed to profit further from INT4/INT2.

## 6. Integrated hybrid geometry (batch 1)

The normal runner selects 1x16 for M=1 with INT2/INT4, otherwise blocked 4x4. Both have 16 MACs per step; equal area, frequency and power are NOT established. Host packing, im2col and floating-point postprocessing are outside these cycle counts.

| Config | Blocked 4x4 cycles | Hybrid cycles | Cycle reduction |
|---|---|---|---|
| int16 | 173,806 | 173,806 | 0.00% |
| int8 | 94,661 | 94,661 | 0.00% |
| int4 | 65,141 | 58,029 | 10.92% |
| int2 | 65,141 | 53,866 | 17.31% |

| INT4 layer | Selected implementation | Old cycles | New cycles |
|---|---|---|---|
| conv1 | gemm_blk | 30,983 | 30,983 |
| conv2 | gemm_blk | 17,715 | 17,715 |
| fc1 | gemm_vec | 12,773 | 7,025 |
| fc2 | gemm_vec | 3,068 | 1,704 |
| fc3 | gemm_blk | 602 | 602 |

No borrowed ASIC power/area estimate is assigned to the hybrid geometry. LUT remains an experimental correctness/cost study in demos/, not the production execution path.

| Hybrid config | 4 B/cycle | 8 B/cycle | 16 B/cycle |
|---|---|---|---|
| int8 | 94661 | 51113 | 48537 |
| int4 | 58029 | 40135 | 37459 |
| int2 | 53866 | 39886 | 37458 |

### Full-set production validation

Actual RV32 machine code for fc1/fc2 on every image, dispatched at batch 1; other layers NumPy. Exact logits compared to reference.

- int4: 10,000 images, 2,040,000 exact FC outputs, 9,874 correct predictions (98.74%).
- int2: 10,000 images, 2,040,000 exact FC outputs, 9,627 correct predictions (96.27%).

Separately, tests/test_e2e.py checks all five simulated matrix products in 111 inferences across INT8/INT4/INT2 and all six runner modes.
