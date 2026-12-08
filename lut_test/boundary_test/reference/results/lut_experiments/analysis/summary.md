# LUT experiments 1, 2, 4

LUT cycles: analytical task schedule. GEMM cycles: RV32 instruction simulation.
Matmul only; no equal-area claim. Host timings are uncontrolled single-run samples.
Correctness sample: 10 images; full test set: False.

## Experiment 1: layer selection

| Config | LUT layers | Exact logits | Correct/images | Combined cycles | Speedup |
|---|---|---|---|---|---|
| int4 | none | True | 10/10 | 58029 | 1.000 |
| int4 | fc1 | True | 10/10 | 88732 | 0.654 |
| int4 | fc2 | True | 10/10 | 64425 | 0.901 |
| int4 | fc1,fc2 | True | 10/10 | 95128 | 0.610 |
| int4 | conv2 | True | 10/10 | 266314 | 0.218 |
| int2 | none | True | 10/10 | 53866 | 1.000 |
| int2 | fc1 | True | 10/10 | 72970 | 0.738 |
| int2 | fc2 | True | 10/10 | 57874 | 0.931 |
| int2 | fc1,fc2 | True | 10/10 | 76978 | 0.700 |
| int2 | conv2 | True | 10/10 | 186151 | 0.289 |

## Experiment 2: sampled crossover

The first measured N with speedup > 1 is a sampled crossing, not a proven monotonic threshold.

| Config | K | Group | Table policy | First sampled faster N |
|---|---|---|---|---|
| int2 | 120 | 4 | rebuild | not observed |
| int2 | 120 | 4 | retain | not observed |
| int2 | 400 | 4 | rebuild | not observed |
| int2 | 400 | 4 | retain | not observed |
| int4 | 120 | 4 | rebuild | not observed |
| int4 | 120 | 4 | retain | not observed |
| int4 | 400 | 4 | rebuild | not observed |
| int4 | 400 | 4 | retain | not observed |

## Experiment 4: pipeline

Stacked plot assigns overlapping wall time once, with priority compute > build > transfer.
Service work is recorded separately in JSON; it must not be added as wall time.

| Config/layer/policy | Schedule | Cycles | Local bytes | Hidden service cycles |
|---|---|---|---|---|
| int4/fc1/retain | serial | 32628 | 1794 | 0 |
| int4/fc1/retain | weight_overlap | 16272 | 1858 | 5956 |
| int4/fc1/retain | build_overlap | 14589 | 1858 | 7639 |
| int4/fc1/rebuild | serial | 37728 | 210 | 0 |
| int4/fc1/rebuild | weight_overlap | 21328 | 274 | 6000 |
| int4/fc1/rebuild | build_overlap | 14596 | 290 | 12732 |
| int4/fc2/retain | serial | 7080 | 674 | 0 |
| int4/fc2/retain | weight_overlap | 3686 | 738 | 1234 |
| int4/fc2/retain | build_overlap | 3193 | 738 | 1727 |
| int4/fc2/rebuild | serial | 8100 | 210 | 0 |
| int4/fc2/rebuild | weight_overlap | 4680 | 274 | 1260 |
| int4/fc2/rebuild | build_overlap | 3201 | 290 | 2739 |
| int2/fc1/retain | serial | 17628 | 1761 | 0 |
| int2/fc1/retain | weight_overlap | 9450 | 1793 | 2978 |
| int2/fc1/retain | build_overlap | 7767 | 1793 | 4661 |
| int2/fc1/rebuild | serial | 22728 | 177 | 0 |
| int2/fc1/rebuild | weight_overlap | 14528 | 209 | 3000 |
| int2/fc1/rebuild | build_overlap | 8093 | 225 | 9435 |
| int2/fc2/retain | serial | 3930 | 641 | 0 |
| int2/fc2/retain | weight_overlap | 2233 | 673 | 617 |
| int2/fc2/retain | build_overlap | 1740 | 673 | 1110 |
| int2/fc2/rebuild | serial | 4950 | 177 | 0 |
| int2/fc2/rebuild | weight_overlap | 3240 | 209 | 630 |
| int2/fc2/rebuild | build_overlap | 1906 | 225 | 1964 |

![Reuse](reuse.png)

![Pipeline](pipeline.png)
