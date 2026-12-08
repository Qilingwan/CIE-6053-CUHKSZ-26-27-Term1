# LUT experiments 1, 2, 4

LUT cycles: analytical task schedule. GEMM cycles: RV32 instruction simulation.
Matmul only; no equal-area claim. Host timings are uncontrolled single-run samples.
Correctness sample: 10000 images; full test set: True.

## Experiment 1: layer selection

| Config | LUT layers | Exact logits | Correct/images | Combined cycles | Speedup |
|---|---|---|---|---|---|
| int4 | none | True | 9874/10000 | 58029 | 1.000 |
| int4 | fc1 | True | 9874/10000 | 83026 | 0.699 |
| int4 | fc2 | True | 9874/10000 | 63281 | 0.917 |
| int4 | fc1,fc2 | True | 9874/10000 | 88278 | 0.657 |
| int4 | conv2 | True | 9874/10000 | 266314 | 0.218 |
| int2 | none | True | 9627/10000 | 53866 | 1.000 |
| int2 | fc1 | True | 9627/10000 | 67264 | 0.801 |
| int2 | fc2 | True | 9627/10000 | 56730 | 0.950 |
| int2 | fc1,fc2 | True | 9627/10000 | 70128 | 0.768 |
| int2 | conv2 | True | 9627/10000 | 186151 | 0.289 |

## Experiment 2: sampled crossover

The first measured N with speedup > 1 is a sampled crossing, not a proven monotonic threshold.

| Config | K | Group | Table policy | First sampled faster N |
|---|---|---|---|---|
| int2 | 120 | 2 | rebuild | not observed |
| int2 | 120 | 2 | retain | not observed |
| int2 | 120 | 4 | rebuild | not observed |
| int2 | 120 | 4 | retain | not observed |
| int2 | 120 | 8 | rebuild | not observed |
| int2 | 120 | 8 | retain | not observed |
| int2 | 400 | 2 | rebuild | not observed |
| int2 | 400 | 2 | retain | not observed |
| int2 | 400 | 4 | rebuild | not observed |
| int2 | 400 | 4 | retain | not observed |
| int2 | 400 | 8 | rebuild | not observed |
| int2 | 400 | 8 | retain | not observed |
| int4 | 120 | 2 | rebuild | not observed |
| int4 | 120 | 2 | retain | not observed |
| int4 | 120 | 4 | rebuild | not observed |
| int4 | 120 | 4 | retain | not observed |
| int4 | 120 | 8 | rebuild | not observed |
| int4 | 120 | 8 | retain | not observed |
| int4 | 400 | 2 | rebuild | not observed |
| int4 | 400 | 2 | retain | not observed |
| int4 | 400 | 4 | rebuild | not observed |
| int4 | 400 | 4 | retain | not observed |
| int4 | 400 | 8 | rebuild | not observed |
| int4 | 400 | 8 | retain | not observed |

## Experiment 4: pipeline

Stacked plot assigns overlapping wall time once, with priority compute > build > transfer.
Service work is recorded separately in JSON; it must not be added as wall time.

| Config/layer/policy | Schedule | Cycles | Local bytes | Hidden service cycles |
|---|---|---|---|---|
| int4/fc1/retain | serial | 32022 | 738 | 0 |
| int4/fc1/retain | weight_overlap | 18822 | 978 | 1600 |
| int4/fc1/retain | build_overlap | 12783 | 994 | 7639 |
| int4/fc1/rebuild | serial | 32022 | 738 | 0 |
| int4/fc1/rebuild | weight_overlap | 18822 | 978 | 1600 |
| int4/fc1/rebuild | build_overlap | 12783 | 994 | 7639 |
| int4/fc2/retain | serial | 6956 | 522 | 0 |
| int4/fc2/retain | weight_overlap | 4076 | 690 | 480 |
| int4/fc2/retain | build_overlap | 2829 | 706 | 1727 |
| int4/fc2/rebuild | serial | 6956 | 522 | 0 |
| int4/fc2/rebuild | weight_overlap | 4076 | 690 | 480 |
| int4/fc2/rebuild | build_overlap | 2829 | 706 | 1727 |
| int2/fc1/retain | serial | 17022 | 617 | 0 |
| int2/fc1/retain | weight_overlap | 9622 | 737 | 1600 |
| int2/fc1/retain | build_overlap | 6553 | 753 | 4669 |
| int2/fc1/rebuild | serial | 17022 | 617 | 0 |
| int2/fc1/rebuild | weight_overlap | 9622 | 737 | 1600 |
| int2/fc1/rebuild | build_overlap | 6553 | 753 | 4669 |
| int2/fc2/retain | serial | 3806 | 437 | 0 |
| int2/fc2/retain | weight_overlap | 2126 | 521 | 480 |
| int2/fc2/retain | build_overlap | 1488 | 537 | 1118 |
| int2/fc2/rebuild | serial | 3806 | 437 | 0 |
| int2/fc2/rebuild | weight_overlap | 2126 | 521 | 480 |
| int2/fc2/rebuild | build_overlap | 1488 | 537 | 1118 |

![Reuse](reuse.png)

![Pipeline](pipeline.png)
