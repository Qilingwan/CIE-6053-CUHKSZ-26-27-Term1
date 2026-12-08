# INT4 LUT and 1x16 GEMM feasibility demo

Run from the project root with the existing NumPy dependency and checkpoints:

```powershell
python tests/test_lut_demo.py
python tests/test_rvsim.py
python -m demos.run_lut_demo --images 10000 --sim-images 10
```

The final command regenerates `results/lut_demo.json` without using cached
performance results. It records source, checkpoint and test-data SHA-256 hashes.
The default full-set run uses the saved INT4 QAT model, not additional training.

## What actually executes

- `PackedLUTWeights` packs signed INT4 weights into group/bit-plane indices.
  `multiply` builds activation-dependent subset-sum tables and performs exact
  lookup/shift/add arithmetic. g=4 outputs drive fc1/fc2 inference on all 10,000
  images; g=8 and NumPy outputs are checked strictly at each replacement layer.
  Other layers use the existing NumPy reference during this full-set pass.
- `run_1x16` assembles real RISC-V instructions and runs the existing CPU with
  an isolated accelerator subclass. It changes blocked GEMM geometry to 1x16.
  This demo reuses the GEMM encodings in a separate CPU instance; it does not
  define a production ISA that switches both geometries in one CPU instance.
- Ten end-to-end simulator inputs cover all ten labels. Every layer's integer
  outputs and the final logits are compared with the NumPy reference using
  strict equality. fc1/fc2 use 1x16; other layers use existing blocked GEMM.
- LUT timing is an analytical architecture model, not executed RISC-V LUT
  instructions. Host Python timings are included only as implementation data.

## Numerical checks

The dedicated test suite covers all 128 scalar activation/weight combinations,
all 65,536 four-weight INT4 tuples, zero input, the -8 sign extreme, partial
groups, partial output tiles, multiple rows, three bus widths, invalid inputs,
and hand-checked operation counts. LUT code supports g=2/4/8; the architecture
sweep focuses on g=4/8. Model tests compare 4,080,000 fc output integers across
the two LUT group sizes. The prototype intentionally restricts activations to
the project's current 0..7 range and accepts weights -8..7.

## Timing and resource assumptions

Both GEMM variants share the existing core instruction timing, bus width,
16 MAC count, tile setup/writeback costs, and ideal streaming load/compute
overlap. Their dimensions, transactions and padded outputs differ. They are
not equal-area designs. For fc1 a fully staged 1x16 input/weight tile would
occupy 3,400 bytes versus 1,600 bytes for 4x4, excluding output registers.
Neither model implements RTL, physical SRAM ports, cache misses or DRAM.
Initial host packing/im2col/postprocessing costs are excluded from both
GEMM cycle totals, as in the original project. Thus totals are matrix-product
cycles, not total application latency.

The LUT sweep covers 240 layer/configuration pairs:

- g=4/8; shared data bus=4/8/16 bytes per cycle.
- Table read ports=1/2/4/8/16, with the same number of shift/add lanes.
- Builder add lanes=1/4, with corresponding table write capability assumed.
- Serial phases versus independent pipelined lookup/accumulation and weight
  prefetch. Pipeline drain is charged per bit-plane. No inter-group overlap
  or overlap of table build and lookup is assumed.

Every group charges activation loading, zero/singleton table initialization,
dependency-level subset additions, weight-index reads, lookup, shift/add and
controller work. One INT32 accumulator per output stays resident. LUT rows
record the table, activation buffer, accumulators and one/two weight buffers.
The local-state byte total is logical capacity, not transistor area. Read-port
replication, muxes, wiring and clock frequency are unverified costs. The small
controller cycle budget represents a proposed controller, not decoded ISA.
Weight index extraction is assumed fixed wiring from the offline packed layout.

The useful comparison is a break-even study under stated assumptions. A small
cycle difference cannot establish a robust physical hardware advantage.

## Interpretation of the completed experiment

See `results/lut_demo_summary.md` for the recorded results. The LUT arithmetic
is exact. The measured Python prototype did not beat NumPy fc execution.
The tested 1x16 instruction-level model reduced total matrix-product cycles by
10.92%. None of the swept LUT timing configurations beat 1x16 at the same bus
width; the best fc2 result is only two modeled cycles apart. More aggressive
overlap, more table ports, or a different controller could change that result.
Physical speed, area and energy remain unverified.


## Experiments 1, 2 and 4 (INT2 / INT4)

Use the `aichip` environment, from `E:\Projects\codex\6053_project`.
The original INT4 experiment above remains historical and is not overwritten.
`PackedLUTWeights` now accepts `weight_bits` and `activation_bits` (2 or 4),
with the same INT4 defaults. The legacy cost formula remains available;
new experiments explicitly select `LUTConfig(scheduled=True)`.

```powershell
conda activate aichip
Set-Location 'E:\Projects\codex\6053_project'
python -B tests/test_lut_demo.py
python -B tests/test_lut_experiments.py
python -B -m demos.run_lut_experiments --images 10 --n 16 64 128 --groups 4
python -B -m demos.analyze_lut_experiments
```

The default runner uses INT4 and INT2; `--images 10000` explicitly requests
full-set correctness checks. It never retrains or replaces checkpoints.
Image indices, source/model/data hashes, NumPy version and parameters are saved.
Sample accuracy is not a full-set accuracy claim. Kernel host timings are
single-run implementation measurements, not controlled latency benchmarks.

- Experiment 1: no substitution, FC1 only, FC2 only, both FCs, Conv2 only.
  Every substituted output and final logits are compared exactly with NumPy.
  Untouched layers use NumPy for numerical checking; their modeled cost uses
  fresh `gemm_hybrid` instruction-simulator runs, with `gemm_blk` as a secondary baseline.
- Experiment 2: synthetic M=1, configurable `--k`, `--n`, `--groups`, fixed seed.
  Both `retain` and `rebuild` policies are tested. First faster sampled N is
  reported; monotonicity or a universal break-even threshold is not assumed.
- Experiment 4: serial, weight/execute overlap, and additional cross-group
  build overlap. All use the same resource counts except the last needs two
  table buffers. Weight overlap needs two weight buffers, whose memory is charged.

### Scheduled timing assumptions

The shared nonpreemptive bus serializes activation reads, weight reads and
output writes. An independent builder operates alongside a separate lookup/
accumulate unit. Weight data must be fully loaded before its tile executes;
this is more conservative than the old ideal streaming formula. A table slot
cannot be rebuilt before its previous consumer finishes. The single activation
staging buffer is not overwritten until the previous build finishes. Start and drain costs
are included by scheduling actual task completion times. Initialization writes
are serial; generated sums have `builder_lanes` independent add/write lanes.
Lookup and accumulation have separate pipeline stages when overlap is enabled.
The builder never shares those adders. Bank conflicts, cache effects, physical
port replication and clock/area costs remain unmodeled.

`--output-tile` bounds resident INT32 accumulators. With multiple output tiles,
`retain` stores all K-group tables; `rebuild` regenerates each table per output
tile and reloads activations. `--memory` is a capacity limit in bytes; exceeding
it marks a cost configuration infeasible, while numerical correctness may still pass.
Capacity includes logical tables, accumulators and activation/weight buffers;
it excludes physical multiport replication and controller/register overhead.

Service cycles can overlap and must not be summed as elapsed time. The
`timeline_cycles` decomposition assigns each interval once (control, compute,
build, transfer, idle priority); its sum equals total cycles. Full event records
are available from `lut_cost`, while experiment JSON retains compact aggregates.
No LUT RISC-V instruction or RTL is implemented; modeled savings are not measured
hardware speedups or equal-area results. The legacy INT4 formula and new task
schedule should be compared separately, not treated as identical timing models.

Outputs default to `results/lut_experiments/small.json` and `analysis/`.
Change `--output` to preserve separate sweeps. Analysis creates `summary.md`,
`reuse.png`, and `pipeline.png`; it does not modify the main project report.

+
+## Fixed-profile RV32 LUT instruction (FC1 / FC2)
+
+`python -B -m demos.run_lut_rvsim --images 10000 --e2e-images 10`
+executes FC1/FC2 using `lut.run` machine code on all MNIST test images.
+Other layers use NumPy for the full-set check. The separate ten-image sample
+executes every layer's matrix products in RV32 (hybrid GEMM on other layers).
+Use `--output` to keep smoke tests separate from full-set reports.
+
+The custom-3 opcode remains 0x77. `lut.run rs1` has funct7=4,
+funct3=0, rs2=x0 and rd=x0; rs1 points to a 4-byte-aligned 40-byte
+little-endian descriptor of ten uint32 words:
+
+| Word | Meaning |
+|---|---|
+| 0 | magic 0x4c555431 |
+| 1 | version 1 |
+| 2, 3, 4 | K, N, element bits |
+| 5, 6, 7 | activation, weight-index, output byte addresses |
+| 8, 9 | flags and reserved, both zero |
+
+M is fixed to one, K=1..65535, N=1..128, bits=2 or 4.
+INT4 uses g=8 / 16 lookup and accumulator lanes / 4 builder lanes.
+INT2 uses g=4 / 16 lookup and accumulator lanes / 1 builder lane.
+Both have two LUT slots, two weight buffers and a single activation staging
+buffer. Profiles are fixed; the descriptor cannot silently change resources.
+The logical buffer accounting follows the used N; physical allocation is not
+an area estimate. Two LUT slots remain allocated even for a single group.
+
+Activations are unsigned storage of values 0..2^(bits-1)-1, padded to whole
+groups. Each weight group stores bits*N unsigned g-bit indices in bit-plane,
+then output-column order, little-endian packed and separately byte-aligned.
+The last weight/activation group's nonexistent K positions must be zero.
+Weight preprocessing is offline host work. Output is N little-endian INT32
+values; accumulations wrap modulo 2^32. RAM bounds, region overlap, alignment,
+descriptor versions, reserved fields and padding are checked.
+
+RUN blocks the in-order CPU until writeback. Its internal event scheduler
+reserves a shared bus, independent builder, lookup/accumulator pipeline and
+buffer lifetimes. It commits real simulator-memory reads, subset-sum builds,
+indexed lookups and writes at event completion. The simulator imports no
+analytical `lut_cost` function. The controller prologue costs 2*groups+2;
+builder and lookup-stage durations use the stated candidate resource counts.
+Abstract arbitrary-address read ports, serial table initialization, dedicated
+builder and the controller cost remain timing assumptions, not RTL validation.
+
+The fixed per-layer descriptor is preinitialized in simulator RAM and reused;
CPU descriptor construction stores are not modeled per inference.
Descriptor reads cost ceil(40/bus_bytes) cycles and RUN launch costs one.
+The generated kernel also executes two CPU setup instructions and one ecall.
+At bus=4, this adds 14 cycles to the analytical core schedule. Descriptor data
+traffic is counted; host packing and instruction fetch traffic are excluded
+consistently with the existing simulator. `stats.lut` describes the most recent
+launch and `stats.lut_runs` preserves all launches for auditing.
+
+`mode='lut'` is explicit and rejects unsupported shapes. The existing default
+hybrid GEMM dispatcher is not changed. Because simulator sources change, old
+main-report provenance is stale until its original experiments are refreshed;
+do not overwrite their hashes or reuse stale caches as current measurements.
+New validation reports live separately under `results/lut_rvsim/`.
+
+
+### Independent single-layer machine-code validation
+
+```powershell
+python -B tests/test_lut_single_routes.py
+python -B tests/validate_lut_single.py --images 10000 --e2e-images 10
+```
+
+This separately validates FC1-only LUT and FC2-only LUT, for both INT4 and
+INT2. Both FC layers execute RV32 machine code on EVERY image: the selected
+layer uses LUT and the other uses hybrid GEMM. Per-layer instruction classes,
+route counts, integer outputs and final logits are checked. Convolutions and
+FC3 use NumPy in the full-set pass; the separate ten-class sample executes all
+five matrix products in RV32 and directly checks the total cycle count.
+
+`--cfg int4` or `--cfg int2` can run independent jobs; use distinct `--output`
+paths for parallel runs. `--single fc1` or `--single fc2` selects one case.
+The default result is `results/lut_rvsim/single_10000.json`. Progress snapshots
+are separate and must not be accepted as a completed full-set report.
+