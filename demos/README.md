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
