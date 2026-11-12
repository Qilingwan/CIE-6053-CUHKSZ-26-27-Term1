# AI Chips Final Project (CIE6053)

> 中文详细流程说明见 **`00_项目流程说明.md`**（组员请先读那份）。

## Custom GEMM / Low-bit Dot-Product Instructions on RISC-V for Quantized LeNet-5

Everything is pure Python + numpy (+ matplotlib for figures); no GPU, no PyTorch.
Install: `pip install -r requirements.txt` (Python >= 3.8). MNIST is already in `data/mnist/`
(from https://storage.googleapis.com/cvdf-datasets/mnist/).

Course topics demonstrated: **Neural Networks**, **Microprocessor ISA** (RV32IM + custom
instructions), **Matrix & Convolution Optimization** (im2col -> GEMM, 4x4 PE array, blocked
layout), **Quantization** (PTQ/QAT, INT16/8/4/2), **Memory Bottlenecks** (traffic counting,
Roofline, bus-width sweep), plus an **ASIC** area/energy estimate from the Session 2 slide data.

## Pipeline (run in this order, from this folder)
```
python tests/test_rvsim.py     # ISA + every matmul kernel vs numpy            (~2 s)
python train.py fp32 --epochs 4                # FP32 LeNet-5, numpy backprop  (~2 min)
python train.py qat --cfg int8 --epochs 2      # quantization-aware fine-tune
python train.py qat --cfg int4 --epochs 3
python train.py qat --cfg int2 --epochs 3
python quantize.py             # PTQ + integer export, integer-only accuracy
python run_sim.py              # full inference on the RISC-V simulator, 4 configs x 4 implementations (~1 min)
python tests/test_e2e.py       # 81 simulator inferences == integer reference
python design_sweep.py         # bus width sweep
python analyze.py              # results/summary.md + results/figs/*.png
```
`train.py` / `run_sim.py` accept `--budget SECONDS` and resume from where they stopped.

## Layout
```
rvsim/rv32.py        RV32IM ISS: executes real 32-bit machine code, counts cycles / instructions / bytes
rvsim/accel.py       custom opcode 0x77: GEMM_SET/CAL/WB (4x4 PE array), DOT.{H,B,N,C}, blocked mode
rvsim/assembler.py   two-pass assembler incl. custom mnemonics
rvsim/kernels.py     code generators: scalar (naive) / scalar_opt (unrolled) / dot / gemm / gemm_blk + runner
lenet/model.py       numpy LeNet-5, im2col conv, manual backprop, fake-quant (STE)
lenet/quant.py       configs, calibration (MSE clipping), integer export, integer-only inference
lenet/data.py        MNIST loader (data/mnist/*.gz)
checkpoints/         trained FP32 / QAT models and integer exports
results/             accuracy.json, sim.json, design_sweep.json, summary.md, figs/
teaching_materials/  lecture slides
```

## Custom instruction encoding (R-type, opcode 0x77, custom-3 space)
| instr | funct7 | rs1 | rs2 | rd |
|---|---|---|---|---|
| gemm.set | 0 | (M<<16)\|N | (type<<16)\|K | - |
| gemm.cal | 1 | A tile addr | B tile addr | - |
| gemm.wb  | 2 | C tile addr | - | - |
| dot.{h,b,n,c} | 3 (funct3 0..3, +4 unsigned) | packed a | packed b | sum |

type: 0=32b 1=16b 2=8b (as on the slides), 3=4b 4=2b (FlexBits-style extension), +8 = blocked layout (our extension).

Cycle model: in-order RI5CY-like core (ALU/MUL 1, load 2, taken branch 3, DIV 35);
32-bit data bus (4 B/cycle) shared by CPU and accelerator; GEMM_CAL overlaps loads with the PE array.

## Key results (see results/summary.md)
- Accuracy: FP32 98.87% | INT8 98.83% | INT4 98.74% (QAT) | INT2 PTQ 68.2% -> QAT 96.3%.
- One inference, INT8: naive scalar 5.09 M cycles, unrolled scalar 3.21 M (the fair baseline),
  DOT.B 1.26 M (2.6x vs unrolled), GEMM 94.7 k (33.9x vs unrolled, 53.8x vs naive).
- INT4/INT2 + blocked layout: 65.1 k cycles (49x vs unrolled); estimated energy ~30-44x lower.
- Plain GEMM gets no gain from 4/2-bit: each k-step is a separate short load -> bus transactions,
  not bytes, are the bottleneck. Blocked layout fixes this; beyond 8 B/cycle the 4x4 PE array is the roof.
- INT16 overflows the 32-bit accumulator (accuracy 82.6% vs 98.9% with 64-bit) -> needs wider accumulators.

## Limitations (state them in the report)
- im2col, requantization (scale/bias), ReLU and max-pool run on the host in Python; only the
  matrix multiplies (99%+ of the MACs) run on the simulator.
- Cycle numbers come from our timing model, not RTL; power/area are taken from the course slides.
- Batch size 1: FC layers use only 1 of 4 PE rows.

## Suggested split (4 people)
A: model, PTQ/QAT (lenet/, train.py, quantize.py) · B: ISA simulator + assembler (rvsim/rv32.py, assembler.py)
C: custom instructions, PE array, kernels, blocked layout (accel.py, kernels.py) · D: experiments, Roofline, ASIC estimate (run_sim.py, design_sweep.py, analyze.py)
