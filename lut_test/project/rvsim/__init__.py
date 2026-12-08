"""rvsim: RV32IM instruction-set simulator with custom AI instructions (opcode 0x77)."""
from .rv32 import CPU, Memory, Stats
from .assembler import assemble
from .accel import AIAccel
