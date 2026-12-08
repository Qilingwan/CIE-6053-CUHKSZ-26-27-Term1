"""Correctness tests: ISA basics + every matmul kernel against numpy."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from rvsim import CPU, Memory, assemble
from rvsim.kernels import run_matmul


def run(src):
    mem = Memory(1 << 16)
    code, _ = assemble(src)
    mem.write(0, code)
    cpu = CPU(mem)
    cpu.run(0)
    return cpu


def test_isa():
    c = run("""
    li a0, 100000
    li a1, -7
    div a2, a0, a1
    rem a3, a0, a1
    mulh a4, a0, a0
    srai a5, a1, 1
    sltu a6, a1, a0
    li t0, 0x8000
    sw a1, 0(t0)
    lb s0, 0(t0)
    lbu s1, 0(t0)
    li t1, 0
    li t2, 10
L:  addi t1, t1, 3
    addi t2, t2, -1
    bnez t2, L
    jal ra, F
    ecall
F:  li s2, 42
    ret
""")
    x = [v - (1 << 32) if v >> 31 else v for v in c.x]
    r = dict(a2=x[12], a3=x[13], a4=x[14], a5=x[15], a6=x[16], s0=x[8], s1=x[9], t1=x[6], s2=x[18])
    exp = dict(a2=-14285, a3=5, a4=2, a5=-4, a6=0, s0=-7, s1=249, t1=30, s2=42)
    assert r == exp, (r, exp)
    print("ISA test ok")


def test_matmul():
    rng = np.random.default_rng(0)
    for bits in (32, 16, 8, 4, 2):
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1))
        if bits == 32: lo, hi = -1000, 1000
        A = rng.integers(lo, hi, (10, 37)); B = rng.integers(lo, hi, (37, 7))
        ref = (A @ B).astype(np.int32)
        for mode in ('scalar', 'scalar_opt', 'gemm', 'gemm_blk', 'dot'):
            if mode == 'dot' and bits == 32: continue
            C, st = run_matmul(A, B, mode, bits)
            assert np.array_equal(C, ref), (mode, bits)
            print(f"{mode:6s} {bits:2d}-bit ok  {st}")


if __name__ == '__main__':
    test_isa()
    test_matmul()
