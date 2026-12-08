"""Regression checks for the production geometry flag, layout, and dispatch."""
import os
import sys
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from rvsim import CPU, Memory, assemble
from rvsim.accel import AIAccel
from rvsim.kernels import run_matmul, resolve_mode, pack


class HybridTests(unittest.TestCase):
    def test_signed_tails_and_overflow(self):
        rng = np.random.default_rng(6053)
        for bits in (2, 4, 8, 16, 32):
            lo, hi = -(1 << (bits-1)), (1 << (bits-1))-1
            for M, K, N in ((1, 1, 1), (3, 7, 19), (1, 37, 84), (2, 5, 16)):
                A = rng.choice([lo, hi, 0, -1], (M, K)).astype(np.int64)
                B = rng.choice([lo, hi, 0, -1], (K, N)).astype(np.int64)
                # Python integers give an independent, overflow-free oracle.
                ref = np.array([[((sum(int(A[i,k])*int(B[k,j]) for k in range(K))
                                    + 2**31) % 2**32) - 2**31
                                 for j in range(N)] for i in range(M)], np.int32)
                for mode in ('gemm_vec', 'gemm_hybrid'):
                    for bus in (3, 4, 8, 16):
                        C, _ = run_matmul(A, B, mode, bits, accel_cycles={'bus_bytes': bus})
                        np.testing.assert_array_equal(C, ref)

    def test_geometry_switch_in_one_cpu(self):
        mem = Memory(65536)
        rng = np.random.default_rng(42)
        src = []
        refs = []
        for idx, vector in enumerate((False, True, False)):
            rows, cols = (1, 16) if vector else (4, 4)
            K = 7
            A = rng.integers(-8, 8, (rows, K))
            B = rng.integers(-8, 8, (K, cols))
            a, b, c = 4096+idx*1024, 4352+idx*1024, 4608+idx*1024
            mem.write(a, pack(A.T, 4)); mem.write(b, pack(B, 4))
            typ = 3 | 8 | (16 if vector else 0)
            src.append(f'''li t0, {(rows<<16)|cols}
li t1, {(typ<<16)|K}
gemm.set t0, t1
li a0, {a}
li a1, {b}
gemm.cal a0, a1
li a2, {c}
gemm.wb a2
''')
            refs.append((c, (A @ B).astype(np.int32)))
        code, _ = assemble('\n'.join(src)+'ecall\n')
        mem.write(0, code)
        accel = AIAccel()
        cpu = CPU(mem, accel)
        cpu.run(0)
        for addr, ref in refs:
            got = np.frombuffer(mem.read(addr, 64), '<i4').reshape(ref.shape)
            np.testing.assert_array_equal(got, ref)
        self.assertEqual((accel.tile_rows, accel.tile_cols), (4, 4))
        self.assertEqual(accel.n_mac, 3*16*7)

    def test_dispatch(self):
        for bits in (2, 4, 8, 16, 32):
            self.assertEqual(resolve_mode('gemm_hybrid', 1, bits),
                             'gemm_vec' if bits in (2, 4) else 'gemm_blk')
            self.assertEqual(resolve_mode('gemm_hybrid', 2, bits), 'gemm_blk')

    def test_cost_and_invalid_inputs(self):
        # One 1x16 tile: A=4 bytes, B=56; reads=1+14 bursts; WB=16 cycles.
        _, st = run_matmul(np.ones((1,7), int), np.ones((7,16), int), 'gemm_vec', 4)
        self.assertEqual(st.mem_rd_bytes, 60)
        self.assertEqual(st.mem_wr_bytes, 64)
        cpu = CPU(Memory(65536), AIAccel())
        for typ in (19, 5, 32):
            with self.assertRaises(ValueError):
                cpu.accel.execute(cpu, 0, 0, (1<<16)|16, (typ<<16)|7, 0)
        with self.assertRaises(ValueError):
            AIAccel({'bus_bytes': 0})
        with self.assertRaises(ValueError):
            run_matmul(np.ones((1,65536)), np.ones((65536,1)), 'gemm_vec', 2)


if __name__ == '__main__':
    unittest.main()
