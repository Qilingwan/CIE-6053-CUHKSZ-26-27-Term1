"""Exploratory extensions: operand reuse, subword lanes, fused requantizing write-back."""
import os
import sys
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from rvsim import CPU, Memory, assemble
from rvsim.accel import AIAccel
from rvsim.kernels import run_matmul, choose_order, pack, EXTENSIONS
from explore.fused import fixed_point, requantize


def wrap32(A, B):
    """Overflow-free Python-integer oracle with 32-bit wrap-around."""
    M, K = A.shape
    N = B.shape[1]
    return np.array([[((sum(int(A[i, k]) * int(B[k, j]) for k in range(K)) + 2**31) % 2**32) - 2**31
                      for j in range(N)] for i in range(M)], np.int32)


SHAPES = ((1, 1, 1), (1, 37, 84), (3, 7, 19), (9, 25, 6), (8, 30, 16))


class ExtensionTests(unittest.TestCase):
    def test_encoding(self):
        code, _ = assemble('gemm.cal.ra a1, a2\ngemm.cal.rb a1, a2\ngemm.cal.rab a1, a2\n'
                           'gemm.qset t2\ngemm.wbq a3, t1')
        words = [int.from_bytes(code[i:i + 4], 'little') for i in range(0, len(code), 4)]
        self.assertEqual([(w >> 25, (w >> 12) & 7, w & 0x7F) for w in words],
                         [(1, 1, 0x77), (1, 2, 0x77), (1, 3, 0x77), (4, 0, 0x77), (5, 0, 0x77)])

    def test_reuse_and_subword_exact(self):
        rng = np.random.default_rng(6053)
        for bits in (2, 4, 8, 16, 32):
            lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            for M, K, N in SHAPES:
                A = rng.choice([lo, hi, 0, -1, 1], (M, K)).astype(np.int64)
                B = rng.choice([lo, hi, 0, -1, 1], (K, N)).astype(np.int64)
                ref = wrap32(A, B)
                for mode in ('gemm_reuse', 'gemm_reuse_sw'):
                    for acc in ({}, {'bus_bytes': 3}, {'bus_bytes': 16}, {'tile_buf_bytes': 1}):
                        C, _ = run_matmul(A, B, mode, bits, accel_cycles=acc)
                        np.testing.assert_array_equal(C, ref)

    def test_reuse_reduces_traffic_only(self):
        A = np.ones((16, 25), int)
        B = np.ones((25, 8), int)
        _, base = run_matmul(A, B, 'gemm_hybrid', 8)
        _, reuse = run_matmul(A, B, 'gemm_reuse', 8)
        _, nobuf = run_matmul(A, B, 'gemm_reuse', 8, accel_cycles={'tile_buf_bytes': 64})
        # B-resident order: 2 B tiles once + 8 A tiles, 100 bytes each.
        self.assertEqual((base.mem_rd_bytes, reuse.mem_rd_bytes), (1600, 1000))
        self.assertEqual(nobuf.mem_rd_bytes, base.mem_rd_bytes)
        self.assertLess(reuse.cycles, base.cycles)

    def test_choose_order(self):
        self.assertEqual(choose_order(196, 2, 100, 100, 2048), ('ji', True))
        self.assertEqual(choose_order(1, 8, 100, 1600, 2048), ('ij', True))
        self.assertEqual(choose_order(196, 2, 100, 100, 50), ('ij', False))
        self.assertEqual(choose_order(1, 1, 10, 10, 2048), ('ij', False))

    def test_reuse_requires_held_tile(self):
        for buf in (2048, 4):
            mem = Memory(65536)
            mem.write(4096, pack(np.ones((7, 4)), 8))
            code, _ = assemble(f'li a1, 4096\nli t0, {(4 << 16) | 4}\nli t1, {((2 | 8) << 16) | 7}\n'
                               'gemm.set t0, t1\ngemm.cal a1, a1\ngemm.cal.ra a1, a1\necall')
            mem.write(0, code)
            cpu = CPU(mem, AIAccel({'tile_buf_bytes': buf}))
            if buf == 4:
                with self.assertRaises(RuntimeError):
                    cpu.run(0)
            else:
                cpu.run(0)
        cpu = CPU(Memory(65536), AIAccel())
        cpu.accel.execute(cpu, 0, 0, (4 << 16) | 4, (2 << 16) | 7, 0)   # non-blocked
        with self.assertRaises(ValueError):
            cpu.accel.execute(cpu, 1, 1, 0, 0, 0)
        with self.assertRaises(ValueError):                              # subword needs blocked
            cpu.accel.execute(cpu, 0, 0, (4 << 16) | 4, ((2 | 32) << 16) | 7, 0)

    def test_subword_pe_cycles(self):
        for bits, lanes in ((2, 4), (4, 2), (8, 1), (16, 1)):
            for subword in (False, True):
                t = {2: 4, 4: 3, 8: 2, 16: 1}[bits] | 8 | (32 if subword else 0)
                cpu = CPU(Memory(65536), AIAccel())
                cpu.accel.execute(cpu, 0, 0, (4 << 16) | 4, (t << 16) | 150, 0)
                cpu.accel.execute(cpu, 1, 0, 4096, 8192, 0)
                cyc = cpu.accel.execute(cpu, 1, 3, 4096, 8192, 0)[1]    # both reused: PE-bound
                self.assertEqual(cyc, 2 + -(-150 // (lanes if subword else 1)))

    def test_fused_writeback_exact(self):
        rng = np.random.default_rng(7)
        for bits in (2, 4, 8):
            lo, hi = -(1 << (bits - 1)) + 1, (1 << (bits - 1)) - 1
            for M, K, N in SHAPES:
                A = rng.integers(0, hi + 1, (M, K))
                B = rng.integers(lo, hi + 1, (K, N))
                for r, qmax in ((0.013, 127), (0.37, 7), (2.5, 1)):
                    m0, shift = fixed_point(r)
                    rq = dict(m0=m0, shift=shift, qmax=qmax, bias=rng.integers(-300, 300, N))
                    for acc in ({}, {'bus_bytes': 3}):
                        C, st = run_matmul(A, B, 'gemm_fused', bits, accel_cycles=acc, requant=rq)
                        np.testing.assert_array_equal(C, requantize(A @ B, rq))

    def test_fused_guards_and_fixed_point(self):
        for r in (1e-6, 0.0123, 0.5, 1.0, 3.7, 1000.0):
            m0, shift = fixed_point(r)
            self.assertTrue(1 << 30 <= m0 < 1 << 31)
            self.assertLess(abs(m0 * 2.0 ** -shift / r - 1), 2 ** -30)
        rq = dict(m0=1 << 30, shift=31, qmax=7, bias=[0])
        with self.assertRaises(ValueError):
            run_matmul(np.ones((1, 4)), np.ones((4, 1)), 'gemm_reuse_sw', 4, requant=rq)
        cpu = CPU(Memory(65536), AIAccel())
        with self.assertRaises(RuntimeError):
            cpu.accel.execute(cpu, 5, 0, 4096, 0, 0)

    def test_modes_registered(self):
        self.assertEqual(list(EXTENSIONS), ['gemm_reuse', 'gemm_reuse_sw', 'gemm_fused'])


if __name__ == '__main__':
    unittest.main()
