"""Targeted correctness and accounting tests for the feasibility demo."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demos.lut_feasibility import PackedLUTWeights, LUTConfig, lut_cost, run_1x16


class LUTDemoTests(unittest.TestCase):
    def test_all_scalar_products(self):
        A = np.arange(8, dtype=np.int64).reshape(8, 1)
        B = np.arange(-8, 8, dtype=np.int64).reshape(1, 16)
        for group in (2, 4, 8):
            np.testing.assert_array_equal(PackedLUTWeights(B, group).multiply(A), A @ B)
        np.testing.assert_array_equal(run_1x16(A, B)[0], A @ B)

    def test_random_shapes_and_signed_extremes(self):
        rng = np.random.default_rng(6053)
        for M, K, N in ((1, 1, 1), (3, 7, 17), (2, 9, 31),
                        (1, 400, 120), (1, 120, 84), (5, 16, 16)):
            A = rng.integers(0, 8, (M, K))
            B = rng.integers(-8, 8, (K, N))
            for group in (2, 4, 8):
                packed = PackedLUTWeights(B, group)
                np.testing.assert_array_equal(packed.multiply(A), (A @ B).astype(np.int32))
                np.testing.assert_array_equal(packed.multiply(np.zeros_like(A)), 0)
            for bus in (4, 8, 16):
                actual, stats = run_1x16(A, B, bus)
                np.testing.assert_array_equal(actual, (A @ B).astype(np.int32))
                self.assertGreater(stats.cycles, 0)

    def test_every_four_weight_pattern(self):
        # Every possible signed INT4 tuple, including -8 and the sign bit.
        codes = np.arange(65536, dtype=np.int64)
        B = np.stack([((codes >> (4 * i)) & 15) for i in range(4)])
        B = np.where(B >= 8, B - 16, B)
        A = np.array([[1, 2, 4, 7], [7, 7, 7, 7], [0, 0, 0, 0]])
        for group in (4, 8):
            np.testing.assert_array_equal(PackedLUTWeights(B, group).multiply(A), A @ B)

    def test_cost_accounting(self):
        serial = lut_cost(1, 400, 120, LUTConfig())
        self.assertEqual(serial['lookup_count'], 48000)
        self.assertEqual(serial['subset_additions'], 1100)
        self.assertEqual(serial['table_build_cycles'], 1600)
        self.assertEqual(serial['read_bytes'], 24200)
        self.assertEqual(serial['table_bytes'], 16)
        self.assertEqual(serial['accumulator_bytes'], 480)
        parts = ('control_cycles', 'activation_load_cycles', 'table_build_cycles',
                 'overlapped_execution_cycles', 'writeback_cycles')
        self.assertEqual(serial['cycles'], sum(serial[p] for p in parts))
        pipelined = lut_cost(1, 400, 120, LUTConfig(overlap=True))
        self.assertLess(pipelined['cycles'], serial['cycles'])
        group8 = lut_cost(1, 400, 120, LUTConfig(group=8))
        self.assertEqual(group8['lookup_count'], 24000)
        self.assertEqual(group8['subset_additions'], 12350)
        self.assertEqual(group8['table_bytes'], 256)

    def test_every_int2_four_weight_pattern(self):
        codes = np.arange(256, dtype=np.int64)
        B = np.stack([(codes >> (2 * i)) & 3 for i in range(4)])
        B = np.where(B >= 2, B - 4, B)
        patterns = np.arange(16, dtype=np.int64)
        A = np.stack([(patterns >> i) & 1 for i in range(4)], axis=1)
        for group in (2, 4, 8):
            packed = PackedLUTWeights(B, group, weight_bits=2, activation_bits=2)
            np.testing.assert_array_equal(packed.multiply(A), (A @ B).astype(np.int32))

    def test_conv2_and_tail_shapes(self):
        rng = np.random.default_rng(6053)
        for bits in (2, 4):
            limit = 1 << (bits - 1)
            for M, K, N in ((100, 150, 16), (3, 7, 17)):
                A = rng.integers(0, limit, (M, K))
                B = rng.integers(-limit, limit, (K, N))
                for group in (2, 4, 8):
                    packed = PackedLUTWeights(B, group, weight_bits=bits, activation_bits=bits)
                    np.testing.assert_array_equal(packed.multiply(A), (A @ B).astype(np.int32))
        with self.assertRaises(ValueError):
            PackedLUTWeights(np.array([[2]]), weight_bits=2)
        with self.assertRaises(ValueError):
            PackedLUTWeights(np.array([[1]]), weight_bits=2, activation_bits=2).multiply(np.array([[2]]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            PackedLUTWeights(np.zeros((4, 2), dtype=int), 3)
        with self.assertRaises(ValueError):
            PackedLUTWeights(np.array([[8]]))
        with self.assertRaises(ValueError):
            PackedLUTWeights(np.array([[1]])).multiply(np.array([[-1]]))
        with self.assertRaises(ValueError):
            run_1x16(np.array([[8]]), np.array([[1]]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
