import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lut_single import selected_mode, assert_route
from rvsim.rv32 import Stats


class RouteTests(unittest.TestCase):
    def test_exactly_one_lut_layer(self):
        for selected in ('fc1', 'fc2'):
            routes = {name: selected_mode(name, selected) for name in ('conv1','conv2','fc1','fc2','fc3')}
            self.assertEqual([n for n,m in routes.items() if m == 'lut'], [selected])

    def test_actual_instruction_classes_checked(self):
        stats = Stats()
        stats.by_class = {'lut_run': 1}
        assert_route(stats, 'fc1', 'fc1')
        with self.assertRaises(AssertionError):
            assert_route(stats, 'fc2', 'fc1')
        stats.by_class = {'gemm_cal': 1}
        assert_route(stats, 'fc2', 'fc1')
        with self.assertRaises(AssertionError):
            assert_route(stats, 'fc1', 'fc1')

    def test_invalid_selection(self):
        with self.assertRaises(ValueError):
            selected_mode('fc1', 'conv2')


if __name__ == '__main__':
    unittest.main(verbosity=2)
