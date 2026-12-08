"""A cache hit must match source, checkpoint and the actual test image."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import run_sim


class CacheTests(unittest.TestCase):
    def test_invalidation_and_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp, 'int_qat_int4.pkl')
            shutil.copyfile(Path(run_sim.CK, checkpoint.name), checkpoint)
            with patch.object(run_sim, 'CK', tmp), patch.object(run_sim, 'RES', tmp), \
                    patch.object(run_sim, 'run_matmul', wraps=run_sim.run_matmul) as mm, \
                    contextlib.redirect_stdout(io.StringIO()):
                def run(image=0, force=False):
                    run_sim.main(1e9, image, ['int4'], ['gemm_hybrid'], force)
                run()
                self.assertEqual(mm.call_count, 5)
                run()
                self.assertEqual(mm.call_count, 5)  # identical input hits cache
                run(1)
                self.assertEqual(mm.call_count, 10)
                run(1, True)
                self.assertEqual(mm.call_count, 15)
                with checkpoint.open('ab') as f:
                    f.write(b'changed checkpoint bytes')
                run(1)
                self.assertEqual(mm.call_count, 20)
                with patch.object(run_sim, 'source_signature', return_value='changed-source'):
                    run(1)
                self.assertEqual(mm.call_count, 25)
                path = Path(tmp, 'sim.json')
                data = json.loads(path.read_text())
                del data['int4/gemm_hybrid']['signature']
                path.write_text(json.dumps(data))
                run(1)
                self.assertEqual(mm.call_count, 30)  # pre-signature result invalidates
                self.assertFalse(Path(tmp, 'sim.json.tmp').exists())


if __name__ == '__main__':
    unittest.main()
