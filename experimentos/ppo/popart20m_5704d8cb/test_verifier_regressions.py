"""Independent process-safety regressions; no training or policy outcomes."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from experiments.popart20m_5704d8cb import experiment as exp, evidence, supervise

class VerifierRegressions(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='popart-verifier-'))
        print(f'RETAINED_SCRATCH={self.root}', flush=True)

    def test_cli_help_is_cpu_free(self):  # S1,S3
        for module in ('experiment', 'evidence', 'supervise'):
            code = ('import sys,runpy;sys.argv=["probe","--help"];'
                    'runpy.run_module("experiments.popart20m_5704d8cb.' + module + '",run_name="__main__")')
            result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('usage:', result.stdout)
        result = subprocess.run([sys.executable, '-c', 'import sys; from experiments.popart20m_5704d8cb import experiment,evidence,supervise; assert '+repr('jax')+' not in sys.modules'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_locked_cli_rejects_before_plan_access(self):  # S3,S5
        before = b'preserved existing data'
        protected = self.root / 'existing.bin'
        protected.write_bytes(before)
        with exp.exclusive_lock(self.root / 'experiment.lock'):
            result = subprocess.run([sys.executable, '-m', exp.PACKAGE + '.experiment',
                '--runtime-dir', str(self.root), '--experiment-dir', str(self.root / 'absent'),
                '--phase', 'holdout'], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 2)
        self.assertIn('duplicate work is refused', result.stderr)
        self.assertEqual(protected.read_bytes(), before)
        self.assertFalse((self.root / 'absent').exists())

    def test_started_holdout_never_restarts(self):  # S5
        output = self.root / 'output'
        (output / 'holdout').mkdir(parents=True)
        exp.write_json(output / 'plan.json', {})
        reserved = output / 'holdout/started.json'
        exp.write_json(reserved, {'already': 'reserved'})
        before = reserved.read_bytes()
        with patch.object(exp, 'load_plan', return_value={}), patch.object(exp, 'holdout_guard', return_value={}):
            with self.assertRaises(FileExistsError):
                exp.holdout(self.root, output)
        self.assertEqual(reserved.read_bytes(), before)
        self.assertFalse((output / 'holdout/complete.json').exists())

    def test_cleanup_reaps_only_owned_child(self):  # S1,S5
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
        owned = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
        try:
            supervise.cleanup_owned(owned)
            self.assertIsNotNone(owned.poll())
            self.assertIsNone(unrelated.poll())
        finally:
            # Both Popen handles are owned by this test; no global PID search.
            supervise.cleanup_owned(owned)
            supervise.cleanup_owned(unrelated)

    def test_failed_owned_worker_clears_status(self):  # S1,S5
        status = {}
        result = supervise.run_child([sys.executable, '-c', 'raise SystemExit(7)'], status,
            runtime=self.root, platform='cpu', training=True)
        self.assertEqual(result, 7)
        self.assertIsNone(status['worker_pid'])
        self.assertFalse(status['worker_alive'])
        self.assertFalse(status['inference_worker_alive'])

    def test_training_seed_is_replication_unit(self):  # S5
        rows = [dict(level2_rate=.5, level3_rate=value, puntaje_medio=10) for value in (0, .5, 1)]
        self.assertEqual(exp.aggregate(rows)['level3_rate'], dict(mean=.5, sample_sd=.5, training_models=3))
        self.assertIsNone(exp.aggregate([])['level3_rate']['mean'])

if __name__ == '__main__':
    unittest.main()
