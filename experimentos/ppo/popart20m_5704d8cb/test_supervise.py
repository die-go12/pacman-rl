"""Subprocess order and failure boundaries with no JAX import in the parent."""
import importlib
import unittest
from unittest.mock import patch
from test_experiment import PACKAGE, fixture


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module(PACKAGE + ".supervise")

    def pipeline(self, failure=None):
        runtime, output = fixture()
        seen = []
        def child(command, status, **kwargs):
            phase = command[command.index("--phase") + 1]
            seed = command[command.index("--seed") + 1] if "--seed" in command else None
            seen.append((phase, seed))
            return 9 if failure == len(seen) else 0
        with patch.object(self.module, "validate_start"), patch.object(self.module, "run_child", side_effect=child), \
             patch.object(self.module, "verify_final", return_value={"passed": True}):
            result = self.module.supervise(runtime, output, runtime / "output.zip")
        return result, seen, runtime

    def test_success_order_and_receipt(self):
        result, seen, runtime = self.pipeline()
        self.assertEqual(result, 0)
        self.assertEqual(seen, [("prepare", None), ("train", "0"), ("export", None),
            ("train", "1"), ("export", None), ("train", "2"), ("export", None),
            ("holdout", None), ("export", None), ("all", None)])
        status = self.module.read_json(runtime / "supervisor.json")
        self.assertEqual(status["phase"], "completed")
        self.assertEqual(status["training_returncodes"], {"0": 0, "1": 0, "2": 0})

    def test_each_failure_stops_without_retry(self):
        for point in (1, 2, 3, 4, 6, 8, 9, 10):
            with self.subTest(point=point):
                result, seen, runtime = self.pipeline(point)
                self.assertNotEqual(result, 0)
                self.assertEqual(len(seen), point)
                state = self.module.read_json(runtime / "supervisor.json")
                self.assertEqual(state["phase"], "evidence_warning" if point >= 8 else "failed")

    def test_validation_rejects_missing_reports_and_existing_outputs(self):
        runtime, output = fixture()
        with self.assertRaises(ValueError):
            self.module.validate_start(runtime, output, runtime / "x.zip")

    def test_cleanup_only_owned_child(self):
        class Child:
            def __init__(self): self.events = []
            def poll(self): return None
            def terminate(self): self.events.append("terminate")
            def wait(self, timeout=None): self.events.append("wait"); return 0
        child = Child()
        self.module.cleanup_owned(child)
        self.assertEqual(child.events, ["terminate", "wait"])

    def test_exclusive_runtime_lock_refuses_duplicate(self):
        from ppo.replicate_ppo import exclusive_lock
        runtime, output = fixture()
        with exclusive_lock(runtime / "supervisor.lock"), self.assertRaises(ValueError):
            self.module.supervise(runtime, output, runtime / "out.zip")

    def test_owned_child_is_reaped_after_parent_interruption(self):
        runtime, _ = fixture()
        class Child:
            pid = 1234
            def __init__(self): self.events = []
            def poll(self): return None
            def terminate(self): self.events.append("terminate")
            def wait(self, timeout=None):
                self.events.append("wait")
                if len(self.events) == 1:
                    raise KeyboardInterrupt()
                return 0
        child = Child()
        status = {}
        with patch.object(self.module.subprocess, "Popen", return_value=child):
            with self.assertRaises(KeyboardInterrupt):
                self.module.run_child(["fixture"], status, runtime=runtime, platform="cpu")
        self.assertEqual(child.events, ["wait", "terminate", "wait"])


if __name__ == "__main__":
    unittest.main()
