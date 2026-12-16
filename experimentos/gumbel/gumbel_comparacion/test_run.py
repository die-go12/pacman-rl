"""Comprobaciones sin ejecutar entrenamientos ni partidas."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.gumbel_comparacion import run


class Preparacion(unittest.TestCase):
    def test_default_is_check_only(self):
        with patch.object(run, "check") as check, patch.object(run, "launch") as launch, \
                patch.object(run, "evaluate") as evaluate:
            run.main([])
            check.assert_called_once()
            launch.assert_not_called()
            evaluate.assert_not_called()

    def test_fixed_budget_and_separate_pilot(self):
        self.assertEqual(run.STEPS, 16_384)
        self.assertEqual(run.MILESTONES, (305, 610, 915, 1220))
        self.assertEqual(run.plan(None), (run.OUT / "piloto", 0, 20))
        for seed in (0, 1, 2):
            path, actual, count = run.plan(seed)
            self.assertNotEqual(path, run.plan(None)[0])
            self.assertEqual((actual, count * run.STEPS), (seed, 19_988_480))

    def test_train_and_final_require_real_seed(self):
        for mode in ("train", "final"):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                run.main([mode])
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            run.main(["pilot", "--seed", "0"])

    def test_existing_directory_is_untouched(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)):
            folder = run.plan(None)[0]
            folder.mkdir()
            marker = folder / "prior"
            marker.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                run.launch(None)
            self.assertEqual(list(folder.iterdir()), [marker])
            self.assertEqual(marker.read_bytes(), b"keep")

    def test_noise_off_only_at_evaluation(self):
        from dataclasses import make_dataclass

        cfg = make_dataclass("Config", ["num_simulations", "gumbel_scale"])(16, 1.0)
        self.assertEqual(run.eval_config(cfg).gumbel_scale, 0.0)
        self.assertEqual(run.eval_config(cfg).num_simulations, 16)
        self.assertEqual(cfg.gumbel_scale, 1.0)

    def test_incomplete_weights_rejected(self):
        for iteration, steps in [(20, 327680), (1220, 19988479), (37834, 619872256)]:
            with self.assertRaises(ValueError):
                run.verify_budget(iteration, steps, 1220)

    def test_common_evaluator_receives_frozen_policy(self):
        api = SimpleNamespace(common=Mock())
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)), \
                patch.object(run, "load_policy", return_value="policy"), \
                patch.object(run, "runtime", return_value=api), patch("builtins.print"):
            with self.assertRaises(ValueError):
                run.evaluate(None, True)
            api.common.evaluar.assert_not_called()
            run.evaluate(2, True)
            api.common.evaluar.assert_called_once_with(
                "policy", algoritmo="gumbel", semilla_entrenamiento=2,
                salida=run.plan(2)[0] / "evaluacion_final", final=True, lote=5, video=False)
            run.evaluate(None, False)
            self.assertFalse(api.common.evaluar.call_args.kwargs["final"])
