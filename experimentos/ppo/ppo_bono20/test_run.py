"""Pruebas sin tocar las corridas ni el banco reservado."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.ppo_bono20 import run
from ppo import ppo_pacman


class BonusTest(unittest.TestCase):
    def test_bonus_once_after_scaling_only_on_clear(self):
        info = SimpleNamespace(reward=np.array([10., 10., 50., 0., 200.]),
                               died=np.array([0, 0, 0, 1, 0], bool),
                               level_cleared=np.array([0, 1, 1, 0, 0], bool))
        core, _ = run.modules()
        np.testing.assert_array_equal(core.training_reward(info, .1, 10., 1.), [1, 21, 25, -10, 20])
        np.testing.assert_array_equal(ppo_pacman.training_reward(info, .1, 10., 1.), [1, 1, 5, -10, 20])

    def test_start_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as d, patch.object(run, "OUT", Path(d)):
            old = Path(d) / "manifest.json"
            old.write_bytes(b"prior")
            with self.assertRaises(FileExistsError):
                run.main(["start"])
            self.assertEqual(old.read_bytes(), b"prior")
            self.assertEqual(list(Path(d).iterdir()), [old])

    def test_pairing_and_budget_are_fixed(self):
        self.assertEqual((run.PREFIX, run.STOP, run.BLOCK), (2928, 9760, 976))
        self.assertEqual(run.common.FINAL, ((100, 34), (200, 33), (300, 33)))
        summary = dict(partidas=100, banco=run.BANK, algoritmo="ppo", conjunto="final",
                       semilla_entrenamiento=2, version=1)
        run.verify_bank(summary, 2)
        for change in [dict(semilla_entrenamiento=1), dict(banco="other"), dict(partidas=99)]:
            with self.assertRaises(ValueError):
                run.verify_bank({**summary, **change}, 2)
