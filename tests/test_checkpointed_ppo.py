import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np

from ppo import checkpointed_ppo as checkpointed
from ppo import ppo_pacman as ppo


class CheckpointedPPOTests(unittest.TestCase):
    def test_approved_budget_uses_ten_equal_blocks_and_global_schedule(self):
        config, _, _ = checkpointed.prepare_runner(
            checkpointed.EXPERIMENT_CONFIG, checkpointed.UPDATES_PER_CHECKPOINT)
        self.assertEqual(config["TOTAL_TIMESTEPS"], 10_000_000)
        self.assertEqual(config["ACTUAL_TIMESTEPS"], 9_994_240)
        self.assertEqual(config["NUM_UPDATES"], 1220)
        self.assertEqual(config["UPDATES_PER_CHECKPOINT"], 122)
        self.assertEqual(config["DEATH_PENALTY"], 10.0)
        self.assertEqual(config["GHOST_REWARD_SCALE"], 1.0)
        self.assertEqual(config["SEED"], 0)
        self.assertEqual(config["EVAL_SEED"], 1000)
        self.assertEqual(config["EVAL_EPISODES"], 64)
        self.assertEqual(config["EVAL_MAX_PASOS"], 10_000)
        self.assertTrue(config["ANNEAL_LR"])

    def test_cli_passes_ghost_multiplier_for_resume(self):
        argv = ["checkpointed_ppo", "--run-dir", "existing-run", "--ghost-reward-scale", "0.25", "--resume"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(checkpointed, "run_experiment") as run:
            checkpointed.main()
        args, kwargs = run.call_args
        self.assertEqual(args[0], Path("existing-run"))
        self.assertEqual(args[1]["GHOST_REWARD_SCALE"], 0.25)
        self.assertEqual(args[1]["DEATH_PENALTY"], 10.0)
        self.assertTrue(kwargs["resume"])

    def test_configurable_seeds_are_preserved_and_invalid_keys_are_rejected(self):
        config, _, _ = checkpointed.prepare_runner(
            dict(checkpointed.EXPERIMENT_CONFIG, SEED=2, EVAL_SEED=2000), 122)
        self.assertEqual((config["SEED"], config["EVAL_SEED"]), (2, 2000))
        for name in ("SEED", "EVAL_SEED"):
            for value in (-1, 2**32, 1.5, "1", True, None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    checkpointed.prepare_runner(dict(checkpointed.EXPERIMENT_CONFIG, **{name: value}), 122)
        config, _, _ = checkpointed.prepare_runner(dict(checkpointed.EXPERIMENT_CONFIG, SEED=2**32-1), 122)
        self.assertEqual(config["SEED"], 2**32-1)

    def test_evaluation_metrics_use_all_games_and_first_board_completion(self):
        pellets = ppo.env.TOTAL_PELLETS
        data = {"puntaje": np.array([100, 200, 300]), "nivel": np.array([1, 2, 1]),
                "puntos_restantes": np.array([pellets, pellets, pellets // 2]),
                "muertes": np.array([3, 1, 0]), "pasos": np.array([100, 400, 500]),
                "terminada": np.array([True, False, False]),
                "corte_sin_comer": np.array([False, True, False]),
                "corte_limite_entorno": np.array([False, False, False]),
                "corte_limite_evaluacion": np.array([False, False, True])}
        summary = checkpointed.summarize_evaluation(data)
        self.assertEqual(summary["partidas_evaluadas"], 3)
        self.assertEqual(summary["puntaje_medio"], 200.0)
        self.assertEqual(summary["tablero_completado_pct"], 50.0)
        self.assertEqual(summary["partidas_nivel_2"], 1)
        self.assertEqual(summary["muertes_por_1000_pasos"], 4.0)
        self.assertEqual(summary["corte_limite_evaluacion"], 1)

    def test_real_resume_recovers_pending_evaluation_and_matches_uninterrupted_training(self):
        config = dict(ppo.CONFIG_BASE, TOTAL_TIMESTEPS=8, NUM_ENVS=2, NUM_STEPS=2,
                      UPDATE_EPOCHS=1, NUM_MINIBATCHES=1, DEATH_PENALTY=10.0,
                      GHOST_REWARD_SCALE=0.25,
                      SEED=2, EVAL_SEED=2000,
                      EVAL_EPISODES=2, EVAL_MAX_PASOS=4)
        prepared, initialize, advance = checkpointed.prepare_runner(config, updates_per_checkpoint=1)
        template = jax.jit(initialize)(jax.random.PRNGKey(2))
        expected, _ = jax.jit(lambda state: advance(state, 2))(template)

        with tempfile.TemporaryDirectory() as root:
            run_dir = Path(root) / "run"
            with mock.patch.object(checkpointed, "save_evaluation", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    checkpointed.run_experiment(run_dir, config, updates_per_checkpoint=1)
            first = run_dir / "checkpoints" / "checkpoint_000001.msgpack"
            last = run_dir / "checkpoints" / "checkpoint_000002.msgpack"
            first_evaluation = run_dir / "evaluations" / "eval_000001.json"
            first_hash = hashlib.sha256(first.read_bytes()).hexdigest()
            self.assertFalse(first_evaluation.exists())
            self.assertFalse(last.exists())
            self.assertFalse((run_dir / "params.msgpack").exists())
            saved_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_config["GHOST_REWARD_SCALE"], 0.25)
            self.assertEqual((saved_config["SEED"], saved_config["EVAL_SEED"]), (2, 2000))

            with self.assertRaisesRegex(ValueError, "código cambiaron"):
                checkpointed.run_experiment(run_dir, dict(config, DEATH_PENALTY=9.0),
                                            resume=True, updates_per_checkpoint=1)
            with self.assertRaisesRegex(ValueError, "código cambiaron"):
                checkpointed.run_experiment(run_dir, dict(config, GHOST_REWARD_SCALE=1.0),
                                            resume=True, updates_per_checkpoint=1)
            for name in ("SEED", "EVAL_SEED"):
                with self.assertRaisesRegex(ValueError, "código cambiaron"):
                    checkpointed.run_experiment(run_dir, dict(config, **{name: 3}),
                                                resume=True, updates_per_checkpoint=1)
            with mock.patch.object(checkpointed, "SOURCE_FILES", checkpointed.SOURCE_FILES[:-1]):
                with self.assertRaisesRegex(ValueError, "código cambiaron"):
                    checkpointed.run_experiment(run_dir, config, resume=True, updates_per_checkpoint=1)

            checkpointed.run_experiment(run_dir, config, resume=True, updates_per_checkpoint=1)
            self.assertEqual(hashlib.sha256(first.read_bytes()).hexdigest(), first_hash)
            restored, _ = checkpointed.load_checkpoint(last, template, prepared, updates=2)
            self.assertEqual(int(restored[0].step), 2)
            self.assertEqual(jax.tree.structure(restored), jax.tree.structure(expected))
            for actual, reference in zip(jax.tree.leaves(restored), jax.tree.leaves(expected)):
                np.testing.assert_array_equal(actual, reference)

            with (run_dir / "progress.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(row["pasos_entorno"]) for row in rows], [4, 8])
            self.assertEqual([int(row["partidas_evaluadas"]) for row in rows], [2, 2])
            self.assertEqual(len(json.loads(first_evaluation.read_text(encoding="utf-8"))["partidas"]["puntaje"]), 2)
            self.assertTrue((run_dir / "params.msgpack").is_file())

            with self.assertRaises(FileExistsError):
                checkpointed.run_experiment(run_dir, config, updates_per_checkpoint=1)
            progress_before = (run_dir / "progress.csv").read_bytes()
            with mock.patch.object(checkpointed, "save_evaluation", side_effect=AssertionError("Already evaluated")):
                checkpointed.run_experiment(run_dir, config, resume=True, updates_per_checkpoint=1)
            self.assertEqual((run_dir / "progress.csv").read_bytes(), progress_before)


if __name__ == "__main__":
    unittest.main()
