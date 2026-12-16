"""Bounded contract tests for matched-budget orchestration; never launch10M."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
from flax import serialization

from ppo import batch_experiment as batch
from ppo import checkpointed_ppo as checkpointed
from ppo import ppo_pacman as ppo


class BatchExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.control = self.root / "control"
        self.control.mkdir()
        self.control_config = dict(ppo.CONFIG_BASE, GAMMA=.99, ENT_COEF=.01,
            TOTAL_TIMESTEPS=10_000_000, NUM_ENVS=64, SEED=0, EVAL_SEED=1000,
            NUM_UPDATES=1220, MINIBATCH_SIZE=2048, ACTUAL_TIMESTEPS=9_994_240,
            UPDATES_PER_CHECKPOINT=122, CHECKPOINT_VERSION=1,
            SOURCE_SHA256={key: batch.digest(Path(ppo.RAIZ) / key) for key in checkpointed.SOURCE_FILES})
        (self.control / "config.json").write_text(json.dumps(self.control_config), encoding="utf-8")

    def test_exact_interactions_and_single_factor_derived_arithmetic(self):
        plan = batch.build_plan(self.control)
        cfg = plan["config"]
        self.assertEqual((cfg["TOTAL_TIMESTEPS"], cfg["ACTUAL_TIMESTEPS"]), (9_994_240, 9_994_240))
        self.assertEqual((cfg["NUM_ENVS"], cfg["NUM_STEPS"], cfg["MINIBATCH_SIZE"]), (8, 128, 256))
        self.assertEqual((cfg["NUM_UPDATES"], cfg["UPDATES_PER_CHECKPOINT"]), (9760, 976))
        self.assertEqual(cfg["NUM_UPDATES"] * cfg["UPDATE_EPOCHS"] * cfg["NUM_MINIBATCHES"], 156160)
        for key in ppo.CONFIG_BASE:
            if key not in ("NUM_ENVS", "TOTAL_TIMESTEPS"):
                self.assertEqual(cfg[key], self.control_config[key])
        self.assertEqual((cfg["SEED"], cfg["EVAL_SEED"], cfg["EVAL_EPISODES"]), (0, 1000, 64))

    def test_control_metadata_is_not_inherited_and_incompatible_control_is_rejected(self):
        self.control_config["UNRELATED_HISTORY"] = "ignore"
        config = batch.experiment_config(self.control_config)
        self.assertNotIn("UNRELATED_HISTORY", config)
        self.assertNotIn("SOURCE_SHA256", config)
        with self.assertRaises(ValueError):
            batch.experiment_config(dict(self.control_config, DEATH_PENALTY=10.))

    def test_fresh_interruption_retains_plan_and_resume_checks_source_and_control(self):
        experiment = self.root / "experiment"
        with mock.patch.object(batch, "export_reports"), mock.patch.object(
                checkpointed, "run_experiment", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                batch.run_comparison(experiment, control_dir=self.control)
        plan = batch.read_json(experiment / "plan.json")
        self.assertTrue((experiment / "sources/agentes/ppo/batch_experiment.py").exists())
        batch.verify_plan(experiment, plan)
        with self.assertRaises(FileExistsError):
            batch.run_comparison(experiment, control_dir=self.control)
        with mock.patch.object(batch, "export_reports"), mock.patch.object(
                checkpointed, "run_experiment", side_effect=KeyboardInterrupt) as run:
            with self.assertRaises(KeyboardInterrupt):
                batch.run_comparison(experiment, resume=True, control_dir=self.control)
            self.assertEqual(run.call_args.kwargs["updates_per_checkpoint"], 976)
        source = experiment / "sources/agentes/ppo/batch_experiment.py"
        source.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source copy changed"):
            batch.verify_plan(experiment, plan)
        source.write_bytes((Path(ppo.RAIZ) / "agentes/ppo/batch_experiment.py").read_bytes())
        (self.control / "unapproved.txt").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            batch.verify_plan(experiment, plan)

    def test_process_lock_prevents_duplicate_resume(self):
        experiment = self.root / "experiment"
        experiment.mkdir()
        with batch.exclusive_lock(experiment / "process.lock"):
            with self.assertRaisesRegex(ValueError, "proceso activo"):
                batch.run_comparison(experiment, resume=True, control_dir=self.control)

    def test_diagnostics_are_per_update_and_contiguous(self):
        run = self.root / "run"
        (run / "checkpoints").mkdir(parents=True)
        cfg = dict(NUM_ENVS=8, NUM_STEPS=128, UPDATE_EPOCHS=4,
                   NUM_MINIBATCHES=4, UPDATES_PER_CHECKPOINT=2)
        for update in (2, 4):
            metrics = {key: np.array([.1, .2]) for key in batch.DIAGNOSTICS}
            metrics["retorno"] = np.array([np.nan, 100.])
            checkpointed.atomic_write(run / f"checkpoints/checkpoint_{update:06d}.msgpack",
                serialization.msgpack_serialize(dict(config=cfg, updates=update, metrics=metrics)))
        rows = batch.diagnostic_rows(run, cfg)
        self.assertEqual([r["update"] for r in rows], [1, 2, 3, 4])
        self.assertEqual(rows[-1]["environment_steps"], 4096)
        self.assertEqual(rows[-1]["optimizer_steps"], 64)
        self.assertEqual(rows[0]["retorno"], "")

    def test_comparison_requires_identical_horizons_and_keeps_missing_metrics_missing(self):
        metrics = dict(partidas_evaluadas=64, partidas_nivel_2=0, tablero_completado_pct=80.,
            puntaje_medio=2000., puntaje_std=100., muertes_por_1000_pasos=8.,
            corte_sin_comer=0, corte_limite_entorno=0, corte_limite_evaluacion=0)
        old = dict(metrics, pasos_entorno=999424, actualizaciones=122)
        new = dict(metrics, pasos_entorno=999424, actualizaciones=976)
        rows = batch.comparison_rows([old], [new])
        self.assertEqual((rows[0]["control_updates"], rows[0]["batch8_updates"]), (122, 976))
        self.assertFalse(any("kl" in key for key in rows[0]))
        with self.assertRaises(ValueError):
            batch.comparison_rows([old], [dict(new, pasos_entorno=999425)])

    def test_nonfinite_policy_or_loss_diagnostics_are_rejected(self):
        run = self.root / "invalid"
        (run / "checkpoints").mkdir(parents=True)
        cfg = dict(NUM_ENVS=8, NUM_STEPS=128, UPDATE_EPOCHS=4,
                   NUM_MINIBATCHES=4, UPDATES_PER_CHECKPOINT=1)
        path = run / "checkpoints/checkpoint_000001.msgpack"
        for key, value in (("approx_kl", np.nan), ("clip_fraction", np.inf), ("perdida_valor", np.nan)):
            metrics = {name: np.array([.1]) for name in batch.DIAGNOSTICS}
            metrics["explained_variance"] = np.array([np.nan])
            metrics[key] = np.array([value])
            path.write_bytes(serialization.msgpack_serialize(dict(config=cfg, updates=1, metrics=metrics)))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "non-finite"):
                batch.diagnostic_rows(run, cfg)

    def test_real_tiny_resume_preserves_checkpoints_and_exports_diagnostics(self):
        config = dict(ppo.CONFIG_BASE, TOTAL_TIMESTEPS=8, NUM_ENVS=2, NUM_STEPS=2,
                      UPDATE_EPOCHS=1, NUM_MINIBATCHES=1, EVAL_EPISODES=2, EVAL_MAX_PASOS=4)
        run = self.root / "tiny"
        with mock.patch.object(checkpointed, "save_evaluation", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                checkpointed.run_experiment(run, config, updates_per_checkpoint=1)
        first = run / "checkpoints/checkpoint_000001.msgpack"
        original_hash = batch.digest(first)
        checkpointed.run_experiment(run, config, resume=True, updates_per_checkpoint=1)
        self.assertEqual(batch.digest(first), original_hash)
        cfg = batch.read_json(run / "config.json")
        rows = batch.diagnostic_rows(run, cfg)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(key in rows[-1] for key in batch.DIAGNOSTICS))


if __name__ == "__main__":
    unittest.main()
