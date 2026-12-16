"""Fixed-seed replication contracts; never launch the full training budget."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from ppo import checkpointed_ppo as checkpointed
from ppo import ppo_pacman as ppo
from ppo import replicate_ppo as replicas


class ReplicatePPOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.baseline = self.root / "baseline"
        self.config, _, _ = checkpointed.prepare_runner(dict(ppo.CONFIG_BASE,
            TOTAL_TIMESTEPS=9_994_240, NUM_ENVS=8, ENT_COEF=.01, SEED=0, EVAL_SEED=1000), 976)
        self.create_baseline(self.config)

    def evaluation(self, config, completions=15, score=1000.):
        count = config["EVAL_EPISODES"]
        completions = min(completions, count)
        data = dict(puntaje=np.full(count, int(score)), nivel=np.array([2] * completions + [1] * (count-completions)),
            puntos_restantes=np.full(count, 10), muertes=np.full(count, 3), pasos=np.full(count, 300),
            terminada=np.ones(count, bool), corte_sin_comer=np.zeros(count, bool),
            corte_limite_entorno=np.zeros(count, bool), corte_limite_evaluacion=np.zeros(count, bool))
        row = dict(actualizaciones=config["NUM_UPDATES"], pasos_entorno=config["ACTUAL_TIMESTEPS"],
                   segundos_entrenamiento_acum=1., **checkpointed.summarize_evaluation(data))
        return dict(progreso=row, partidas={key: value.tolist() for key, value in data.items()})

    def create_baseline(self, config):
        run = self.baseline / "run"
        (run / "evaluations").mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (run / "params.msgpack").write_bytes(b"frozen-baseline-model")
        evaluation = replicas.final_evaluation(run, config)
        evaluation.write_text(json.dumps(self.evaluation(config)), encoding="utf-8")
        receipt = dict(model_sha256=replicas.digest(run / "params.msgpack"),
            final_evaluation_sha256=replicas.digest(evaluation), actual_interactions=config["ACTUAL_TIMESTEPS"],
            optimizer_steps=config["NUM_UPDATES"] * config["UPDATE_EPOCHS"] * config["NUM_MINIBATCHES"])
        (self.baseline / "complete.json").write_text(json.dumps(receipt), encoding="utf-8")

    def fake_workers(self, fail_seed=None):
        calls = []
        def launch(root, phase, seed=""):
            calls.append((phase, seed))
            plan = replicas.read_json(root / "plan.json")
            replicas.verify_plan(root, plan)
            if phase == "export":
                return
            if seed == fail_seed:
                raise subprocess.CalledProcessError(1, "CUDA failed")
            config = replicas.seed_config(plan, seed)
            run = replicas.seed_folder(root, seed)
            (run / "evaluations").mkdir(parents=True)
            replicas.write_json(run / "config.json", config)
            (run / "params.msgpack").write_bytes(f"independent-seed{seed}".encode())
            replicas.write_json(replicas.final_evaluation(run, config), self.evaluation(config))
            replicas.write_json(run / "complete.json", replicas.completion_receipt(run, config))
        return launch, calls

    def test_only_training_seed_changes_and_baseline_is_never_mutated(self):
        plan = replicas.build_plan(self.baseline)
        self.assertEqual(plan["seeds"], [1, 2])
        for seed in (1, 2):
            config = replicas.seed_config(plan, seed)
            self.assertEqual([key for key in config if config[key] != self.config[key]], ["SEED"])
            self.assertEqual((config["SEED"], config["EVAL_SEED"], config["NUM_UPDATES"], config["MINIBATCH_SIZE"]),
                             (seed, 1000, 9760, 256))
            self.assertEqual(config["SOURCE_SHA256"], self.config["SOURCE_SHA256"])
        for seed in (0, 3, True, 1.0, "1"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                replicas.seed_config(plan, seed)
        self.assertEqual(plan["baseline_sha256"], {
            name: replicas.digest(self.baseline / name) for name in plan["baseline_sha256"]})

    def test_parent_and_plan_creation_import_no_jax_numpy_or_flax(self):
        code = ("import sys; from ppo import replicate_ppo as r; r.build_plan(sys.argv[1]); "
                "assert not any(n.split('.')[0] in {'jax','numpy','flax','matplotlib'} for n in sys.modules)")
        subprocess.run([sys.executable, "-c", code, str(self.baseline)], cwd=replicas.ROOT, check=True)

    def test_workers_are_sequential_and_completed_training_is_not_repeated(self):
        launch, calls = self.fake_workers()
        experiment = self.root / "experiment"
        before = replicas.build_plan(self.baseline)["baseline_sha256"]
        with mock.patch.object(replicas, "launch_worker", side_effect=launch):
            status = replicas.run_replicates(experiment, baseline_dir=self.baseline)
            self.assertEqual(calls, [("train", 1), ("export", ""), ("train", 2), ("export", "")])
            self.assertEqual(status["phase"], "completed")
            plan_bytes = (experiment / "plan.json").read_bytes()
            replicas.run_replicates(experiment, resume=True, baseline_dir=self.baseline)
            self.assertEqual([call for call in calls if call[0] == "train"], [("train", 1), ("train", 2)])
            self.assertEqual((experiment / "plan.json").read_bytes(), plan_bytes)
        self.assertEqual(replicas.build_plan(self.baseline)["baseline_sha256"], before)
        with self.assertRaises(FileExistsError):
            replicas.run_replicates(experiment, baseline_dir=self.baseline)

    def test_cuda_failure_is_not_retried_and_seed2_does_not_start(self):
        launch, calls = self.fake_workers(fail_seed=1)
        experiment = self.root / "failure"
        with mock.patch.object(replicas, "launch_worker", side_effect=launch):
            with self.assertRaises(subprocess.CalledProcessError):
                replicas.run_replicates(experiment, baseline_dir=self.baseline)
        self.assertEqual(calls, [("train", 1), ("export", "")])
        self.assertEqual(replicas.read_json(experiment / "status.json")["phase"], "failed")

    def test_resume_refuses_source_snapshot_baseline_model_and_config_drift(self):
        launch, _ = self.fake_workers()
        experiment = self.root / "drift"
        with mock.patch.object(replicas, "launch_worker", side_effect=launch):
            replicas.run_replicates(experiment, baseline_dir=self.baseline)
        plan = replicas.read_json(experiment / "plan.json")
        source = experiment / "sources/agentes/ppo/replicate_ppo.py"
        original = source.read_bytes()
        source.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "source copy changed"):
            replicas.verify_plan(experiment, plan)
        source.write_bytes(original)
        model = self.baseline / "run/params.msgpack"
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "receipt changed"):
            replicas.verify_plan(experiment, plan)
        model.write_bytes(b"frozen-baseline-model")
        config = self.baseline / "run/config.json"
        config.write_text(json.dumps(dict(self.config, EVAL_SEED=2000)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "approved batch8"):
            replicas.verify_plan(experiment, plan)

    def test_launch_uses_fresh_process_and_cpu_export_and_os_lock_blocks_duplicates(self):
        with mock.patch.object(subprocess, "run") as run:
            replicas.launch_worker(self.root, "train", 1)
            replicas.launch_worker(self.root, "train", 2)
            replicas.launch_worker(self.root, "export")
        self.assertEqual(run.call_count, 3)
        self.assertEqual(run.call_args.kwargs["env"]["JAX_PLATFORMS"], "cpu")
        self.assertTrue(run.call_args.kwargs["check"])
        with replicas.exclusive_lock(self.root / "lock"):
            with self.assertRaisesRegex(ValueError, "duplicate work"):
                with replicas.exclusive_lock(self.root / "lock"):
                    self.fail("Duplicate lock accepted")

    def test_aggregate_uses_training_seed_units_and_labels_partial_results(self):
        models = [dict(training_seed=seed, summary=dict(puntaje_medio=score, partidas_nivel_2=clears,
                    partidas_evaluadas=64), games={}) for seed, score, clears in ((0,100.,0),(1,200.,32),(2,300.,64))]
        report = replicas.aggregate_models(models)
        self.assertFalse(report["partial"])
        self.assertEqual(report["independent_training_models"], 3)
        self.assertEqual(report["score_mean"], 200.)
        self.assertEqual(report["score_sample_sd"], 100.)
        self.assertEqual(report["level2_rate_mean"], .5)
        self.assertEqual(report["level2_rate_sample_sd"], .5)
        partial = replicas.aggregate_models(models[:1])
        self.assertTrue(partial["partial"])
        self.assertIsNone(partial["score_sample_sd"])

    def test_real_tiny_worker_resume_preserves_first_checkpoint_and_training_seed(self):
        tiny = dict(ppo.CONFIG_BASE, TOTAL_TIMESTEPS=8, NUM_ENVS=2, NUM_STEPS=2,
                    UPDATE_EPOCHS=1, NUM_MINIBATCHES=1, ENT_COEF=.01,
                    EVAL_EPISODES=2, EVAL_MAX_PASOS=4, SEED=0, EVAL_SEED=1000)
        config, _, _ = checkpointed.prepare_runner(tiny, 1)
        self.baseline = self.root / "tiny_baseline"
        self.create_baseline(config)
        protocol = {key: config[key] for key in replicas.PROTOCOL}
        experiment = self.root / "tiny"
        with mock.patch.object(replicas, "PROTOCOL", protocol):
            def train_only(root, phase, seed=""):
                if phase == "train":
                    replicas.run_worker(root, phase, str(seed))
            with mock.patch.object(replicas, "launch_worker", side_effect=train_only):
                with mock.patch.object(checkpointed, "save_evaluation", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        replicas.run_replicates(experiment, baseline_dir=self.baseline)
            first = experiment / "seeds/seed1/checkpoints/checkpoint_000001.msgpack"
            before = replicas.digest(first)
            replicas.run_worker(experiment, "train", "1")
            self.assertEqual(replicas.digest(first), before)
            self.assertEqual(replicas.read_json(experiment / "seeds/seed1/config.json")["SEED"], 1)
            plan = replicas.read_json(experiment / "plan.json")
            self.assertTrue(replicas.completed_seed(experiment, plan, 1))
            with mock.patch.object(checkpointed, "run_experiment", side_effect=AssertionError("Training repeated")):
                replicas.run_worker(experiment, "train", "1")

    def test_cpu_export_retains_all_games_and_never_changes_raw_results(self):
        launch, _ = self.fake_workers()
        experiment = self.root / "reports"
        with mock.patch.object(replicas, "launch_worker", side_effect=launch):
            replicas.run_replicates(experiment, baseline_dir=self.baseline)
        plan = replicas.read_json(experiment / "plan.json")
        original = {seed: replicas.digest(replicas.final_evaluation(replicas.seed_folder(experiment, seed),
                    replicas.seed_config(plan, seed))) for seed in (1, 2)}
        report = replicas.export_reports(experiment)
        self.assertFalse(report["partial"])
        self.assertEqual(len(report["models"]), 3)
        self.assertTrue((experiment / "aggregate.png").is_file())
        self.assertTrue((experiment / "aggregate.csv").is_file())
        for model in report["models"]:
            self.assertEqual(len(model["games"]["puntaje"]), 64)
        for seed in (1, 2):
            self.assertEqual(replicas.digest(replicas.final_evaluation(replicas.seed_folder(experiment, seed),
                             replicas.seed_config(plan, seed))), original[seed])


if __name__ == "__main__":
    unittest.main()
