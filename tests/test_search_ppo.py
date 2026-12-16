import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from ppo import checkpointed_ppo as checkpointed
from ppo import ppo_pacman as ppo
from ppo import search_ppo as search

import jax


class SearchPPOTests(unittest.TestCase):
    def summary(self, config, count, coverage=90.0, score=1000.0):
        return {"actualizaciones": config["NUM_UPDATES"], "pasos_entorno": config["ACTUAL_TIMESTEPS"],
                "partidas_evaluadas": config["EVAL_EPISODES"], "partidas_nivel_2": count,
                "tablero_completado_pct": coverage, "puntaje_medio": score}

    def fake_worker(self, tuning, holdouts=None, *, fail_after_training=None):
        calls = []

        def worker(root, trial_id, phase):
            calls.append((trial_id, phase))
            plan = search.load_plan(root)
            selected_id = search.read_json(root / "status.json")["selected_trial"]
            selected = search.trial_for(plan, selected_id) if selected_id else None
            trial = search.trial_for(plan, trial_id, selected)
            folder = root / "trials" / trial_id
            config = trial["config"]
            if phase == "train":
                folder.mkdir()
                (folder / "evaluations").mkdir()
                checkpointed.atomic_write(folder / "config.json", checkpointed.json_bytes(config))
                checkpointed.atomic_write(folder / "params.msgpack", trial_id.encode())
                row = self.summary(config, tuning.get(trial_id, 52))
                evaluation = search.evaluation_path(folder, config)
                checkpointed.atomic_write(evaluation, checkpointed.json_bytes({"progreso": row}))
                checkpointed.atomic_write(folder / "complete.json", checkpointed.json_bytes({
                    "model_sha256": search.digest(folder / "params.msgpack"),
                    "evaluation_sha256": search.digest(evaluation), "tuning": row}))
                if trial_id == fail_after_training:
                    raise KeyboardInterrupt
            else:
                row = self.summary(config, (holdouts or {}).get(trial_id, 52))
                checkpointed.atomic_write(folder / "holdout.json", checkpointed.json_bytes({
                    "eval_seed": plan["holdout_seed"], "model_sha256": search.digest(folder / "params.msgpack"),
                    "progreso": row, "partidas": {}}))
        return worker, calls

    def test_declared_plan_preserves_original_reward_and_fixed_budgets(self):
        plan = search.build_plan()
        self.assertEqual([(t["config"]["GAMMA"], t["config"]["ENT_COEF"]) for t in plan["screening"]],
                         [(0.999, 0.01), (0.99, 0.01), (0.99, 0.05), (0.999, 0.05)])
        self.assertEqual(plan["max_training_runs"], 6)
        self.assertEqual(plan["required_completions"], 52)
        self.assertEqual(plan["holdout_seed"], 2000)
        self.assertEqual(plan["confirmation_seeds"], [1, 2])
        for trial in plan["screening"]:
            config = trial["config"]
            self.assertEqual((config["REWARD_SCALE"], config["DEATH_PENALTY"], config["GHOST_REWARD_SCALE"]),
                             (0.1, 0.0, 1.0))
            self.assertEqual((config["SEED"], config["EVAL_SEED"], config["EVAL_EPISODES"], config["EVAL_MAX_PASOS"]),
                             (0, 1000, 64, 10_000))
            self.assertEqual((config["TOTAL_TIMESTEPS"], config["ACTUAL_TIMESTEPS"],
                              config["NUM_UPDATES"], config["UPDATES_PER_CHECKPOINT"]),
                             (10_000_000, 9_994_240, 1220, 122))
            expected = dict(ppo.CONFIG_BASE, TOTAL_TIMESTEPS=10_000_000,
                            GAMMA=config["GAMMA"], ENT_COEF=config["ENT_COEF"])
            for key, value in expected.items():
                self.assertEqual(config[key], value)

    def test_selection_prioritizes_completion_then_coverage_then_score_and_order(self):
        plan = search.build_plan()
        results = {t["id"]: {"tuning": self.summary(t["config"], 52)} for t in plan["screening"]}
        self.assertEqual(search.select_trial(plan, results)["id"], "screen_01")
        results["screen_02"]["tuning"]["puntaje_medio"] = 2000
        self.assertEqual(search.select_trial(plan, results)["id"], "screen_02")
        results["screen_03"]["tuning"]["tablero_completado_pct"] = 99
        self.assertEqual(search.select_trial(plan, results)["id"], "screen_03")
        results["screen_04"]["tuning"]["partidas_nivel_2"] = 53
        self.assertEqual(search.select_trial(plan, results)["id"], "screen_04")

    def test_failed_screening_never_touches_holdout_and_completed_search_is_not_repeated(self):
        worker, calls = self.fake_worker({f"screen_{i:02d}": 51 for i in range(1, 5)})
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "launch_worker", side_effect=worker):
            root = Path(temp) / "search"
            status = search.run_search(root)
            self.assertEqual(status["phase"], "criterion_not_met")
            self.assertEqual(status["reason"], "selected_tuning_below_threshold_holdout_untouched")
            self.assertFalse(status["observed_operational_criterion_met"])
            self.assertEqual(len(calls), 4)
            self.assertTrue(all(phase == "train" for _, phase in calls))
            plan_bytes = (root / "plan.json").read_bytes()
            self.assertEqual(search.run_search(root, resume=True), status)
            self.assertEqual(len(calls), 4)
            self.assertEqual((root / "plan.json").read_bytes(), plan_bytes)
            for name, sha in search.read_json(root / "plan.json")["source_sha256"].items():
                self.assertEqual(search.digest(root / "sources" / name), sha)
            with self.assertRaises(FileExistsError):
                search.run_search(root)

    def test_failed_selected_holdout_does_not_train_confirmations(self):
        worker, calls = self.fake_worker({"screen_01": 52}, {"screen_01": 51})
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "launch_worker", side_effect=worker):
            status = search.run_search(Path(temp) / "search")
        self.assertEqual(status["phase"], "criterion_not_met")
        self.assertEqual(calls[-1], ("screen_01", "holdout"))
        self.assertEqual(len(calls), 5)

    def test_confirmations_are_conditional_per_model_and_never_expand_beyond_six_runs(self):
        worker, calls = self.fake_worker({"screen_01": 52}, {"confirm_seed2": 51})
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "launch_worker", side_effect=worker):
            root = Path(temp) / "search"
            status = search.run_search(root)
            self.assertEqual(status["phase"], "criterion_not_met")
            self.assertFalse(status["observed_operational_criterion_met"])
            self.assertEqual([name for name, phase in calls if phase == "train"],
                             ["screen_01", "screen_02", "screen_03", "screen_04", "confirm_seed1", "confirm_seed2"])
            self.assertEqual([name for name, phase in calls if phase == "holdout"],
                             ["screen_01", "confirm_seed1", "confirm_seed2"])
            for seed in (1, 2):
                config = search.read_json(root / "trials" / f"confirm_seed{seed}" / "config.json")
                selected = search.read_json(root / "trials/screen_01/config.json")
                self.assertEqual(config, dict(selected, SEED=seed))
            count = len(calls)
            self.assertEqual(search.run_search(root, resume=True), status)
            self.assertEqual(len(calls), count)

    def test_three_passing_models_satisfy_only_the_observed_preliminary_criterion(self):
        worker, _ = self.fake_worker({"screen_01": 52})
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "launch_worker", side_effect=worker):
            status = search.run_search(Path(temp) / "search")
        self.assertEqual(status["phase"], "completed")
        self.assertTrue(status["observed_operational_criterion_met"])
        self.assertIn("preliminar", status["criterion"])

    def test_interruption_after_completed_trial_does_not_repeat_its_budget(self):
        worker, calls = self.fake_worker({f"screen_{i:02d}": 0 for i in range(1, 5)},
                                         fail_after_training="screen_01")
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "launch_worker", side_effect=worker):
            root = Path(temp) / "search"
            with self.assertRaises(KeyboardInterrupt):
                search.run_search(root)
            self.assertEqual(search.read_json(root / "status.json")["phase"], "interrupted")
            search.run_search(root, resume=True)
            self.assertEqual(calls.count(("screen_01", "train")), 1)
            self.assertEqual(len(calls), 4)

    def test_resume_rejects_modified_plan_sources_or_completed_models(self):
        worker, _ = self.fake_worker({f"screen_{i:02d}": 0 for i in range(1, 5)})
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "launch_worker", side_effect=worker):
            root = Path(temp) / "search"
            search.run_search(root)
            plan = search.read_json(root / "plan.json")
            changed = dict(plan, required_completions=1)
            (root / "plan.json").write_bytes(checkpointed.json_bytes(changed))
            with self.assertRaisesRegex(ValueError, "código cambiaron"):
                search.run_search(root, resume=True)
            (root / "plan.json").write_bytes(checkpointed.json_bytes(plan))
            snapshot = root / "sources/agentes/ppo/search_ppo.py"
            original = snapshot.read_bytes()
            snapshot.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "copia de las fuentes"):
                search.run_search(root, resume=True)
            snapshot.write_bytes(original)
            (root / "trials/screen_01/params.msgpack").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "ensayo completado"):
                search.run_search(root, resume=True)

    def test_launcher_uses_fresh_python_process_and_os_locks_prevent_duplicate_work(self):
        with mock.patch.object(subprocess, "run") as run:
            search.launch_worker(Path("test-root"), "screen_01", "train")
        args, kwargs = run.call_args
        self.assertEqual(args[0][-3:], ["test-root", "screen_01", "train"])
        self.assertTrue(kwargs["check"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lock"
            with search.exclusive_lock(path):
                with self.assertRaisesRegex(ValueError, "proceso activo"):
                    with search.exclusive_lock(path):
                        self.fail("An active worker cannot be duplicated")
            with search.exclusive_lock(path):
                pass

    def test_parent_does_not_initialize_training_or_evaluation_devices(self):
        worker, _ = self.fake_worker({"screen_01": 52})
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "launch_worker", side_effect=worker):
            with mock.patch.object(jax.random, "PRNGKey", side_effect=AssertionError("Parent initialized JAX")):
                status = search.run_search(Path(temp) / "search")
        self.assertEqual(status["phase"], "completed")

    def test_worker_refuses_holdout_for_selected_candidate_that_failed_tuning(self):
        worker, _ = self.fake_worker({f"screen_{i:02d}": 0 for i in range(1, 5)})
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "launch_worker", side_effect=worker):
            root = Path(temp) / "search"
            search.run_search(root)
            with mock.patch.object(ppo, "evaluar_detallado", side_effect=AssertionError("Holdout touched")):
                with self.assertRaisesRegex(ValueError, "holdout se reserva"):
                    search.run_worker(root, "screen_01", "holdout")

    def test_real_worker_resumes_committed_checkpoint_and_writes_completion_once(self):
        tiny = dict(search.SEARCH_CONFIG, TOTAL_TIMESTEPS=8, NUM_ENVS=2, NUM_STEPS=2,
                    UPDATE_EPOCHS=1, NUM_MINIBATCHES=1, EVAL_MAX_PASOS=4)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(search, "SEARCH_CONFIG", tiny):
            with mock.patch.object(search, "UPDATES_PER_CHECKPOINT", 1):
                root = Path(temp) / "search"
                with mock.patch.object(search, "launch_worker", side_effect=search.run_worker):
                    with mock.patch.object(checkpointed, "save_evaluation", side_effect=KeyboardInterrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            search.run_search(root)
                folder = root / "trials/screen_01"
                first = folder / "checkpoints/checkpoint_000001.msgpack"
                first_hash = search.digest(first)
                self.assertFalse((folder / "complete.json").exists())
                search.run_worker(root, "screen_01", "train")
                trial = search.load_plan(root)["screening"][0]
                result = search.completed_trial(root, trial)
                self.assertEqual(result["tuning"]["partidas_evaluadas"], 64)
                self.assertEqual(result["tuning"]["pasos_entorno"], 8)
                self.assertEqual(search.digest(first), first_hash)
                receipt = (folder / "complete.json").read_bytes()
                with mock.patch.object(checkpointed, "run_experiment", side_effect=AssertionError("Budget repeated")):
                    search.run_worker(root, "screen_01", "train")
                self.assertEqual((folder / "complete.json").read_bytes(), receipt)


if __name__ == "__main__":
    unittest.main()
