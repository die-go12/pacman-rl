"""Bounded orchestration fixtures; no production training or reserved inference."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = "experiments.popart20m_5704d8cb"
RUNTIME = Path("/mnt/c/Temp/pacman-rl-popart20m-20261115-192324-5704d8cb")
SCRATCH = Path(tempfile.mkdtemp(prefix="popart-t2-tests-"))
print(f"RETAINED_SCRATCH={SCRATCH}", flush=True)


def fixture():
    from ppo.replicate_ppo import write_json, digest
    folder = Path(tempfile.mkdtemp(prefix="case-", dir=SCRATCH))
    runtime, output = folder / "runtime", folder / "experiment"
    runtime.mkdir()
    protocol = json.loads((RUNTIME / "root_protocol.json").read_text())
    for seed in range(3):
        control = folder / f"control{seed}"
        (control / "evaluations").mkdir(parents=True)
        cfg = dict(protocol["original28configuration_values"], SEED=seed)
        write_json(control / "config.json", cfg)
        (control / "params.msgpack").write_bytes(b"fixture-model" + bytes([seed]))
        for updates in range(976, 19521, 976):
            write_json(control / "evaluations" / f"eval_{updates:06d}.json", evaluation(cfg, updates))
        final = control / "evaluations/eval_019520.json"
        write_json(control / "complete.json", dict(model_sha256=digest(control / "params.msgpack"),
            final_evaluation_sha256=digest(final), actual_interactions=19988480,
            optimizer_steps=312320, updates=19520, seed=seed))
        protocol["controls"][str(seed)] = dict(folder=str(control),
            config_sha256=digest(control / "config.json"), model_sha256=digest(control / "params.msgpack"),
            final_evaluation_sha256=digest(final), complete_sha256=digest(control / "complete.json"))
    immutable = folder / "immutable.txt"
    immutable.write_text("preserve this fixture")
    write_json(runtime / "protected_files.json", {str(immutable): digest(immutable)})
    write_json(runtime / "root_protocol.json", protocol)
    write_json(runtime / "paths.json", dict(experiment=str(output)))
    write_json(runtime / "holdout_seed_audit.json", dict(matches=[], policy_outcomes_evaluated=False))
    return runtime, output


def evaluation(cfg, updates):
    data = {"puntaje": [100] * 64, "nivel": [1] * 64, "pasos": [100] * 64,
            "vidas_restantes": [0] * 64, "puntos_restantes": [240] * 64, "muertes": [3] * 64,
            "terminada": [True] * 64, "corte_sin_comer": [False] * 64,
            "corte_limite_entorno": [False] * 64, "corte_limite_evaluacion": [False] * 64}
    return dict(partidas=data, progreso=dict(actualizaciones=updates,
        pasos_entorno=updates * 1024, partidas_evaluadas=64, puntaje_medio=100.,
        partidas_nivel_2=0, nivel_maximo=1, segundos_entrenamiento_acum=0.))


def complete_candidates(module, runtime, output):
    """Tiny serialized scalars with full budget metadata, not trained policies."""
    import numpy as np
    from flax import serialization
    from ppo.replicate_ppo import write_json, digest
    plan = module.load_plan(runtime, output)
    for seed in range(3):
        cfg = module.seed_config(plan, seed)
        folder = output / "seeds" / f"seed{seed}"
        (folder / "checkpoints").mkdir(parents=True)
        (folder / "evaluations").mkdir()
        write_json(folder / "config.json", cfg)
        checkpoints, evaluations = {}, {}
        for updates in range(976, 19521, 976):
            state = dict(step=updates * 16, params={"params": {"Dense_3": dict(
                kernel=np.ones((2, 1), np.float32), bias=np.zeros(1, np.float32))}},
                opt_state={"mu": np.zeros(1, np.float32)}, popart_mu=.1, popart_nu=4.01,
                popart_sigma=2., popart_updates=updates)
            metrics = {key: np.ones(976, np.float32) for key in ("perdida_actor", "perdida_valor",
                "entropia", "approx_kl", "clip_fraction", "explained_variance", "popart_mu",
                "popart_nu", "popart_sigma", "popart_updates", "raw_equivalent_value_loss",
                "normalized_value_clip_epsilon", "total_grad_norm", "global_clip_factor")}
            metrics["explained_variance"][0] = np.nan
            cp = folder / "checkpoints" / f"checkpoint_{updates:06d}.msgpack"
            cp.write_bytes(serialization.msgpack_serialize(dict(config=cfg, updates=updates,
                runner={"0": state}, training_seconds=0., metrics=metrics)))
            checkpoints[cp.name] = digest(cp)
            ev = folder / "evaluations" / f"eval_{updates:06d}.json"
            write_json(ev, evaluation(cfg, updates))
            evaluations[ev.name] = digest(ev)
        (folder / "params.msgpack").write_bytes(b"fixture-new-model" + bytes([seed]))
        write_json(folder / "complete.json", dict(seed=seed, actual_interactions=19988480,
            updates=19520, optimizer_steps=312320, fresh_initialization=True,
            plan_sha256=digest(output / "plan.json"), checkpoint_sha256=checkpoints,
            evaluation_sha256=evaluations, model_sha256=digest(folder / "params.msgpack")))
    module.export(runtime, output)
    return plan


def complete_holdout(module, runtime, output):
    from ppo.replicate_ppo import write_json, digest
    plan = complete_candidates(module, runtime, output)
    identities = module.model_identities(output, plan)
    folder = output / "holdout"
    folder.mkdir()
    write_json(folder / "started.json", dict(seed=1732050, models=identities))
    hashes = {}
    for name, identity in identities.items():
        path = folder / f"{name}.json"
        write_json(path, evaluation(module.seed_config(plan, identity["seed"]), 19520))
        hashes[path.name] = digest(path)
    write_json(folder / "complete.json", dict(passed=True, models=identities, seed=1732050,
        episodes=64, plan_sha256=digest(output / "plan.json"),
        started_sha256=digest(folder / "started.json"), evaluation_sha256=hashes))
    module.export(runtime, output)
    return plan


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module(PACKAGE + ".experiment")

    def test_prepare_public_cli_pins_only_six_config_additions(self):
        runtime, output = fixture()
        command = [sys.executable, "-m", PACKAGE + ".experiment", "--phase", "prepare",
                   "--runtime-dir", str(runtime), "--experiment-dir", str(output)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = self.module.read_json(output / "plan.json")
        for seed in range(3):
            base = self.module.read_json(Path(plan["controls"][str(seed)]) / "config.json")
            cfg = self.module.seed_config(plan, seed)
            self.assertEqual({k: cfg[k] for k in base}, base)
            self.assertEqual(set(cfg) - set(base), set(self.module.POPART))
        self.assertTrue((output / "sources/experimentos/ppo/popart20m_5704d8cb/popart_core.py").exists())
        again = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(again.returncode, 2)

    def test_source_and_control_drift_refuse_resume(self):
        runtime, output = fixture()
        self.module.prepare(runtime, output)
        plan = self.module.load_plan(runtime, output)
        (Path(plan["controls"]["0"]) / "params.msgpack").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.module.load_plan(runtime, output)

    def test_training_order_and_explicit_resume(self):
        runtime, output = fixture()
        self.module.prepare(runtime, output)
        with self.assertRaisesRegex(ValueError, "order"):
            self.module.train(runtime, output, 1)
        folder = output / "seeds/seed0"
        folder.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "resume"):
            self.module.train(runtime, output, 0)

    def test_holdout_refuses_partial_budget_live_worker_and_repeated_outcomes(self):
        runtime, output = fixture()
        self.module.prepare(runtime, output)
        with self.assertRaises(ValueError):
            self.module.holdout(runtime, output)
        from ppo.replicate_ppo import write_json
        write_json(runtime / "supervisor.json", dict(phase="holdout", worker_alive=True,
            training_returncodes={str(i): 0 for i in range(3)}))
        with self.assertRaisesRegex(ValueError, "worker"):
            self.module.holdout(runtime, output)

    def test_evaluation_denominator_and_unknown_entries(self):
        cfg = json.loads((RUNTIME / "root_protocol.json").read_text())["original28configuration_values"]
        data = evaluation(cfg, 976)
        self.assertEqual(self.module.validate_evaluation(data, cfg, 976)["partidas_nivel_3"], 0)
        self.assertIsNone(self.module.entry_histogram(data, 3))
        data["partidas"]["muertes"].pop()
        with self.assertRaises(ValueError):
            self.module.validate_evaluation(data, cfg, 976)

    def test_checkpoint_critical_state_validation(self):
        cfg = dict(NUM_UPDATES=19520, UPDATE_EPOCHS=4, NUM_MINIBATCHES=4,
                   POPART_STD_MIN=.0001, POPART_STD_MAX=1e6)
        state = dict(step=16, params={"x": [1.]}, opt_state={"mu": [0.]},
            popart_mu=0., popart_nu=1., popart_sigma=1., popart_updates=1)
        self.module.validate_state(state, cfg, 1)
        for key, value in (("step", 15), ("popart_updates", 2), ("popart_sigma", 0.),
                           ("params", {"x": [float("nan")]})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.module.validate_state(dict(state, **{key: value}), cfg, 1)

    def test_help_import_are_pure_and_resume_is_train_only(self):
        code = f"import {PACKAGE}.experiment,{PACKAGE}.evidence,{PACKAGE}.supervise,sys;assert 'jax' not in sys.modules"
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode, 0)
        for name in ("experiment", "evidence", "supervise"):
            result = subprocess.run([sys.executable, "-m", PACKAGE + "." + name, "--help"],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--runtime-dir", result.stdout)
        result = subprocess.run([sys.executable, "-m", PACKAGE + ".experiment", "--phase", "export",
            "--runtime-dir", "/unused", "--experiment-dir", "/unused", "--resume"], cwd=ROOT,
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("train-only", result.stderr)

    def test_partial_export_is_not_missing_seed_zero(self):
        runtime, output = fixture()
        self.module.prepare(runtime, output)
        report = self.module.export(runtime, output)
        self.assertTrue(report["partial"])
        self.assertEqual(report["pending"], {"0": None, "1": None, "2": None})
        self.assertIsNone(report["matched_aggregate"]["popart"]["level3_rate"]["mean"])

    def test_holdout_once_preserves_partial_results_and_never_repeats(self):
        from ppo.replicate_ppo import write_json
        runtime, output = fixture()
        self.module.prepare(runtime, output)
        complete_candidates(self.module, runtime, output)
        write_json(runtime / "supervisor.json", dict(phase="holdout", worker_alive=False,
            training_returncodes={str(i): 0 for i in range(3)}))
        calls = []
        def save(path, params, cfg, updates, seconds):
            calls.append((path.name, cfg["EVAL_SEED"]))
            if len(calls) == 2:
                raise RuntimeError("simulated inference failure")
            write_json(path, evaluation(cfg, updates))
        with patch("ppo.frozen_policy_diagnostic.load_params", return_value={}), \
             patch.object(self.module, "save_evaluation", side_effect=save):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                self.module.holdout(runtime, output)
            with self.assertRaises(FileExistsError):
                self.module.holdout(runtime, output)
        self.assertEqual(calls, [("control_seed0.json", 1732050), ("popart_seed0.json", 1732050)])
        self.assertTrue((output / "holdout/control_seed0.json").exists())

    def test_completed_holdout_is_verified_without_policy_calls(self):
        from ppo.replicate_ppo import write_json
        runtime, output = fixture()
        self.module.prepare(runtime, output)
        complete_holdout(self.module, runtime, output)
        write_json(runtime / "supervisor.json", dict(phase="holdout", worker_alive=False,
            training_returncodes={str(i): 0 for i in range(3)}))
        with patch.object(self.module, "save_evaluation", side_effect=AssertionError("no repeated outcomes")):
            receipt = self.module.holdout(runtime, output)
        self.assertEqual(len(receipt["evaluation_sha256"]), 6)

    def test_resume_dispatches_native_full_state_with_exact976_interval(self):
        from ppo.replicate_ppo import write_json
        runtime, output = fixture()
        plan = self.module.prepare(runtime, output)
        folder = output / "seeds/seed0"
        folder.mkdir()
        write_json(folder / "config.json", self.module.seed_config(plan, 0))
        class Runner:
            def run_experiment(_, path, cfg, *, resume, updates_per_checkpoint):
                self.assertEqual(path, folder)
                self.assertTrue(resume)
                self.assertEqual(updates_per_checkpoint, 976)
                raise RuntimeError("stopped before training")
        with patch.object(self.module, "prepare_private_modules", return_value=(None, Runner())):
            with self.assertRaisesRegex(RuntimeError, "before training"):
                self.module.train(runtime, output, 0, resume=True)
        self.assertEqual(self.module.read_json(output / "status.json")["phase"], "training_failed")

    def test_raw_callback_tiny_real_normal_evaluation_matches_original(self):
        import jax
        import numpy as np
        from ppo import ppo_pacman as original, level_progress_diagnostic as levels
        runtime, _ = fixture()
        cfg = dict(json.loads((RUNTIME / "root_protocol.json").read_text())["original28configuration_values"],
                   EVAL_EPISODES=2, EVAL_MAX_PASOS=2)
        network = original.ActorCritic(original.NUM_ACCIONES)
        state = original.env.reset(jax.random.PRNGKey(0))
        params = network.init(jax.random.PRNGKey(0), original.env.observe(state), original.env.legal_actions(state))
        expected = original.evaluar_detallado(params, jax.random.PRNGKey(1000), 2, greedy=True, max_pasos=2)
        path = runtime / "disposable_callback.json"
        with patch.object(levels, "evaluate_levels", wraps=levels.evaluate_levels) as spy:
            self.module.save_evaluation(path, params, cfg, 1, 0.)
            self.assertIs(spy.call_args.args[0], params)
        saved = self.module.read_json(path)
        for key, value in expected.items():
            np.testing.assert_array_equal(saved["partidas"][key], np.asarray(value))
        self.assertTrue(saved["popart_diagnostic"]["raw_parameter_callback"])
        self.assertEqual(saved["popart_diagnostic"]["normal_start_lives"], 3)
        self.assertEqual(len(saved["popart_diagnostic"]["level3"]["per_game"]), 2)


if __name__ == "__main__":
    unittest.main()
