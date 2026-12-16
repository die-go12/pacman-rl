"""Fixed-seed orchestration tests; no full experiment is launched."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np

from ppo import checkpointed_ppo as checkpointed
from ppo import episodic_life_experiment as pilot
from ppo import ppo_pacman as ppo
from ppo import replicate_episodic_life as replicas


class EpisodicReplicationsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = replicas.read_json(Path(__file__).with_name("fixtures") / "life.json")
        self.create_inputs(self.config)

    def evaluation(self, config, clears=5):
        count = config["EVAL_EPISODES"]
        clears = min(clears, count)
        data = dict(puntaje=np.arange(count)+1000, nivel=np.array([2]*clears+[1]*(count-clears)),
            puntos_restantes=np.full(count,10), muertes=np.full(count,3), pasos=np.full(count,300),
            terminada=np.ones(count,bool), corte_sin_comer=np.zeros(count,bool),
            corte_limite_entorno=np.zeros(count,bool), corte_limite_evaluacion=np.zeros(count,bool))
        return dict(progreso=dict(actualizaciones=config["NUM_UPDATES"], pasos_entorno=config["ACTUAL_TIMESTEPS"],
            segundos_entrenamiento_acum=1., **checkpointed.summarize_evaluation(data)),
            partidas={key:value.tolist() for key,value in data.items()})

    def model(self, folder, config, receipt):
        (folder / "evaluations").mkdir(parents=True)
        replicas.write_json(folder / "config.json", config)
        (folder / "params.msgpack").write_bytes(f"model-seed{config['SEED']}".encode())
        replicas.write_json(replicas.shared.final_evaluation(folder, config), self.evaluation(config))
        replicas.write_json(receipt, replicas.shared.completion_receipt(folder, config))

    def create_inputs(self, config):
        self.pilot = self.root / ("pilot" if not (self.root / "pilot").exists() else "tiny_pilot")
        self.model(self.pilot / "run", config, self.pilot / "complete.json")
        sources = {n: replicas.digest(pilot.ROOT / n) for n in pilot.SOURCE_FILES}
        replicas.write_json(self.pilot / "plan.json", dict(config=config, source_sha256=sources))
        base = {k:v for k,v in config.items() if k not in ("EPISODIC_LIFE_TARGETS","ADAPTER_SHA256")}
        self.controls = {seed: self.root / f"{self.pilot.name}_control{seed}" for seed in (0,1,2)}
        for seed, folder in self.controls.items():
            self.model(folder,dict(base,SEED=seed),folder / "complete.json")

    def fake_workers(self, fail_seed=None):
        calls = []
        def worker(root, phase, seed=""):
            calls.append((phase,seed))
            if phase == "export":
                return
            if seed == fail_seed:
                raise subprocess.CalledProcessError(1,"CUDA failure")
            plan = replicas.read_json(root / "plan.json")
            replicas.verify_plan(root,plan)
            folder = replicas.seed_folder(root,seed)
            self.model(folder,replicas.seed_config(plan,seed),folder / "complete.json")
        return worker,calls

    def test_config_diff_is_seed_only_and_pilot_adapter_is_pinned(self):
        plan = replicas.build_plan(self.pilot,self.controls)
        self.assertEqual(plan["seeds"],[0,2])
        for seed in (0,2):
            cfg = replicas.seed_config(plan,seed)
            self.assertEqual([key for key in cfg if cfg[key] != self.config[key]],["SEED"])
            self.assertEqual((cfg["NUM_UPDATES"],cfg["MINIBATCH_SIZE"],cfg["EVAL_SEED"],cfg["EVAL_EPISODES"]),
                             (9760,256,1000,64))
            self.assertEqual(cfg["ADAPTER_SHA256"],replicas.digest(Path(pilot.__file__)))
            self.assertEqual(cfg["NUM_UPDATES"]*cfg["NUM_STEPS"]*cfg["NUM_ENVS"],9_994_240)
            self.assertEqual(cfg["NUM_UPDATES"]//plan["updates_per_checkpoint"],10)
        for seed in (1,3,True,0.,"0"):
            with self.subTest(seed=seed),self.assertRaises(ValueError):
                replicas.seed_config(plan,seed)

    def test_real_parent_import_and_plan_creation_do_not_import_jax(self):
        code = ("import sys;from ppo import replicate_episodic_life as r;"
                "r.build_plan(sys.argv[1], dict(enumerate(sys.argv[2:])));"
                "assert not any(n.split('.')[0] in {'jax','numpy','flax','matplotlib'} for n in sys.modules)")
        args = [sys.executable, "-c", code, str(self.pilot), *map(str, self.controls.values())]
        subprocess.run(args, cwd=replicas.ROOT, check=True)

    def test_fixed_order_fresh_workers_resume_skip_and_pilot_never_retrains(self):
        worker,calls = self.fake_workers()
        root = self.root / "experiment"
        with mock.patch.object(replicas,"launch_worker",side_effect=worker):
            status = replicas.run_replicates(root,pilot_dir=self.pilot,controls=self.controls)
            self.assertEqual(calls,[("train",0),("export",""),("train",2),("export","")])
            self.assertEqual(status["phase"],"completed")
            self.assertFalse(status["pilot_seed1_retrained"])
            plan_bytes = (root / "plan.json").read_bytes()
            replicas.run_replicates(root,resume=True,pilot_dir=self.pilot,controls=self.controls)
            self.assertEqual([c for c in calls if c[0]=="train"],[("train",0),("train",2)])
            self.assertEqual((root / "plan.json").read_bytes(),plan_bytes)
        with self.assertRaises(FileExistsError):
            replicas.run_replicates(root,pilot_dir=self.pilot,controls=self.controls)

    def test_cuda_failure_is_not_retried_and_later_seed_is_not_started(self):
        worker,calls = self.fake_workers(fail_seed=0)
        root = self.root / "failure"
        with mock.patch.object(replicas,"launch_worker",side_effect=worker),self.assertRaises(subprocess.CalledProcessError):
            replicas.run_replicates(root,pilot_dir=self.pilot,controls=self.controls)
        self.assertEqual(calls,[("train",0),("export","")])
        self.assertEqual(replicas.read_json(root / "status.json")["phase"],"failed")

    def test_cpu_export_and_aggregate_use_matched_training_seed_units(self):
        worker,_ = self.fake_workers()
        root = self.root / "reports"
        with mock.patch.object(replicas,"launch_worker",side_effect=worker):
            replicas.run_replicates(root,pilot_dir=self.pilot,controls=self.controls)
        report = replicas.export_reports(root)
        self.assertEqual(report["completed_training_seeds"],[0,1,2])
        self.assertFalse(report["partial"])
        self.assertEqual(report["independent_training_models"],3)
        self.assertEqual(report["matched_controls"]["completed_training_seeds"],[0,1,2])
        self.assertTrue((root / "aggregate.png").is_file())
        self.assertTrue((root / "comparison.csv").is_file())
        for model in report["models"]:
            self.assertEqual(len(model["games"]["puntaje"]),64)
        summary = replicas.shared.aggregate_models([dict(training_seed=seed, summary=dict(
            puntaje_medio=score,partidas_nivel_2=clears,partidas_evaluadas=64),games={})
            for seed,score,clears in ((0,100.,0),(1,200.,32),(2,300.,64))])
        self.assertEqual((summary["score_mean"],summary["score_sample_sd"]),(200.,100.))
        self.assertEqual((summary["level2_rate_mean"],summary["level2_rate_sample_sd"]),(.5,.5))

    def test_partial_aggregate_contains_pilot_but_no_unfinished_model(self):
        worker,_ = self.fake_workers(fail_seed=0)
        root = self.root / "partial"
        with mock.patch.object(replicas,"launch_worker",side_effect=worker),self.assertRaises(subprocess.CalledProcessError):
            replicas.run_replicates(root,pilot_dir=self.pilot,controls=self.controls)
        report = replicas.export_reports(root)
        self.assertTrue(report["partial"])
        self.assertEqual(report["completed_training_seeds"],[1])
        self.assertEqual(report["matched_controls"]["completed_training_seeds"],[1])
        self.assertIsNone(report["score_sample_sd"])

    def test_pilot_config_model_snapshot_and_os_lock_refuse_drift_or_duplicates(self):
        worker,_ = self.fake_workers()
        root = self.root / "drift"
        with mock.patch.object(replicas,"launch_worker",side_effect=worker):
            replicas.run_replicates(root,pilot_dir=self.pilot,controls=self.controls)
        plan = replicas.read_json(root / "plan.json")
        with replicas.exclusive_lock(root / "process.lock"):
            with self.assertRaisesRegex(ValueError,"duplicate work"):
                replicas.run_replicates(root,resume=True,pilot_dir=self.pilot,controls=self.controls)
        source = root / "sources/agentes/ppo/episodic_life_experiment.py"
        data = source.read_bytes()
        source.write_bytes(data+b"\n")
        with self.assertRaisesRegex(ValueError,"source copy changed"):
            replicas.verify_plan(root,plan)
        source.write_bytes(data)
        model = self.pilot / "run/params.msgpack"
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"receipt changed"):
            replicas.verify_plan(root,plan)
        model.write_bytes(b"model-seed1")
        path = self.pilot / "run/config.json"
        replicas.write_json(path,dict(self.config,EVAL_SEED=2000),replace=True)
        with self.assertRaises(ValueError):
            replicas.verify_plan(root,plan)

    def test_launcher_uses_new_processes_and_cpu_only_exports(self):
        with mock.patch.object(subprocess,"run") as run:
            replicas.launch_worker(self.root,"train",0)
            replicas.launch_worker(self.root,"train",2)
            replicas.launch_worker(self.root,"export")
        self.assertEqual(run.call_count,3)
        self.assertEqual(run.call_args.kwargs["env"]["JAX_PLATFORMS"],"cpu")
        self.assertTrue(run.call_args.kwargs["check"])

    def test_real_tiny_private_adapter_resume_preserves_checkpoint_and_matches_uninterrupted(self):
        core,runner = pilot.isolated_modules(enabled=True)
        config,initialize,advance = runner.prepare_runner(dict(ppo.CONFIG_BASE,TOTAL_TIMESTEPS=8,
            NUM_ENVS=2,NUM_STEPS=2,UPDATE_EPOCHS=1,NUM_MINIBATCHES=1,ENT_COEF=.01,
            EVAL_EPISODES=2,EVAL_MAX_PASOS=4,SEED=1,EVAL_SEED=1000,EPISODIC_LIFE_TARGETS=True,
            ADAPTER_SHA256=replicas.digest(Path(pilot.__file__))),1)
        self.create_inputs(config)
        protocol = {key:config[key] for key in replicas.PROTOCOL}
        root = self.root / "tiny"
        with mock.patch.object(replicas,"PROTOCOL",protocol),mock.patch.object(pilot,"isolated_modules",return_value=(core,runner)):
            def train_only(path,phase,seed=""):
                if phase == "train":
                    replicas.run_worker(path,phase,str(seed))
            with mock.patch.object(replicas,"launch_worker",side_effect=train_only),mock.patch.object(runner,"save_evaluation",side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    replicas.run_replicates(root,pilot_dir=self.pilot,controls=self.controls)
            first = root / "seeds/seed0/checkpoints/checkpoint_000001.msgpack"
            before = replicas.digest(first)
            replicas.run_worker(root,"train","0")
            self.assertEqual(replicas.digest(first),before)
            plan = replicas.read_json(root / "plan.json")
            expected_cfg,init,step = runner.prepare_runner(replicas.seed_config(plan,0),1)
            template = jax.jit(init)(jax.random.PRNGKey(0))
            expected,_ = jax.block_until_ready(jax.jit(lambda s:step(s,2))(template))
            actual,_ = runner.load_checkpoint(root / "seeds/seed0/checkpoints/checkpoint_000002.msgpack",template,expected_cfg,2)
            a = jax.tree.leaves((actual[0].params,actual[0].opt_state,actual[1],actual[2]))
            b = jax.tree.leaves((expected[0].params,expected[0].opt_state,expected[1],expected[2]))
            for value,reference in zip(a,b):
                np.testing.assert_array_equal(value,reference)
            self.assertTrue(replicas.completed_seed(root,plan,0))
            with mock.patch.object(runner,"run_experiment",side_effect=AssertionError("Repeated training")):
                replicas.run_worker(root,"train","0")


if __name__ == "__main__":
    unittest.main()
