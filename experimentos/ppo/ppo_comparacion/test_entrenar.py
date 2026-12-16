"""Pruebas de la variante común sin acceder a corridas históricas."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from experiments.ppo_comparacion import entrenar
from experiments.popart20m_5704d8cb import popart_core
from ppo import ppo_pacman


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "comparacion"
        patcher = mock.patch.object(entrenar, "OUTPUT_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def plan(self, seed, *options):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            entrenar.main(["plan", "--seed", str(seed), *options])
        return json.loads(output.getvalue())

    def test_final_preserves_popart_and_uses_the_common_reward(self):
        original = dict(ppo_pacman.CONFIG_BASE)
        for seed in range(3):
            plan = self.plan(seed)
            cfg = plan["config"]
            self.assertEqual(Path(plan["directory"]), self.root / "final" / f"seed{seed}")
            self.assertEqual(cfg["SEED"], seed)
            self.assertEqual(cfg["ACTUAL_TIMESTEPS"], 19_988_480)
            self.assertEqual(cfg["NUM_UPDATES"], 19_520)
            self.assertEqual(cfg["UPDATES_PER_CHECKPOINT"], 976)
            self.assertEqual(plan["milestones"], [4_997_120, 9_994_240, 14_991_360, 19_988_480])
            self.assertTrue(cfg["EPISODIC_LIFE_TARGETS"] and cfg["POPART_ENABLED"])
            self.assertRegex(cfg["ADAPTER_SHA256"], r"^[0-9a-f]{64}$")
            self.assertTrue(cfg["ANNEAL_LR"])
            self.assertEqual((cfg["NUM_ENVS"], cfg["NUM_STEPS"], cfg["ENT_COEF"]), (8, 128, .01))
            self.assertEqual((cfg["GAMMA"], cfg["LR"], cfg["POPART_BETA"]), (.99, .00025, .001))
            self.assertEqual((cfg["REWARD_SCALE"], cfg["DEATH_PENALTY"], cfg["GHOST_REWARD_SCALE"]),
                             (.1, 10., 1.))
            self.assertNotIn(cfg["EVAL_SEED"], (100, 200, 300))
            event = mock.Mock(reward=10, died=True)
            self.assertEqual(ppo_pacman.training_reward(event, cfg["REWARD_SCALE"],
                             cfg["DEATH_PENALTY"], cfg["GHOST_REWARD_SCALE"]), -9.)
        self.assertEqual(ppo_pacman.CONFIG_BASE, original)
        self.assertFalse(self.root.exists())

    def test_pilot_is_separate_and_only_uses_seed_zero(self):
        plan = self.plan(0, "--pilot")
        self.assertEqual(Path(plan["directory"]), self.root / "piloto" / "seed0")
        self.assertEqual(plan["config"]["ACTUAL_TIMESTEPS"], 102_400)
        self.assertEqual(plan["milestones"], [25_600, 51_200, 76_800, 102_400])
        with self.assertRaises(SystemExit) as error, contextlib.redirect_stderr(io.StringIO()):
            self.plan(1, "--pilot")
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.root.exists())

    def test_short_run_and_recovery_from_first_checkpoint(self):
        # Ocho actualizaciones de cuatro transiciones, sin ejecutar el piloto real.
        args = ["--seed", "0", "--pilot"]
        with (mock.patch.object(entrenar, "PILOT_INTERVAL", 2),
              mock.patch.object(entrenar, "ROLLOUT", (2, 2)),
              mock.patch.dict(ppo_pacman.CONFIG_BASE, EVAL_EPISODES=2, EVAL_MAX_PASOS=4,
                              NUM_MINIBATCHES=1, UPDATE_EPOCHS=1)):
            plan = self.plan(0, "--pilot")
            folder = Path(plan["directory"])
            entrenar.main(["train", *args])
            self.assertEqual(json.loads((folder / "config.json").read_text()), plan["config"])
            checkpoints = sorted((folder / "checkpoints").glob("*.msgpack"))
            self.assertEqual(len(checkpoints), 4)
            _, meta = popart_core.raw_params_from_checkpoint(checkpoints[-1])
            self.assertEqual(meta["popart_updates"], 8)
            with (folder / "training_metrics.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["pasos_entorno"]) for r in rows], list(range(4, 33, 4)))
            for key in ("perdida_actor", "perdida_valor", "entropia"):
                self.assertTrue(all(math.isfinite(float(r[key])) for r in rows))
            self.assertTrue(all(float(r["segundos_entrenamiento_acum"]) >= 0 for r in rows[1::2]))
            self.assertTrue(all(not r["segundos_entrenamiento_acum"] for r in rows[::2]))
            with self.assertRaises(FileExistsError):
                entrenar.main(["train", *args])
            with mock.patch.object(entrenar, "OUTPUT_ROOT", self.root / "recovery"):
                partial = Path(self.plan(0, "--pilot")["directory"])
                (partial / "checkpoints").mkdir(parents=True)
                (partial / "evaluations").mkdir()
                shutil.copy2(folder / "config.json", partial)
                shutil.copy2(checkpoints[0], partial / "checkpoints")
                entrenar.main(["resume", *args])
                self.assertEqual((partial / "params.msgpack").read_bytes(),
                                 (folder / "params.msgpack").read_bytes())
                with (partial / "training_metrics.csv").open(encoding="utf-8") as stream:
                    self.assertEqual([r["perdida_actor"] for r in csv.DictReader(stream)],
                                     [r["perdida_actor"] for r in rows])
