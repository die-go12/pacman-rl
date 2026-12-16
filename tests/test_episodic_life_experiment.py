"""Bounded tests of the isolated target-cut intervention, never a full pilot."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from tests.controles import preparar
from ppo import checkpointed_ppo as checkpointed
from ppo import episodic_life_experiment as experiment
from ppo import ppo_pacman as baseline


class EpisodicLifeTests(unittest.TestCase):
    def assert_bits(self, actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        self.assertEqual((actual.shape, actual.dtype), (expected.shape, expected.dtype))
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def assert_tree_bits(self, actual, expected):
        a, b = jax.tree.leaves(actual), jax.tree.leaves(expected)
        self.assertEqual(len(a), len(b))
        for value, reference in zip(a, b):
            self.assert_bits(value, reference)

    def dangerous_state(self, lives=3):
        state = baseline.env.reset(jax.random.PRNGKey(9))
        flat = state.pacman[0] * baseline.env.W + state.pacman[1]
        neighbor = jnp.asarray(baseline.env.maze.NEIGHBOR_FLAT)[flat]
        neighbor = jnp.where(neighbor >= 0, neighbor, neighbor.max())
        ghosts = jnp.stack((neighbor // baseline.env.W, neighbor % baseline.env.W), axis=-1)
        return state.replace(lives=jnp.int32(lives), ghosts=ghosts,
                             ghost_state=jnp.full(4, baseline.env.GHOST_NORMAL, jnp.int32))

    def gae(self, core, info, reward=0.):
        shape = (1, 1)
        transition = core.Transition(done=info.terminated.reshape(shape), truncated=info.truncated.reshape(shape),
            cut_value=jnp.full(shape, 17.), action=jnp.zeros(shape, jnp.int32), value=jnp.full(shape, 5.),
            reward=jnp.full(shape, reward), log_prob=jnp.zeros(shape), estado=None)
        return core.compute_gae(transition, jnp.array([101.]), .99, .95)[1][0, 0]

    def test_private_modules_leave_shared_sources_and_globals_untouched(self):
        original = (baseline.env, baseline.reset_auto, baseline.collect_step_metrics, checkpointed.ppo)
        core, runner = experiment.isolated_modules()
        self.assertEqual(original, (baseline.env, baseline.reset_auto, baseline.collect_step_metrics, checkpointed.ppo))
        self.assertIsNot(core, baseline)
        self.assertIs(runner.ppo, core)
        self.assertIs(core.obs_v, core.obs_v)

    def test_nonfinal_death_cuts_learning_without_resetting_board_or_metrics(self):
        core, _ = experiment.isolated_modules()
        state = self.dangerous_state()
        action = jnp.argmax(baseline.env.legal_actions(state)).astype(jnp.int32)
        original_state, original_info = baseline.env.step(state, action)
        following, info = core.env.step(state, action)
        self.assert_tree_bits(following, original_state)
        self.assertTrue(bool(info.died))
        self.assertTrue(bool(info.terminated))
        self.assertFalse(bool(following.terminated))
        self.assertFalse(bool(info.truncated))
        self.assertEqual(float(self.gae(core, info)), 0.)
        self.assertGreater(float(self.gae(baseline, original_info)), 0.)
        shape = (2, 1)
        transition = core.Transition(done=jnp.array([[True], [False]]), truncated=jnp.zeros(shape, bool),
            cut_value=jnp.zeros(shape), action=jnp.zeros(shape, jnp.int32), value=jnp.array([[5.], [999.]]),
            reward=jnp.array([[0.], [1000.]]), log_prob=jnp.zeros(shape), estado=None)
        _, targets = core.compute_gae(transition, jnp.array([2000.]), .99, .95)
        self.assertEqual(float(targets[0, 0]), 0.)
        batch = jax.tree.map(lambda x: x[None], following)
        batched_info = jax.tree.map(lambda x: x[None], info)
        reset = core.reset_auto(batch, batched_info, jax.random.PRNGKey(77))
        self.assert_tree_bits(reset, batch)
        metrics = core.collect_step_metrics(batch, batched_info)
        self.assertEqual(int(metrics["episodios"]), 0)
        self.assertEqual(int(metrics["muertes"]), 1)
        self.assertEqual(int(metrics["partidas_perdidas"]), 0)
        self.assert_tree_bits(metrics, baseline.collect_step_metrics(batch, jax.tree.map(lambda x: x[None], original_info)))

    def test_true_game_over_and_death_coincident_with_cut_preserve_real_metrics(self):
        core, _ = experiment.isolated_modules()
        for lives, limit in ((1, 100_000), (3, 1)):
            with self.subTest(lives=lives), mock.patch.object(baseline.env, "MAX_STEPS", limit):
                state = self.dangerous_state(lives)
                action = jnp.argmax(baseline.env.legal_actions(state)).astype(jnp.int32)
                following, info = core.env.step(state, action)
                self.assertTrue(bool(following.terminated))
                self.assertTrue(bool(info.terminated))
                self.assertFalse(bool(info.truncated))
                self.assertEqual(float(self.gae(core, info)), 0.)
                states = jax.tree.map(lambda x: x[None], following)
                infos = jax.tree.map(lambda x: x[None], info)
                metrics = core.collect_step_metrics(states, infos)
                self.assertEqual(int(metrics["episodios"]), 1)
                self.assertEqual(int(metrics["partidas_perdidas"]), int(lives == 1))
                self.assertEqual(int(metrics["cortes_limite_pasos"]), int(lives == 3))
                reset = core.reset_auto(states, infos, jax.random.PRNGKey(77))
                self.assertEqual(int(reset.lives[0]), 3)

    def test_safety_cut_without_death_still_bootstraps_pre_reset_value(self):
        core, _ = experiment.isolated_modules()
        state = baseline.env.reset(jax.random.PRNGKey(3))
        action = jnp.argmax(baseline.env.legal_actions(state)).astype(jnp.int32)
        with mock.patch.object(baseline.env, "MAX_STEPS", 1):
            following, info = core.env.step(state, action)
        self.assertFalse(bool(info.died))
        self.assertTrue(bool(info.truncated))
        self.assertTrue(bool(following.terminated))
        self.assertAlmostEqual(float(self.gae(core, info)), .99 * 17., places=5)

    def test_level_clear_is_not_a_learning_terminal_or_extra_full_reset(self):
        core, _ = experiment.isolated_modules()
        state = baseline.env.reset(jax.random.PRNGKey(3))
        action = jnp.argmax(baseline.env.legal_actions(state)).astype(jnp.int32)
        flat = state.pacman[0] * baseline.env.W + state.pacman[1]
        target = jnp.asarray(baseline.env.maze.NEIGHBOR_FLAT)[flat, action]
        state = state.replace(pellets=jnp.zeros_like(state.pellets).at[target // baseline.env.W, target % baseline.env.W].set(1),
                              pellets_left=jnp.int32(1))
        following, info = core.env.step(state, action)
        self.assertTrue(bool(info.level_cleared))
        self.assertFalse(bool(info.terminated))
        self.assertFalse(bool(info.died))
        self.assertEqual(int(following.level), 2)
        batched = jax.tree.map(lambda x: x[None], following)
        reset = core.reset_auto(batched, jax.tree.map(lambda x: x[None], info), jax.random.PRNGKey(2))
        self.assert_tree_bits(reset, batched)

    def test_disabled_adapter_is_bitwise_identical_including_optimizer_rng_and_metrics(self):
        core, _ = experiment.isolated_modules(enabled=False)
        config = dict(baseline.CONFIG_BASE, TOTAL_TIMESTEPS=16, NUM_ENVS=2, NUM_STEPS=4,
                      UPDATE_EPOCHS=2, NUM_MINIBATCHES=2, ENT_COEF=.01)
        old_config, new_config = dict(config), dict(config)
        old_init, old_advance = baseline.make_runner(old_config)
        new_init, new_advance = core.make_runner(new_config)
        with mock.patch.object(baseline.env, "MAX_STEPS", 3):
            old = jax.jit(old_init)(jax.random.PRNGKey(1))
            new = jax.jit(new_init)(jax.random.PRNGKey(1))
            self.assert_tree_bits((old[0].params, old[0].opt_state, old[1], old[2]),
                                  (new[0].params, new[0].opt_state, new[1], new[2]))
            old, old_metrics = jax.block_until_ready(jax.jit(lambda s: old_advance(s, 2))(old))
            new, new_metrics = jax.block_until_ready(jax.jit(lambda s: new_advance(s, 2))(new))
        self.assertEqual(old_config, new_config)
        self.assert_tree_bits((old[0].params, old[0].opt_state, old[0].step, old[1], old[2], old_metrics),
                              (new[0].params, new[0].opt_state, new[0].step, new[1], new[2], new_metrics))

    def test_plan_changes_only_target_semantics_and_preserves_exact_budget(self):
        preparar(self)
        plan = experiment.build_plan(experiment.CONTROL)
        old = experiment.read_json(experiment.CONTROL / "config.json")
        self.assertEqual({k: plan["config"][k] for k in old}, old)
        self.assertEqual(set(plan["config"]) - set(old), {"EPISODIC_LIFE_TARGETS", "ADAPTER_SHA256"})
        cfg = plan["config"]
        self.assertEqual((cfg["SEED"], cfg["EVAL_SEED"], cfg["NUM_UPDATES"], cfg["MINIBATCH_SIZE"]), (1,1000,9760,256))
        self.assertEqual(cfg["NUM_UPDATES"] * cfg["NUM_ENVS"] * cfg["NUM_STEPS"], 9_994_240)
        self.assertEqual(cfg["NUM_UPDATES"] // plan["updates_per_checkpoint"], 10)

    def test_interrupted_plan_resume_pin_lock_and_fresh_directory_guard(self):
        preparar(self)
        path = None
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "experiment"
            core, runner = experiment.isolated_modules()
            with mock.patch.object(experiment, "export_reports"), mock.patch.object(experiment, "isolated_modules", return_value=(core,runner)):
                with mock.patch.object(runner, "run_experiment", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        experiment.run_experiment(path, control_dir=experiment.CONTROL)
            plan = experiment.read_json(path / "plan.json")
            experiment.verify_plan(path, plan)
            self.assertEqual(experiment.read_json(path / "status.json")["phase"], "interrupted")
            with self.assertRaises(FileExistsError):
                experiment.run_experiment(path, control_dir=experiment.CONTROL)
            with experiment.exclusive_lock(path / "process.lock"):
                with self.assertRaisesRegex(ValueError, "duplicate work"):
                    experiment.run_experiment(path, resume=True, control_dir=experiment.CONTROL)
            snapshot = path / "sources/agentes/ppo/episodic_life_experiment.py"
            original = snapshot.read_bytes()
            snapshot.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "source copy changed"):
                experiment.run_experiment(path, resume=True, control_dir=experiment.CONTROL)
            snapshot.write_bytes(original)
            plan["config"]["SEED"] = 2
            experiment.write_json(path / "plan.json", plan, replace=True)
            with self.assertRaisesRegex(ValueError, "resume is refused"):
                experiment.run_experiment(path, resume=True, control_dir=experiment.CONTROL)

    def test_real_tiny_adapter_checkpoint_resume_matches_uninterrupted(self):
        core, runner = experiment.isolated_modules()
        config = dict(baseline.CONFIG_BASE, TOTAL_TIMESTEPS=8, NUM_ENVS=2, NUM_STEPS=2,
            UPDATE_EPOCHS=1, NUM_MINIBATCHES=1, ENT_COEF=.01, SEED=1, EVAL_SEED=1000,
            EVAL_EPISODES=2, EVAL_MAX_PASOS=4, EPISODIC_LIFE_TARGETS=True)
        cfg, initialize, advance = runner.prepare_runner(config, 1)
        template = jax.jit(initialize)(jax.random.PRNGKey(1))
        expected, expected_metrics = jax.block_until_ready(jax.jit(lambda s: advance(s, 2))(template))
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            with mock.patch.object(runner, "save_evaluation", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    runner.run_experiment(run, config, updates_per_checkpoint=1)
            first = run / "checkpoints/checkpoint_000001.msgpack"
            original = experiment.digest(first)
            runner.run_experiment(run, config, resume=True, updates_per_checkpoint=1)
            self.assertEqual(experiment.digest(first), original)
            final, _ = runner.load_checkpoint(run / "checkpoints/checkpoint_000002.msgpack", template, cfg, 2)
            self.assert_tree_bits((final[0].params, final[0].opt_state, final[1], final[2]),
                                  (expected[0].params, expected[0].opt_state, expected[1], expected[2]))
            raw = baseline.evaluar_detallado(final[0].params, jax.random.PRNGKey(1000), 2, max_pasos=4)
            saved = experiment.read_json(run / "evaluations/eval_000002.json")["partidas"]
            for key, values in raw.items():
                np.testing.assert_array_equal(values, saved[key])


if __name__ == "__main__":
    unittest.main()
