import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from ppo import ppo_pacman as ppo


def trajectory(rewards, values, done=None, truncated=None, cut_values=None):
    values = jnp.asarray(values, dtype=jnp.float32)
    if values.ndim == 1:
        values = values[:, None]

    def array(data, dtype):
        result = jnp.asarray(data, dtype=dtype)
        return result.reshape(values.shape)

    shape = values.shape
    return ppo.Transition(
        done=jnp.zeros(shape, dtype=bool) if done is None else array(done, bool),
        truncated=jnp.zeros(shape, dtype=bool) if truncated is None else array(truncated, bool),
        cut_value=jnp.zeros(shape) if cut_values is None else array(cut_values, jnp.float32),
        action=jnp.zeros(shape, dtype=jnp.int32), value=values,
        reward=array(rewards, jnp.float32), log_prob=jnp.zeros(shape), estado=None)


def evaluation_data():
    return {
        "puntaje": np.array([100, 200, 300, 400]),
        "nivel": np.array([1, 2, 1, 1]),
        "terminada": np.array([True, False, False, False]),
        "corte_sin_comer": np.array([False, True, False, False]),
        "corte_limite_entorno": np.array([False, False, True, False]),
        "corte_limite_evaluacion": np.array([False, False, False, True]),
        "puntos_restantes": np.array([200, 10, 20, 30]),
        "vidas_restantes": np.array([0, 2, 1, 3]),
        "muertes": np.array([3, 1, 2, 0]),
        "pasos": np.array([500, 1500, 100000, 10000]),
    }


class DeathPenaltyTests(unittest.TestCase):
    def test_penalty_uses_scaled_reward_and_applies_to_final_and_nonfinal_deaths(self):
        no_flags = jnp.zeros(3, dtype=bool)
        info = ppo.env.StepInfo(
            reward=jnp.array([10.0, 50.0, 100.0], dtype=jnp.float32),
            died=jnp.array([True, True, False]), terminated=jnp.array([False, True, False]),
            truncated=no_flags, stalled=no_flags, level_cleared=no_flags,
            pellets_eaten=jnp.ones(3, dtype=jnp.int32), ghosts_eaten=jnp.zeros(3, dtype=jnp.int32))
        reward = jax.jit(lambda step: ppo.training_reward(step, 0.1, 10.0))(info)
        np.testing.assert_array_equal(reward, [-9.0, -5.0, 10.0])
        np.testing.assert_array_equal(info.reward, [10.0, 50.0, 100.0])

    def test_zero_penalty_preserves_legacy_reward_bits(self):
        raw_reward = jnp.array([-0.0, 10.0, 50.0], dtype=jnp.float32)
        expected = np.asarray(jax.jit(lambda reward: reward * 0.1)(raw_reward))
        actual = np.asarray(jax.jit(lambda reward: ppo.training_reward(
            SimpleNamespace(reward=reward), 0.1, 0.0))(raw_reward))
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_legacy_config_defaults_to_zero_death_penalty(self):
        config = dict(ppo.CONFIG_BASE)
        del config["DEATH_PENALTY"]
        del config["GHOST_REWARD_SCALE"]
        self.assertTrue(callable(ppo.make_train(config)))
        self.assertEqual(config["DEATH_PENALTY"], 0.0)
        self.assertEqual(config["GHOST_REWARD_SCALE"], 1.0)

    def test_death_penalty_parser_rejects_invalid_values(self):
        for invalid in ("-1", "nan", "inf", "-inf", "1e100", "not a number", None):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                ppo.parse_death_penalty(invalid)
        self.assertEqual(ppo.parse_death_penalty("0"), 0.0)
        self.assertEqual(ppo.parse_death_penalty("10"), 10.0)
        self.assertEqual(ppo.parse_death_penalty("0.25"), 0.25)


class GhostRewardScaleTests(unittest.TestCase):
    def test_full_scale_preserves_legacy_reward_bits_with_death_penalty(self):
        raw = jnp.array([-0.0, 10.0, 250.0, 450.0], dtype=jnp.float32)
        died = jnp.array([False, False, True, False])
        expected = np.asarray(jax.jit(lambda reward, death: reward * 0.1 - 10.0 * death)(raw, died))
        actual = np.asarray(jax.jit(lambda reward, death: ppo.training_reward(
            SimpleNamespace(reward=reward, died=death), 0.1, 10.0, 1.0))(raw, died))
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_ghost_reward_scale_parser_rejects_invalid_values(self):
        for invalid in ("-0.01", "1.01", "nan", "inf", "-inf", "not a number", None):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                ppo.parse_ghost_reward_scale(invalid)
        for text, expected in (("0", 0.0), ("0.25", 0.25), ("1", 1.0)):
            self.assertEqual(ppo.parse_ghost_reward_scale(text), expected)

    def test_only_ghost_component_is_reduced_and_death_penalty_is_unchanged(self):
        info = SimpleNamespace(
            reward=jnp.array([10, 50, 200, 210, 250, 650, 250, 450, 10, 450], dtype=jnp.float32),
            died=jnp.array([False, False, False, False, False, False, True, True, True, False]),
            ghosts_eaten=jnp.array([0, 0, 1, 1, 1, 2, 1, 1, 0, 0]))
        reward = ppo.training_reward(info, 0.1, 10.0, 0.25)
        np.testing.assert_array_equal(reward, [1, 5, 5, 6, 10, 20, 0, 5, -9, 45])

    def test_actual_mixed_environment_transitions_keep_raw_score(self):
        env = ppo.env
        base = env.reset(jax.random.PRNGKey(1))
        row, col = env.maze.GHOST_HOUSE_EXIT
        base = base.replace(pacman=jnp.array([row, col - 1], dtype=jnp.int32),
                            ghosts=base.ghosts.at[0].set(jnp.array([row, col], dtype=jnp.int32)))
        self.assertTrue(bool(env.legal_actions(base)[env.RIGHT]))
        step = jax.jit(env.step)
        cases = (
            ("normal pellet and combo ghost", 1, env.GHOST_FRIGHTENED, 1, 5, 3, 410, 11.0, False),
            ("power pellet and ghost", 2, env.GHOST_NORMAL, 0, 5, 3, 250, 10.0, False),
            ("power pellet, ghost and nonfinal death", 2, env.GHOST_NORMAL, 0, 1, 3, 250, 0.0, True),
            ("power pellet, ghost and final death", 2, env.GHOST_NORMAL, 0, 1, 1, 250, 0.0, True),
        )
        for name, tile, ghost_state, combo, release, lives, raw, shaped, died in cases:
            with self.subTest(name=name):
                # A release at the exit can kill Pac-Man after he eats the first ghost.
                state = base.replace(
                    pellets=base.pellets.at[row, col].set(tile),
                    pellets_left=base.pellets_left + (base.pellets[row, col] == 0).astype(jnp.int32),
                    ghost_state=base.ghost_state.at[0].set(ghost_state),
                    ghost_release=base.ghost_release.at[1].set(release),
                    frightened_timer=jnp.int32(30 if ghost_state == env.GHOST_FRIGHTENED else 0),
                    combo=jnp.int32(combo), lives=jnp.int32(lives))
                following, info = step(state, env.RIGHT)
                self.assertEqual(int(info.ghosts_eaten), 1)
                self.assertEqual(int(info.pellets_eaten), 1)
                self.assertEqual(bool(info.died), died)
                self.assertEqual(bool(info.terminated), died and lives == 1)
                self.assertEqual(float(info.reward), raw)
                self.assertEqual(float(ppo.training_reward(info, 0.1, 10.0, 0.25)), shaped)
                self.assertEqual(int(following.score - state.score), raw)


class GAETests(unittest.TestCase):
    def advantages(self, transitions, last_value, gamma=0.99, gae_lambda=0.95):
        result = jax.jit(ppo.compute_gae)(
            transitions, jnp.asarray([last_value], dtype=jnp.float32), gamma, gae_lambda)
        return tuple(np.asarray(x)[:, 0] for x in result)

    def test_nonterminal_rollout_boundary_bootstraps_last_value(self):
        advantages, targets = self.advantages(trajectory([2], [5]), 10)
        np.testing.assert_allclose(advantages, [6.9], rtol=1e-6)
        np.testing.assert_allclose(targets, [11.9], rtol=1e-6)

    def test_true_terminal_ignores_next_value(self):
        advantages, targets = self.advantages(trajectory([2], [5], done=[True]), 1000)
        np.testing.assert_allclose(advantages, [-3])
        np.testing.assert_allclose(targets, [2])

    def test_final_safety_cut_uses_pre_reset_value(self):
        transitions = trajectory([0], [5], done=[True], truncated=[True], cut_values=[10])
        advantages, targets = self.advantages(transitions, 999)
        np.testing.assert_allclose(advantages, [4.9], rtol=1e-6)
        np.testing.assert_allclose(targets, [9.9], rtol=1e-6)

    def test_mid_rollout_cut_does_not_use_reset_state_or_leak_new_episode_gae(self):
        first = trajectory([0, 200], [5, 999], done=[True, False],
                           truncated=[True, False], cut_values=[10, 0])
        other = trajectory([0, -500], [5, -999], done=[True, False],
                           truncated=[True, False], cut_values=[10, 0])
        a, _ = self.advantages(first, 20)
        b, _ = self.advantages(other, -200)
        np.testing.assert_allclose(a[0], 4.9, rtol=1e-6)
        np.testing.assert_allclose(a[0], b[0], rtol=1e-6)

    def test_gae_propagates_within_episode_before_a_cut(self):
        transitions = trajectory([1, 0], [2, 5], done=[False, True],
                                 truncated=[False, True], cut_values=[0, 10])
        advantages, _ = self.advantages(transitions, 999)
        np.testing.assert_allclose(advantages, [1 + 0.99 * 5 - 2 + 0.99 * 0.95 * 4.9, 4.9], rtol=1e-6)

    def test_true_terminal_breaks_new_episode_trace(self):
        transitions = trajectory([2, 200], [5, 999], done=[True, False])
        advantages, _ = self.advantages(transitions, 1000)
        np.testing.assert_allclose(advantages[0], -3)

    def test_nonfinal_life_loss_remains_nonterminal_for_value(self):
        # A lost life is not a reset boundary until env.info.terminated is true.
        advantages, _ = self.advantages(trajectory([0], [5], done=[False]), 10)
        np.testing.assert_allclose(advantages, [4.9], rtol=1e-6)


class DiagnosticsTests(unittest.TestCase):
    def test_episode_metrics_separate_game_over_stall_and_time_limit(self):
        states = SimpleNamespace(
            score=jnp.array([111, 200, 300, 400]), level=jnp.array([2, 1, 2, 1]),
            pellets_left=jnp.array([6, 10, 20, 30]), lives=jnp.array([2, 0, 2, 1]),
            step=jnp.array([2, 5, 6, 7]))
        info = SimpleNamespace(
            terminated=jnp.array([False, True, True, True]),
            truncated=jnp.array([False, False, True, True]),
            stalled=jnp.array([False, False, True, False]),
            died=jnp.array([True, True, False, False]),
            level_cleared=jnp.array([False, False, True, False]))
        step = ppo.collect_step_metrics(states, info)
        metrics = ppo.aggregate_episode_metrics(jax.tree.map(lambda x: x[None], step))
        for key, expected in {"episodios": 3, "muertes": 2, "partidas_perdidas": 1,
                              "cortes_sin_comer": 1, "cortes_limite_pasos": 1,
                              "niveles_superados": 1, "nivel_maximo": 2,
                              "retorno": 300, "puntos_restantes": 20,
                              "vidas_restantes": 1, "pasos_partida": 6}.items():
            self.assertAlmostEqual(float(metrics[key]), expected, places=5, msg=key)

    def test_actual_evaluator_identifies_external_cap_without_false_game_over(self):
        legal_action = lambda state, key: jnp.argmax(ppo.env.legal_actions(state)).astype(jnp.int32)
        with mock.patch.object(ppo, "politica", return_value=legal_action):
            result = ppo.evaluar_detallado({}, jax.random.PRNGKey(2), 2, max_pasos=1)
        self.assertTrue(np.asarray(result["corte_limite_evaluacion"]).all())
        self.assertFalse(np.asarray(result["terminada"]).any())
        self.assertFalse(np.asarray(result["corte_sin_comer"]).any())
        np.testing.assert_array_equal(result["muertes"], [0, 0])
        np.testing.assert_array_equal(result["vidas_restantes"], [ppo.env.START_LIVES] * 2)

    def test_evaluar_preserves_three_array_interface(self):
        data = evaluation_data()
        with mock.patch.object(ppo, "evaluar_detallado", return_value=data):
            result = ppo.evaluar({}, jax.random.PRNGKey(0), 4)
        self.assertEqual(len(result), 3)
        for value, key in zip(result, ("puntaje", "nivel", "terminada")):
            np.testing.assert_array_equal(value, data[key])

    def test_results_preserve_history_and_persist_training_and_evaluation_diagnostics(self):
        metrics = {"episodios": np.array([1, 0]), "retorno": np.array([50.0, np.nan]),
                   "nivel": np.array([1.0, np.nan]), "entropia": np.array([0.2, 0.1]),
                   "perdida_actor": np.zeros(2), "perdida_valor": np.zeros(2),
                   "muertes": np.array([3, 1]), "partidas_perdidas": np.array([1, 0]),
                   "cortes_sin_comer": np.zeros(2, dtype=int),
                   "cortes_limite_pasos": np.zeros(2, dtype=int),
                   "niveles_superados": np.array([0, 1]), "nivel_maximo": np.array([1, 2]),
                   "puntos_restantes": np.array([200.0, np.nan]),
                   "vidas_restantes": np.array([0.0, np.nan]),
                   "pasos_partida": np.array([50.0, np.nan])}
        config = dict(ppo.CONFIG_BASE, TOTAL_TIMESTEPS=17, NUM_ENVS=2, NUM_STEPS=4, EVAL_EPISODES=4,
                      DEATH_PENALTY=10.0)
        out = {"params": {}, "metrics": metrics}
        with tempfile.TemporaryDirectory() as root, \
                mock.patch.object(ppo, "RAIZ", root), \
                mock.patch.object(ppo, "datetime") as fixed_clock, \
                mock.patch.object(ppo, "evaluar_detallado", return_value=evaluation_data()):
            fixed_clock.now.return_value.strftime.return_value = "2026-11-10_000000"
            first, summary = ppo.guardar_resultados(config, out, 0, 1.0)
            marker = Path(first) / "keep.txt"
            marker.write_text("previous run", encoding="utf-8")
            second, _ = ppo.guardar_resultados(config, out, 0, 1.0)
            self.assertNotEqual(first, second)
            self.assertIn("_death10_", Path(first).name)
            saved_config = json.loads((Path(first) / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_config["DEATH_PENALTY"], 10.0)
            self.assertEqual(marker.read_text(encoding="utf-8"), "previous run")
            saved = json.loads((Path(first) / "resumen.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, summary)
            self.assertEqual(saved["pasos_entrenamiento_reales"], 16)
            self.assertEqual(saved["pasos_por_segundo"], 16)
            self.assertEqual(saved["diagnostico_entrenamiento"]["muertes"], 4)
            self.assertEqual(saved["diagnostico_entrenamiento"]["nivel_maximo"], 2)
            self.assertEqual(saved["diagnostico_entrenamiento"]["puntos_restantes_medios"], 200)
            for mode in ("eval_greedy", "eval_estocastica"):
                self.assertEqual(saved[mode]["partidas_terminadas"], 1)
                self.assertEqual(saved[mode]["corte_sin_comer"], 1)
                self.assertEqual(saved[mode]["corte_limite_entorno"], 1)
                self.assertEqual(saved[mode]["corte_limite_evaluacion"], 1)
                self.assertEqual(saved[mode]["partidas_nivel_2"], 1)
            with (Path(first) / "metricas.csv").open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames[:5], ["algoritmo", "semilla", "pasos_entorno", "puntaje", "partidas"])
                self.assertIn("puntos_restantes", reader.fieldnames)
            with (Path(first) / "evaluacion.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 8)
                self.assertEqual(rows[0]["puntos_restantes"], "200")
            with np.load(Path(first) / "metricas.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["muertes"], [3, 1])


if __name__ == "__main__":
    unittest.main()
