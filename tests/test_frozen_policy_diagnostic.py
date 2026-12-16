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

from ppo import frozen_policy_diagnostic as diagnostic
from ppo import ppo_pacman as ppo


class FrozenPolicyDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = ppo.env.reset(jax.random.PRNGKey(0))
        cls.params = diagnostic.NETWORK.init(jax.random.PRNGKey(7),
            ppo.env.observe(state), ppo.env.legal_actions(state))

    def test_actual_evaluator_matches_every_game_for_greedy_and_stochastic_rng(self):
        for greedy in (True, False):
            with self.subTest(greedy=greedy):
                actual = diagnostic.evaluate_frozen(self.params, episodes=4, max_steps=48, greedy=greedy)
                expected = ppo.evaluar_detallado(self.params, jax.random.PRNGKey(1000), 4,
                                                greedy=greedy, max_pasos=48)
                self.assertEqual(set(actual["metrics"]), set(expected))
                for key in expected:
                    np.testing.assert_array_equal(actual["metrics"][key], expected[key], err_msg=key)
        _, reset_key = jax.random.split(jax.random.PRNGKey(1000))
        np.testing.assert_array_equal(diagnostic.evaluation_keys(1000, 4), jax.random.split(reset_key, 4))

    def test_bounded_storage_has_no_step_or_dense_observation_history(self):
        small = diagnostic.evaluate_frozen(self.params, episodes=2, max_steps=3)
        larger = diagnostic.evaluate_frozen(self.params, episodes=2, max_steps=7)
        self.assertEqual(jax.tree.structure(small), jax.tree.structure(larger))
        self.assertEqual([x.shape for x in jax.tree.leaves(small)], [x.shape for x in jax.tree.leaves(larger)])
        self.assertEqual(small["final_states"].pellets.shape, (2, 31, 28))
        self.assertEqual(small["last_fatal_prestates"].pellets.shape, (2, 31, 28))
        self.assertEqual(small["death_records"]["step"].shape, (2, 3))
        self.assertLess(sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(small)), 30_000)
        self.assertTrue(np.isfinite(np.asarray(small["metrics"]["puntaje"])).all())

    def test_death_records_capture_real_fatal_prestates_and_counterfactuals(self):
        reset = ppo.env.reset
        def fatal_reset(key):
            state = reset(key)
            flat = state.pacman[0] * ppo.env.W + state.pacman[1]
            neighbors = jnp.asarray(ppo.env.maze.NEIGHBOR_FLAT)[flat]
            first = jnp.max(neighbors)
            neighbors = jnp.where(neighbors >= 0, neighbors, first)
            ghosts = jnp.stack((neighbors // ppo.env.W, neighbors % ppo.env.W), axis=-1)
            return state.replace(lives=jnp.int32(1), ghosts=ghosts,
                                 ghost_state=jnp.full(4, ppo.env.GHOST_NORMAL, jnp.int32))
        with mock.patch.object(ppo.env, "reset", side_effect=fatal_reset):
            result = diagnostic.evaluate_frozen(self.params, episodes=2, max_steps=1)
            early = diagnostic.evaluate_frozen(self.params, episodes=2, max_steps=9)
            reference = ppo.evaluar_detallado(self.params, jax.random.PRNGKey(1000), 2, max_pasos=9)
            for key in reference:
                np.testing.assert_array_equal(early["metrics"][key], reference[key], err_msg=f"early stop: {key}")
        result = jax.device_get(result)
        self.assertTrue(result["fatal_mask"].all())
        self.assertEqual(np.count_nonzero(result["death_records"]["step"] >= 0), 2)
        records = result["death_records"]
        np.testing.assert_array_equal(records["lives_before"][:, 2], [1, 1])
        np.testing.assert_array_equal(records["lives_after"][:, 2], [0, 0])
        np.testing.assert_array_equal(records["step"][:, 2], [1, 1])
        self.assertTrue(np.isfinite(records["chosen_probability"][:, 2]).all())
        self.assertTrue(((records["chosen_probability"][:, 2] > 0) & (records["chosen_probability"][:, 2] <= 1)).all())
        outcomes = diagnostic.fatal_counterfactuals(result["last_fatal_prestates"], result["fatal_mask"])
        for game in range(2):
            action = records["action"][game, 2]
            self.assertTrue(bool(outcomes["legal"][game, action]))
            self.assertTrue(bool(outcomes["died"][game, action]))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "saved"
            diagnostic.save_mode(folder, 0, "greedy", result)
            with np.load(folder / "compact.npz", allow_pickle=False) as data:
                self.assertEqual(data["fatal_before_pellets"].shape, (2, 31, 28))
                self.assertEqual(data["death_step"].shape, (2, 3))
            self.assertIn("globalmente segura", json.loads((folder / "counterfactual_scope.json").read_text())["note"])
            summary = json.loads((folder / "death_summary.json").read_text())
            self.assertEqual(summary["last_life_deaths"], 2)
            self.assertEqual(summary["last_life_deaths_with_legal_one_step_non_dying_action"], 0)

    def test_failure_heatmap_excludes_cleared_levels_and_coverage_caps_at_100(self):
        states = jax.vmap(ppo.env.reset)(diagnostic.evaluation_keys(1000, 2))
        states = states.replace(level=jnp.array([1, 2]), pellets_left=jnp.array([10, ppo.env.TOTAL_PELLETS]))
        heatmap, count = diagnostic.failure_heatmap(states)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(heatmap, np.asarray(states.pellets[0]) > 0)
        metrics = {k: np.asarray(v) for k, v in diagnostic.final_metrics(states).items()}
        summary = diagnostic.checkpointed.summarize_evaluation(metrics)
        expected = (100 * (ppo.env.TOTAL_PELLETS - 10) / ppo.env.TOTAL_PELLETS + 100) / 2
        self.assertAlmostEqual(summary["tablero_completado_pct"], expected)

    def test_strict_greedy_verification_catches_per_game_swaps_and_missing_flags(self):
        cached = dict(partidas={"puntaje": [1, 2], "pasos": [3, 4], "corte_limite_evaluacion": [True, False]})
        actual = {k: np.asarray(v) for k, v in cached["partidas"].items()}
        self.assertTrue(diagnostic.verify_greedy(actual, cached)["verified"])
        with self.assertRaisesRegex(ValueError, "per game: puntaje"):
            diagnostic.verify_greedy(dict(actual, puntaje=np.array([2, 1])), cached)
        with self.assertRaisesRegex(ValueError, "fields differ"):
            diagnostic.verify_greedy({"puntaje": actual["puntaje"]}, cached)

    def test_nearest_pellet_distance_uses_maze_graph_and_returns_none_when_empty(self):
        state = ppo.env.reset(jax.random.PRNGKey(0))
        empty = state.replace(pellets=jnp.zeros_like(state.pellets))
        self.assertIsNone(diagnostic.nearest_pellet_distance(empty))
        here = empty.replace(pellets=empty.pellets.at[tuple(np.asarray(empty.pacman))].set(1))
        self.assertEqual(diagnostic.nearest_pellet_distance(here), 0)

    def test_sources_inputs_and_existing_output_are_protected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "keep.txt"
            marker.write_text("old")
            with self.assertRaises(FileExistsError):
                diagnostic.run_diagnostic(root)
            self.assertEqual(marker.read_text(), "old")
            manifest = dict(source_sha256={"agentes/ppo/frozen_policy_diagnostic.py": diagnostic.digest(Path(diagnostic.__file__))},
                            input_sha256={str(marker): diagnostic.digest(marker)})
            diagnostic.verify_inputs(manifest)
            marker.write_text("changed")
            with self.assertRaisesRegex(ValueError, "preserved input changed"):
                diagnostic.verify_inputs(manifest)
        for episode_count, cap in ((0, 1), (1, 0)):
            with self.assertRaises(ValueError):
                diagnostic.evaluate_frozen(self.params, episodes=episode_count, max_steps=cap)


if __name__ == "__main__":
    unittest.main()
