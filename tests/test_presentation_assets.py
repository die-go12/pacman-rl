"""Focused replay/evidence contracts; no training or video rendering."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from pacman_az import env
from ppo.presentation_assets import (
    alternative_outcomes, evaluation_keys, new_output, policy_for_frame, safe_actions, validate_replay,
)


class PresentationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.final = SimpleNamespace(
            score=np.array([100, 300]), step=np.array([12, 20]),
            level=np.array([1, 1]), terminated=np.array([True, True]))
        self.summary = {"eval_greedy": {"puntaje_medio": 200., "puntaje_std": 100.,
                                      "puntaje_max": 300., "nivel_medio": 1.}}

    def test_keys_match_existing_evaluation_reset_order(self):
        _, reset_key = jax.random.split(jax.random.PRNGKey(1000))
        np.testing.assert_array_equal(evaluation_keys(), jax.random.split(reset_key, 64))
        self.assertEqual(len(np.unique(np.asarray(evaluation_keys()), axis=0)), 64)

    def test_illegal_action_is_not_a_safe_alternative(self):
        result = safe_actions([[True, False, True, False]], [[True, False, False, False]])
        np.testing.assert_array_equal(result, [[False, False, True, False]])

    def test_terminal_placeholder_is_not_presented_as_actor_probabilities(self):
        segment = SimpleNamespace(T=2, policy=np.array([[[.8, .2, 0., 0.], [0., 0., 0., 0.]]]))
        np.testing.assert_array_equal(policy_for_frame(segment, 0), [.8, .2, 0., 0.])
        self.assertIsNone(policy_for_frame(segment, 1))

    def test_saved_aggregate_and_per_game_metrics_match(self):
        validate_replay(self.final, self.summary, [
            {"puntaje": "100", "pasos": "12"}, {"puntaje": "300", "pasos": "20"}])

    def test_incomplete_replay_is_rejected(self):
        self.final.terminated[0] = False
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            validate_replay(self.final, self.summary)

    def test_mismatched_aggregate_is_rejected(self):
        self.final.score[0] += 10
        with self.assertRaisesRegex(ValueError, "differs"):
            validate_replay(self.final, self.summary)

    def test_mismatched_game_lengths_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "pasos"):
            validate_replay(self.final, self.summary, [
                {"puntaje": "100", "pasos": "11"}, {"puntaje": "300", "pasos": "20"}])

    def test_counterfactual_reproduces_collision_and_legal_escape(self):
        state = env.reset(jax.random.PRNGKey(9)).replace(
            pacman=jnp.array([9, 21], dtype=jnp.int32),
            ghosts=jnp.array([[8, 21], [14, 13], [14, 11], [14, 15]], dtype=jnp.int32),
            ghost_state=jnp.array([env.GHOST_NORMAL, 0, 0, 0], dtype=jnp.int32))
        batch = jax.tree.map(lambda x: x[None], state)
        legal, died, rewards = jax.device_get(alternative_outcomes(batch))
        _, observed = env.step(state, env.UP)
        self.assertTrue(bool(observed.died))
        self.assertEqual(bool(died[0, env.UP]), bool(observed.died))
        self.assertEqual(float(rewards[0, env.UP]), float(observed.reward))
        self.assertTrue(bool(safe_actions(legal, died)[0, env.DOWN]))

    def test_output_collision_does_not_overwrite_existing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "evidence"
            new_output(folder)
            marker = folder / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                new_output(folder)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
