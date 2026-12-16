"""Checks for the isolated no-search policy."""
import unittest
from unittest.mock import Mock

import jax
import jax.numpy as jnp

from experimentos.gumbel.gumbel_comparacion import directa
from agentes.gumbel.config import Config


class DirectPolicyTest(unittest.TestCase):
    def test_select_best_legal_action_and_ignore_rng(self):
        api = Mock(jax=jax)
        api.search.evaluate.return_value = (
            jnp.array([[-1e9, 3., 7., -1e9]]), jnp.array([99.]),
            jnp.array([[False, True, True, False]]))
        act = directa.policy(api, Config(), object())
        for seed in (0, 1):
            self.assertEqual(int(act(jnp.ones(3), jax.random.PRNGKey(seed))), 2)
        api.search.make_search_fn.assert_not_called()
        api.search.make_policy_fn.assert_not_called()

    def test_reject_nonfinite_or_illegal_argmax(self):
        for logits in [[float('nan'), 0., -1., -2.], [2., 0., -1., -2.]]:
            api = Mock(jax=jax)
            api.search.evaluate.return_value = (
                jnp.array([logits]), jnp.zeros(1), jnp.array([[False, True, True, False]]))
            act = directa.policy(api, Config(), object())
            self.assertEqual(int(act(jnp.ones(3), None)), -1)


if __name__ == '__main__':
    unittest.main()
