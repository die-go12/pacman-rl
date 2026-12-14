import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from ppo import checkpointed_ppo as checkpointed
from ppo import ppo_pacman as ppo


class PPODiagnosticsTests(unittest.TestCase):
    def test_unchanged_policy_has_zero_kl_and_clip_fraction(self):
        kl, fraction = jax.jit(ppo.policy_diagnostics)(jnp.zeros(4), jnp.ones(4), 0.2)
        self.assertEqual(float(kl), 0.0)
        self.assertEqual(float(fraction), 0.0)

    def test_known_ratios_report_finite_kl_and_clipping(self):
        ratio = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float32)
        kl, fraction = jax.jit(ppo.policy_diagnostics)(jnp.log(ratio), ratio, 0.2)
        expected = np.mean((np.asarray(ratio) - 1.0) - np.log(np.asarray(ratio)))
        self.assertTrue(np.isfinite(float(kl)))
        self.assertTrue(np.isfinite(float(fraction)))
        self.assertAlmostEqual(float(kl), float(expected), places=6)
        self.assertAlmostEqual(float(fraction), 2.0 / 3.0, places=6)

    def test_explained_variance_uses_old_values_and_all_rollout_elements(self):
        targets = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        evaluate = jax.jit(ppo.explained_variance)
        self.assertEqual(float(evaluate(targets, targets)), 1.0)
        self.assertEqual(float(evaluate(targets, jnp.zeros_like(targets))), 0.0)
        self.assertEqual(float(evaluate(targets, 5.0 - targets)), -3.0)

    def test_constant_targets_have_explicitly_undefined_explained_variance(self):
        result = jax.jit(ppo.explained_variance)(jnp.ones(4), jnp.arange(4, dtype=jnp.float32))
        self.assertTrue(np.isnan(float(result)))

    @unittest.skipUnless(os.environ.get("PPO_BASELINE_SOURCE"),
                         "Set PPO_BASELINE_SOURCE to a saved pre-diagnostics source for bitwise regression.")
    def test_logging_preserves_prechange_runner_bits_and_checkpoint_persists_diagnostics(self):
        source = Path(os.environ["PPO_BASELINE_SOURCE"]).read_text(encoding="utf-8")
        baseline = types.ModuleType("_ppo_before_diagnostics")
        baseline.__file__ = ppo.__file__
        config = dict(ppo.CONFIG_BASE, TOTAL_TIMESTEPS=16, NUM_ENVS=2, NUM_STEPS=4,
                      UPDATE_EPOCHS=2, NUM_MINIBATCHES=2, ENT_COEF=0.01)
        with mock.patch.dict(sys.modules, {baseline.__name__: baseline}):
            exec(compile(source, ppo.__file__, "exec"), baseline.__dict__)
            self.assertFalse(hasattr(baseline, "policy_diagnostics"))
            old_config, new_config = dict(config), dict(config)
            old_initialize, old_advance = baseline.make_runner(old_config)
            new_initialize, new_advance = ppo.make_runner(new_config)
            with mock.patch.object(ppo.env, "MAX_STEPS", 3):
                old_runner = jax.jit(old_initialize)(jax.random.PRNGKey(0))
                new_runner = jax.jit(new_initialize)(jax.random.PRNGKey(0))
                old_runner, old_metrics = jax.block_until_ready(jax.jit(lambda s: old_advance(s, 2))(old_runner))
                new_runner, new_metrics = jax.block_until_ready(jax.jit(lambda s: new_advance(s, 2))(new_runner))

        self.assertEqual(old_config, new_config)
        self.assertEqual(set(new_metrics) - set(old_metrics),
                         {"approx_kl", "clip_fraction", "explained_variance"})

        def assert_same_bits(actual, expected):
            actual, expected = np.asarray(actual), np.asarray(expected)
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.tobytes(), expected.tobytes())

        # Include Adam state, step counter, compact environments and PRNG, not just inference parameters.
        old_leaves = jax.tree.leaves((old_runner[0].params, old_runner[0].opt_state,
                                     old_runner[0].step, old_runner[1], old_runner[2]))
        new_leaves = jax.tree.leaves((new_runner[0].params, new_runner[0].opt_state,
                                     new_runner[0].step, new_runner[1], new_runner[2]))
        self.assertEqual(len(old_leaves), len(new_leaves))
        for actual, expected in zip(new_leaves, old_leaves):
            assert_same_bits(actual, expected)
        for key in old_metrics:
            with self.subTest(metric=key):
                assert_same_bits(new_metrics[key], old_metrics[key])
        for key in ("approx_kl", "clip_fraction", "explained_variance"):
            self.assertTrue(np.isfinite(np.asarray(new_metrics[key])).all(), key)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.msgpack"
            checkpointed.save_checkpoint(path, new_runner, new_config, updates=2, seconds=0.0, metrics=new_metrics)
            saved = serialization.msgpack_restore(path.read_bytes())["metrics"]
        for key in ("approx_kl", "clip_fraction", "explained_variance"):
            assert_same_bits(saved[key], new_metrics[key])


if __name__ == "__main__":
    unittest.main()
