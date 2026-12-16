"""Public PopArt/native-runner regressions; bounded CPU only, retained outside scratch."""
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from ppo import episodic_life_experiment as episodic
from ppo import ppo_pacman as baseline

SCRATCH_PATHS = []


class PopArtTests(unittest.TestCase):
    def setUp(self):
        self.pop = importlib.import_module('experiments.popart20m_5704d8cb.popart_core')

    def assert_bits(self, a, b):
        left, right = jax.tree.leaves(a), jax.tree.leaves(b)
        self.assertEqual(len(left), len(right))
        for x, y in zip(left, right):
            x, y = np.asarray(x), np.asarray(y)
            self.assertEqual((x.shape, x.dtype, x.tobytes()), (y.shape, y.dtype, y.tobytes()))

    def config(self, **changes):
        result = dict(baseline.CONFIG_BASE, TOTAL_TIMESTEPS=8, NUM_ENVS=2, NUM_STEPS=2,
            UPDATE_EPOCHS=1, NUM_MINIBATCHES=1, ENT_COEF=.01, DEATH_PENALTY=0., GHOST_REWARD_SCALE=1.,
            SEED=0, EVAL_SEED=1000, EVAL_EPISODES=2, EVAL_MAX_PASOS=3,
            POPART_ENABLED=True, POPART_BETA=.001, POPART_STD_MIN=1e-4, POPART_STD_MAX=1e6,
            POPART_ADAM_MOMENTS='unchanged', POPART_ADAPTER_SHA256=self.pop.adapter_sha256())
        result.update(changes)
        return result

    def toy(self):
        params = {'params': {'Dense_3': {'kernel': jnp.array([[.5], [-.2]]), 'bias': jnp.array([.3])},
                             'Dense_1': {'kernel': jnp.arange(8, dtype=jnp.float32).reshape(2, 4)},
                             'trunk': {'kernel': jnp.array([1., 2.])}}}
        return self.pop.PopArtTrainState.create(apply_fn=lambda *args: None, params=params, tx=optax.adam(.01),
            popart_mu=jnp.float32(0), popart_nu=jnp.float32(1), popart_sigma=jnp.float32(1), popart_updates=jnp.int32(0))

    def test_head_compensation_preserves_raw_values_and_actor_trunk_bytes(self):
        old = self.toy().replace(popart_mu=jnp.float32(2), popart_sigma=jnp.float32(3), popart_nu=jnp.float32(13))
        new = self.pop.update_popart(old, jnp.array([-5., 9., 20.]), beta=.2)
        features = np.array([[1., 2.], [-3., 4.], [.1, -.2]], np.float32)
        def value(state):
            head = state.params['params']['Dense_3']
            return np.asarray(state.popart_sigma) * (features @ np.asarray(head['kernel']) + np.asarray(head['bias'])) + np.asarray(state.popart_mu)
        np.testing.assert_allclose(value(new), value(old), rtol=2e-6, atol=2e-6)
        for name in ('Dense_1', 'trunk'):
            self.assert_bits(new.params['params'][name], old.params['params'][name])

    def test_ema_is_once_per_batch_mean_with_bounds_initialization_stop_gradient(self):
        state = self.toy()
        self.assertEqual((float(state.popart_mu), float(state.popart_nu), float(state.popart_sigma), int(state.popart_updates)), (0, 1, 1, 0))
        targets = jnp.array([2., 4.])
        updated = self.pop.update_popart(state, targets, beta=.1)
        repeated = self.pop.update_popart(state, jnp.tile(targets, 16), beta=.1)
        self.assert_bits(updated, repeated)
        self.assertAlmostEqual(float(updated.popart_mu), .3, places=6)
        self.assertAlmostEqual(float(updated.popart_nu), 1.9, places=6)
        self.assertAlmostEqual(float(updated.popart_sigma), np.sqrt(1.81), places=6)
        self.assertEqual(int(updated.popart_updates), 1)
        low = self.pop.update_popart(state, jnp.array([5., 5.]), beta=1.)
        high = self.pop.update_popart(state, jnp.array([-1e9, 1e9]), beta=1.)
        self.assertAlmostEqual(float(low.popart_sigma), 1e-4, places=9)
        self.assertEqual(float(high.popart_sigma), 1e6)
        gradient = jax.grad(lambda t: self.pop.update_popart(state, t).popart_mu)(targets)
        np.testing.assert_array_equal(gradient, np.zeros(2))
        for options in ({'beta': 0.}, {'beta': float('nan')}, {'std_min': 0.}, {'std_min': 2., 'std_max': 1.}):
            with self.assertRaises(ValueError):
                self.pop.isolated_modules(**options)

    def test_normalized_clipping_matches_raw_units_using_new_statistics(self):
        prediction = jnp.array([4., -2.])
        old_raw, targets = jnp.array([12., 7.]), jnp.array([20., -8.])
        mu, sigma = 10., 3.
        actual = self.pop.normalized_value_loss(prediction, old_raw, targets, mu, sigma, .2)
        raw = sigma * prediction + mu
        clipped = old_raw + jnp.clip(raw - old_raw, -.2, .2)
        expected = .5 * jnp.maximum((raw - targets)**2, (clipped - targets)**2).mean() / sigma**2
        self.assertAlmostEqual(float(actual), float(expected), places=5)

    def test_native_raw_bootstraps_gae_terminal_truncation_and_nonfinal_life(self):
        core, runner = self.pop.isolated_modules()
        config, init, advance = runner.prepare_runner(self.config(TOTAL_TIMESTEPS=6, NUM_ENVS=3), 1)
        state = jax.jit(init)(jax.random.PRNGKey(0))
        params = dict(state[0].params)
        params['params'] = dict(params['params'])
        params['params']['Dense_3'] = dict(kernel=jnp.zeros_like(params['params']['Dense_3']['kernel']), bias=jnp.array([2.]))
        train = state[0].replace(params=params, popart_mu=jnp.float32(10), popart_sigma=jnp.float32(3), popart_nu=jnp.float32(109))
        envs = state[1]
        states = [jax.tree.map(lambda x: x[i], envs) for i in range(3)]
        states[0] = states[0].replace(step=jnp.int32(99999))
        for i, lives in ((1, 1), (2, 3)):
            flat = states[i].pacman[0] * core.env.W + states[i].pacman[1]
            neighbors = jnp.asarray(core.env.maze.NEIGHBOR_FLAT)[flat]
            neighbors = jnp.where(neighbors >= 0, neighbors, neighbors.max())
            states[i] = states[i].replace(lives=jnp.int32(lives), ghosts=jnp.stack((neighbors // core.env.W, neighbors % core.env.W), -1),
                ghost_state=jnp.ones(4, jnp.int32))
        envs = jax.tree.map(lambda *x: jnp.stack(x), *states)
        captured = []
        original = core.compute_gae
        def record(transitions, last_value, gamma, lam):
            advantage, targets = original(transitions, last_value, gamma, lam)
            jax.debug.callback(lambda *values: captured.append(tuple(np.array(v) for v in values)),
                transitions.value, transitions.cut_value, transitions.reward, transitions.done, transitions.truncated, last_value, targets)
            return advantage, targets
        core.compute_gae = record
        _, metrics = jax.block_until_ready(jax.jit(lambda s: advance(s, 1))((train, envs, state[2])))
        self.assertEqual(len(captured), 1)
        values, cut, rewards, done, truncated, last, targets = captured[0]
        np.testing.assert_array_equal(values, np.full((2, 3), 16.))
        np.testing.assert_array_equal(last, np.full(3, 16.))
        np.testing.assert_array_equal(done[0], [True, True, True])
        np.testing.assert_array_equal(truncated[0], [True, False, False])
        self.assertEqual(float(cut[0, 0]), 16.)
        self.assertAlmostEqual(float(targets[0, 0]), float(rewards[0, 0]) + .99 * 16, places=5)
        np.testing.assert_allclose(targets[0, 1:], rewards[0, 1:], rtol=0, atol=1e-6)
        self.assertTrue(np.isfinite(np.asarray(metrics['perdida_valor'])).all())

    def test_compensation_keeps_adam_and_step_while_native_updates_count_once(self):
        old = self.toy()
        changed = self.pop.update_popart(old, jnp.array([20., -5.]))
        self.assert_bits((changed.opt_state, changed.step), (old.opt_state, old.step))
        core, runner = self.pop.isolated_modules()
        cfg, init, advance = runner.prepare_runner(self.config(UPDATE_EPOCHS=4, NUM_MINIBATCHES=4), 1)
        state = jax.jit(init)(jax.random.PRNGKey(0))
        state, metrics = jax.block_until_ready(jax.jit(lambda s: advance(s, 2))(state))
        self.assertEqual((int(state[0].popart_updates), int(state[0].step)), (2, 32))
        np.testing.assert_allclose(metrics['normalized_value_clip_epsilon'], .2 / metrics['popart_sigma'], rtol=1e-6)
        for key in ('perdida_valor', 'raw_equivalent_value_loss', 'total_grad_norm', 'global_clip_factor', 'popart_sigma'):
            self.assertTrue(np.isfinite(np.asarray(metrics[key])).all(), key)
        np.testing.assert_allclose(metrics['raw_equivalent_value_loss'], metrics['perdida_valor'] * metrics['popart_sigma']**2, rtol=2e-6)
        with self.assertRaises(ValueError):
            core.make_runner(self.config(POPART_BETA=.1))

    def test_disabled_native_cpu_baseline_is_bitwise_identical(self):
        original, _ = episodic.isolated_modules(True)
        disabled, _ = self.pop.isolated_modules(enabled=False)
        cfg = self.config(POPART_ENABLED=False)
        old_init, old_advance = original.make_runner(dict(cfg))
        new_init, new_advance = disabled.make_runner(dict(cfg))
        a, b = jax.jit(old_init)(jax.random.PRNGKey(0)), jax.jit(new_init)(jax.random.PRNGKey(0))
        self.assertFalse(hasattr(b[0], 'popart_mu'))
        a, am = jax.block_until_ready(jax.jit(lambda s: old_advance(s, 2))(a))
        b, bm = jax.block_until_ready(jax.jit(lambda s: new_advance(s, 2))(b))
        self.assert_bits((a[0].params, a[0].opt_state, a[1], a[2], am), (b[0].params, b[0].opt_state, b[1], b[2], bm))

    def test_checkpoint_resume_stats_rejection_and_final_export_is_raw(self):
        core, runner = self.pop.isolated_modules()
        cfg, init, advance = runner.prepare_runner(self.config(), 1)
        template = jax.jit(init)(jax.random.PRNGKey(0))
        expected, _ = jax.block_until_ready(jax.jit(lambda s: advance(s, 2))(template))
        scratch = Path(tempfile.mkdtemp(prefix='pacman_popart_t1_'))
        SCRATCH_PATHS.append(str(scratch))
        print(f'RETAINED_SCRATCH={scratch}', flush=True)
        run = scratch / 'run'
        with mock.patch.object(runner, 'save_evaluation', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                runner.run_experiment(run, self.config(), updates_per_checkpoint=1)
        first = (run / 'checkpoints/checkpoint_000001.msgpack').read_bytes()
        runner.run_experiment(run, self.config(), resume=True, updates_per_checkpoint=1)
        self.assertEqual((run / 'checkpoints/checkpoint_000001.msgpack').read_bytes(), first)
        path = run / 'checkpoints/checkpoint_000002.msgpack'
        actual, _ = runner.load_checkpoint(path, template, cfg, 2)
        self.assert_bits((actual[0].params, actual[0].opt_state, actual[0].popart_mu, actual[0].popart_nu,
            actual[0].popart_sigma, actual[0].popart_updates, actual[1], actual[2]),
            (expected[0].params, expected[0].opt_state, expected[0].popart_mu, expected[0].popart_nu,
             expected[0].popart_sigma, expected[0].popart_updates, expected[1], expected[2]))
        raw, metadata = self.pop.raw_params_from_checkpoint(path)
        self.assertEqual(metadata['popart_updates'], 2)
        self.assert_bits(raw, self.pop.to_raw_params(actual[0]))
        exported = serialization.msgpack_restore((run / 'params.msgpack').read_bytes())
        self.assert_bits(exported, raw)
        payload = serialization.msgpack_restore(path.read_bytes())
        payload['runner']['0']['popart_updates'] = np.int32(1)
        bad = scratch / 'bad_count.msgpack'
        bad.write_bytes(serialization.msgpack_serialize(payload))
        with self.assertRaises(ValueError):
            runner.load_checkpoint(bad, template, cfg, 2)
        with self.assertRaises(ValueError):
            self.pop.raw_params_from_checkpoint(bad)
        payload['runner']['0']['popart_updates'] = np.int32(2)
        payload['runner']['0']['popart_sigma'] = np.float32(float('nan'))
        invalid = scratch / 'nonfinite.msgpack'
        invalid.write_bytes(serialization.msgpack_serialize(payload))
        with self.assertRaises(ValueError):
            self.pop.raw_params_from_checkpoint(invalid)

    def test_raw_head_actor_and_original_normal_evaluation_match(self):
        core, runner = self.pop.isolated_modules()
        cfg, init, _ = runner.prepare_runner(self.config(), 1)
        state = jax.jit(init)(jax.random.PRNGKey(0))
        train = self.pop.update_popart(state[0], jnp.array([-8., 10., 30.]), beta=.2)
        raw = self.pop.to_raw_params(train)
        env = jax.tree.map(lambda x: x[0], state[1])
        network = core.ActorCritic(core.NUM_ACCIONES)
        old_pi, z = network.apply(train.params, core.env.observe(env), core.env.legal_actions(env))
        new_pi, value = network.apply(raw, core.env.observe(env), core.env.legal_actions(env))
        self.assert_bits(old_pi.probs, new_pi.probs)
        np.testing.assert_allclose(value, self.pop.raw_value(z, train), rtol=2e-6, atol=2e-6)
        expected = baseline.evaluar_detallado(raw, jax.random.PRNGKey(1000), 3, greedy=True, max_pasos=4)
        actual = core.evaluar_detallado(raw, jax.random.PRNGKey(1000), 3, greedy=True, max_pasos=4)
        self.assert_bits(actual, expected)


if __name__ == '__main__':
    unittest.main()
