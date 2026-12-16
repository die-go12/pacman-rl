"""Deterministic CPU tests; no real pilot rollouts or production output."""
import importlib
from pathlib import Path
import tempfile
import unittest

TEMP = Path("/mnt/c/Temp") if Path("/mnt/c/Temp").exists() else Path("C:/Temp")
SCRATCH = Path(tempfile.mkdtemp(prefix="pacman-paired-tests-", dir=TEMP))
print(f"RETAINED_SCRATCH={SCRATCH}", flush=True)


def arrays(games=5):
    import numpy as np
    shape = (games, 3, 32)
    return dict(mask=np.ones((games, 3), bool), valid=np.ones(shape, bool),
        event_level=np.full(shape, 3, np.int32),
        event_lives=np.broadcast_to(np.array([3, 2, 1])[None, :, None], shape).copy(),
        event_legal=np.broadcast_to([True, True, True, False], shape + (4,)).copy(),
        event_probabilities=np.broadcast_to([.8, .1, .1, 0], shape + (4,)).copy(),
        event_action=np.zeros(shape, np.int32), event_step=np.broadcast_to(np.arange(32), shape).copy())


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("experiments.popart_l3_paired_pilot.simulate")

    def test_alternative_is_other_legal_highest_probability_with_low_index_tie(self):
        self.assertEqual(self.module.alternative_action([True, True, True, False], [.8, .1, .1, 0], 0), 1)
        self.assertEqual(self.module.alternative_action([True, True, True, False], [.8, .05, .15, 0], 0), 2)
        with self.assertRaises(ValueError):
            self.module.alternative_action([True, False, False, False], [1, 0, 0, 0], 0)

    def test_eligibility_requires_all_offsets_valid_same_life_level_and_choices(self):
        data = arrays()
        row = dict(training_seed=0, game=0, life_index=1, level=3,
                   has_legal_nonfatal_immediate_alternative=True)
        self.assertIsNone(self.module.exclusion_reason(data, row))
        for key, value, reason in (("valid", False, "window"), ("event_level", 2, "level"),
                                   ("event_lives", 2, "life")):
            changed = arrays()
            changed[key][0, 0, 16] = value
            self.assertIn(reason, self.module.exclusion_reason(changed, row))
        data["event_legal"][0, 0, 26] = [True, False, False, False]
        self.assertIn("legal", self.module.exclusion_reason(data, row))

    def test_sha_selection_is_order_independent_distinct_games_and_reports_shortfalls(self):
        rows = [dict(training_seed=s, game=g, life_index=l, level=3,
            has_legal_nonfatal_immediate_alternative=l == 1)
            for s in range(3) for g in range(5) for l in (1, 2, 3)]
        data = {s: arrays() for s in range(3)}
        first, pools = self.module.select_cases(rows, data)
        second, _ = self.module.select_cases(list(reversed(rows)), data)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 18)
        for seed in range(3):
            for stratum in self.module.STRATA:
                cases = [c for c in first if c["seed"] == seed and c["stratum"] == stratum]
                self.assertEqual(len({c["game"] for c in cases}), 3)
                self.assertEqual([o["offset"] for o in cases[0]["offsets"]], [0, 5, 15])
        _, short = self.module.select_cases(rows[:1], data)
        self.assertEqual(sum(r["shortfall"] for r in short), 17)

    def test_fresh_environment_keys_are_paired_not_the_original_key(self):
        import jax
        import numpy as np
        from pacman_az import env
        state = env.reset(jax.random.PRNGKey(0))
        case = dict(seed=0, game=2, life=3, stratum="immediate_alt")
        keys = self.module.fresh_keys(case, 5, replicas=2)
        batch = self.module.paired_states(state, keys)
        np.testing.assert_array_equal(batch.key[:2], batch.key[2:])
        self.assertFalse(np.array_equal(np.asarray(keys[0]), np.asarray(state.key)))
        self.assertFalse(np.array_equal(keys, self.module.fresh_keys(case, 15, replicas=2)))
        for name in state.__dataclass_fields__:
            if name != "key":
                np.testing.assert_array_equal(np.asarray(getattr(batch, name))[0], np.asarray(getattr(state, name)))

    def test_native_step_reproduction_rejects_changed_poststate(self):
        import jax
        import numpy as np
        from pacman_az import env
        state = env.reset(jax.random.PRNGKey(3))
        action = int(np.flatnonzero(np.asarray(env.legal_actions(state)))[0])
        following, info = env.step(state, action)
        before = jax.tree.map(lambda x: x[None], state)
        after = jax.tree.map(lambda x: x[None], following)
        self.module.verify_original_steps(before, [action], after, [float(info.reward)], [bool(info.died)])
        with self.assertRaisesRegex(ValueError, "step"):
            self.module.verify_original_steps(before, [action], after.replace(step=after.step + 1),
                                               [float(info.reward)], [bool(info.died)])

    def test_gamma_success_before_death_and_censor_stop_semantics(self):
        import jax.numpy as jnp
        def step(time, active, reached, steps, returns, stop, level, died, cut, terminal, reward):
            return self.module.reduce_transition(time, active, reached, steps, returns, stop,
                jnp.array(level), jnp.array(died), jnp.array(cut), jnp.array(terminal), jnp.array(reward))
        active, reached = jnp.array([True]), jnp.array([False])
        steps, returns, stop = jnp.array([0]), jnp.array([0.]), jnp.array([0])
        active, reached, steps, returns, stop = step(0, active, reached, steps, returns, stop,
                                                   [4], [False], [False], [False], [10.])
        self.assertTrue(bool(reached[0]))
        active, reached, steps, returns, stop = step(1, active, reached, steps, returns, stop,
                                                   [4], [True], [False], [False], [10.])
        self.assertFalse(bool(active[0]))
        self.assertEqual(int(stop[0]), self.module.DEATH)
        self.assertTrue(bool(reached[0]))
        self.assertAlmostEqual(float(returns[0]), 1.99, places=5)
        self.assertEqual(int(steps[0]), 2)
        result = step(0, jnp.array([True]), jnp.array([False]), jnp.array([0]), jnp.array([0.]),
                      jnp.array([0]), [4], [True], [False], [True], [0.])
        self.assertFalse(bool(result[1][0]))
        self.assertEqual(int(result[4][0]), self.module.DEATH)

    def test_tiny_native_pair_uses_forced_step_and_censors_without_bootstrap(self):
        import jax
        import numpy as np
        from pacman_az import env
        from ppo.frozen_policy_diagnostic import NETWORK
        state = env.reset(jax.random.PRNGKey(0)).replace(level=3)
        params = NETWORK.init(jax.random.PRNGKey(0), env.observe(state), env.legal_actions(state))
        action = int(np.flatnonzero(np.asarray(env.legal_actions(state)))[0])
        keys = self.module.fresh_keys(dict(seed=0, game=0, life=1, stratum="immediate_alt"), 0, replicas=2)
        result = self.module.run_pairs(params, state, action, action, keys, horizon=1)
        for key, value in result.items():
            np.testing.assert_array_equal(np.asarray(value)[:2], np.asarray(value)[2:])
        self.assertTrue((np.asarray(result["steps"]) == 1).all())
        self.assertTrue((np.asarray(result["stop"]) == self.module.HORIZON).all())
        first = state.replace(key=keys[0])
        _, info = env.step(first, action)
        self.assertAlmostEqual(float(result["discounted_return"][0]), .1 * float(info.reward), places=5)

    def test_existing_output_is_refused_without_modification(self):
        output = SCRATCH / "existing"
        output.mkdir()
        marker = output / "old.txt"
        marker.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            self.module.run(output)
        self.assertEqual(marker.read_bytes(), b"preserve")


if __name__ == "__main__":
    unittest.main()
