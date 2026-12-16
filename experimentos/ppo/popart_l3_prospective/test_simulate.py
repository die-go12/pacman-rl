"""Small CPU prospective-selection tests; no production bank rollouts."""
import hashlib
import importlib
from pathlib import Path
import tempfile
import unittest

TEMP = Path("/mnt/c/Temp") if Path("/mnt/c/Temp").exists() else Path("C:/Temp")
SCRATCH = Path(tempfile.mkdtemp(prefix="pacman-prospective-tests-", dir=TEMP))
print(f"RETAINED_SCRATCH={SCRATCH}", flush=True)


class ProspectiveTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("experiments.popart_l3_prospective.simulate")

    def test_targets_are_fixed_before_future_outcomes(self):
        expected = [1 + int.from_bytes(hashlib.sha256(f"prospective-l3-v1/824307159/{g}".encode()).digest()[:4], "big") % 128
                    for g in range(64)]
        self.assertEqual([self.module.target_for_game(g) for g in range(64)], expected)
        self.assertTrue(all(1 <= n <= 128 for n in expected))

    def test_eligibility_is_pre_action_and_persists_across_lives(self):
        import jax.numpy as jnp
        counts, hit = self.module.capture_decision(jnp.array([0]), jnp.array([2]), jnp.array([True]),
            jnp.array([3]), jnp.array([False]), jnp.array([[True, True, False, False]]))
        self.assertEqual(int(counts[0]), 1)
        self.assertFalse(bool(hit[0]))
        # A new life does not reset the count; future death/win is not an input.
        counts, hit = self.module.capture_decision(counts, jnp.array([2]), jnp.array([True]),
            jnp.array([3]), jnp.array([False]), jnp.array([[True, True, False, False]]))
        self.assertTrue(bool(hit[0]))
        counts, hit = self.module.capture_decision(counts, jnp.array([3]), jnp.array([True]),
            jnp.array([4]), jnp.array([False]), jnp.array([[True, True, False, False]]))
        self.assertEqual(int(counts[0]), 2)
        self.assertFalse(bool(hit[0]))

    def test_actual_bank_is_unique_shared_and_disjoint_from_known_prior_banks(self):
        import numpy as np
        protocol = self.module.prepare_protocol([])
        keys = np.asarray(protocol["reset_keys"], np.uint32)
        self.assertEqual(keys.shape, (64, 2))
        self.assertEqual(len({tuple(k) for k in keys}), 64)
        self.assertTrue(protocol["overlap_guard"]["passed"])
        self.assertEqual(protocol["reset_keys_sha256"], hashlib.sha256(keys.astype("<u4").tobytes()).hexdigest())
        first = np.asarray(self.module.branch_keys(0, 2))
        self.assertEqual(len({tuple(k) for k in first}), 32)
        self.assertFalse(np.array_equal(first, self.module.branch_keys(1, 2)))

    def test_capture_happens_before_step_and_preserves_original_state(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from pacman_az import env
        from ppo.frozen_policy_diagnostic import NETWORK
        keys = jax.random.split(jax.random.PRNGKey(123), 2)
        states = jax.vmap(env.reset)(keys).replace(level=jnp.full(2, 3, jnp.int32))
        params = NETWORK.init(jax.random.PRNGKey(0), env.observe(jax.tree.map(lambda x: x[0], states)),
                              env.legal_actions(jax.tree.map(lambda x: x[0], states)))
        result = self.module.collect_prefix(params, keys, [1, 1], cap=2, initial_states=states)
        np.testing.assert_array_equal(result["reason"], [self.module.CAPTURED] * 2)
        np.testing.assert_array_equal(result["steps"], [0, 0])
        for name in states.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(result["snapshots"], name), getattr(states, name))
        self.assertTrue(np.asarray(result["entered_l3"]).all())

    def test_prefix_cap_does_not_invent_l3_or_selected_cases(self):
        import jax
        import numpy as np
        from pacman_az import env
        from ppo.frozen_policy_diagnostic import NETWORK
        state = env.reset(jax.random.PRNGKey(0))
        params = NETWORK.init(jax.random.PRNGKey(0), env.observe(state), env.legal_actions(state))
        keys = jax.random.split(jax.random.PRNGKey(9), 2)
        result = self.module.collect_prefix(params, keys, [128, 128], cap=2)
        np.testing.assert_array_equal(result["reason"], [self.module.CAP] * 2)
        np.testing.assert_array_equal(result["steps"], [2, 2])
        self.assertFalse(np.asarray(result["entered_l3"]).any())
        self.assertFalse(np.asarray(result["selected"]).any())

    def test_original_prefix_end_reasons(self):
        import jax.numpy as jnp
        code = self.module.end_reasons(jnp.array([True, True, False, False]),
            jnp.array([False, True, False, False]), jnp.array([3, 3, 4, 2]))
        self.assertEqual(code.tolist(), [self.module.GAMEOVER, self.module.CUT, self.module.PASSED_L3, 0])

    def test_selection_hash_is_frozen_before_branch_and_changes_rejected(self):
        from ppo.replicate_ppo import digest, read_json
        output = SCRATCH / "freeze"
        output.mkdir()
        for name, payload in (("protocol.json", b"declared protocol"), ("selection.json", b"all models selected"),
                              ("states.npz", b"all original states")):
            (output / name).write_bytes(payload)
        receipt = self.module.freeze_selection(output, digest(output / "protocol.json"))
        self.assertTrue(receipt["before_branch_outcomes"])
        self.assertEqual(read_json(output / "selection_frozen.json"), receipt)
        self.assertFalse((output / "outcomes.csv").exists())
        self.module.verify_frozen(output, receipt)
        (output / "selection.json").write_bytes(b"changed after branch")
        with self.assertRaises(ValueError):
            self.module.verify_frozen(output, receipt)

    def test_existing_output_is_refused_without_side_effects(self):
        output = SCRATCH / "existing"
        output.mkdir()
        marker = output / "old"
        marker.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.module.run(output)
        self.assertEqual(marker.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
