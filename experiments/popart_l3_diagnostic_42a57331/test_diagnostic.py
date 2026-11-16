"""Bounded CPU fixtures; no production192-game or reserved evaluation."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PACKAGE = "experiments.popart_l3_diagnostic_42a57331.diagnostic"
ROOT = Path(__file__).resolve().parents[2]
TEMP = Path("/mnt/c/Temp") if Path("/mnt/c/Temp").exists() else Path("C:/Temp")
SCRATCH = Path(tempfile.mkdtemp(prefix="pacman-l3-tests-", dir=TEMP))
print(f"RETAINED_SCRATCH={SCRATCH}", flush=True)


def forced_death_arrays(module):
    """Three exact single-transition environment deaths; no learned-policy experiment."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from pacman_az import env, maze
    from ppo.frozen_policy_diagnostic import final_metrics
    state = env.reset(jax.random.PRNGKey(123)).replace(level=jnp.int32(3))
    buffers = module.initialize_buffers(jax.tree.map(lambda v: v[None], state))
    for time in range(3):
        legal = env.legal_actions(state)
        action = int(np.flatnonzero(np.asarray(legal))[0])
        target = maze.NEIGHBOR_FLAT[int(state.pacman[0]) * maze.W + int(state.pacman[1]), action]
        state = state.replace(ghosts=state.ghosts.at[0].set(jnp.array([target // maze.W, target % maze.W])),
            ghost_state=state.ghost_state.at[0].set(env.GHOST_NORMAL), frightened_timer=jnp.int32(0))
        following, info = env.step(state, jnp.int32(action))
        assert bool(info.died)
        event = dict(action=jnp.array([action]), probabilities=jax.nn.one_hot(jnp.array([action]), 4),
            legal=legal[None], entropy=jnp.zeros(1), value=jnp.zeros(1), raw_reward=info.reward[None],
            died=info.died[None], valid=jnp.ones(1, bool), step=state.step[None], level=state.level[None],
            lives=state.lives[None], pellets_left=state.pellets_left[None],
            frightened_timer=state.frightened_timer[None], power_pills_left=jnp.sum(state.pellets == 2)[None])
        buffers = module.record_transition(buffers, time, jax.tree.map(lambda v: v[None], state),
            jax.tree.map(lambda v: v[None], following), event)
        state = following
    return module.flatten_result(dict(buffers=buffers, metrics=final_metrics(jax.tree.map(lambda v: v[None], state))))[0]


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module(PACKAGE)

    def test_ring_chronology_and_padding(self):
        import numpy as np
        indices, valid = self.module.ring_indices(2, 4)
        np.testing.assert_array_equal(indices, [3, 0, 1, 2])
        np.testing.assert_array_equal(valid, [False, True, True, True])
        indices, valid = self.module.ring_indices(6, 4)
        np.testing.assert_array_equal(indices, [3, 0, 1, 2])
        self.assertTrue(valid.all())
        self.assertEqual([self.module.life_slot(x) for x in (3, 2, 1)], [0, 1, 2])
        with self.assertRaises(ValueError):
            self.module.life_slot(0)

    def test_legal_classification_and_chosen_greedy_fatal_reproduction(self):
        row = self.module.classify_actions([True, False, True, False], [True, False, False, False],
                                          0, [.9, 0, .1, 0])
        self.assertTrue(row["has_legal_nonfatal_immediate_alternative"])
        self.assertFalse(row["no_legal_survivor"])
        row = self.module.classify_actions([True, False, True, False], [True, False, True, False],
                                          0, [.9, 0, .1, 0])
        self.assertTrue(row["no_legal_survivor"])
        for chosen, died in ((1, [True, False, False, False]), (0, [False] * 4)):
            with self.assertRaises(ValueError):
                self.module.classify_actions([True, False, True, False], died, chosen, [.9, 0, .1, 0])

    def test_selection_uses_game_life_order_not_alternative_outcomes(self):
        rows = [dict(training_seed=s, game=g, life_index=life, level=level, score=10000 - g,
                     has_legal_nonfatal_immediate_alternative=False)
                for s in range(3) for g, life, level in ((9, 1, 4), (1, 3, 3), (0, 1, 2))]
        selected = self.module.choose_examples(rows)
        self.assertEqual([(r["game"], r["life_index"]) for r in selected], [(1, 3)] * 3)
        for row in rows:
            row["has_legal_nonfatal_immediate_alternative"] = True
        self.assertEqual(self.module.choose_examples(rows), selected)
        with self.assertRaises(ValueError):
            self.module.choose_examples([])

    def test_actual_dtype_memory_estimate_rejects_unbounded_request(self):
        import jax
        from pacman_az import env
        state = env.reset(jax.random.PRNGKey(0))
        result = self.module.memory_estimate(state)
        self.assertLess(result["logical_history_bytes"], 256 * 1024**2)
        self.assertEqual(result["window"], 32)
        self.assertEqual(result["episodes"], 64)
        with self.assertRaises(ValueError):
            self.module.memory_estimate(state, episodes=100000)

    def test_tiny_real_collection_has_original_raw_identity_and_finite_padding(self):
        import jax
        import numpy as np
        from ppo import ppo_pacman as ppo
        state = ppo.env.reset(jax.random.PRNGKey(0))
        network = ppo.ActorCritic(ppo.NUM_ACCIONES)
        params = network.init(jax.random.PRNGKey(0), ppo.env.observe(state), ppo.env.legal_actions(state))
        result = self.module.evaluate_windows(params, episodes=2, max_steps=4)
        expected = ppo.evaluar_detallado(params, jax.random.PRNGKey(1000), 2, greedy=True, max_pasos=4)
        for name, value in expected.items():
            np.testing.assert_array_equal(np.asarray(result["metrics"][name]), np.asarray(value))
        for value in jax.tree.leaves(result["buffers"]):
            self.assertTrue(np.isfinite(np.asarray(value)).all())
        self.assertEqual(np.asarray(result["buffers"]["mask"]).shape, (2, 3))
        self.assertEqual(np.asarray(result["buffers"]["valid"]).shape, (2, 3, 32))

    def test_collect_refuses_existing_output_before_inference(self):
        output = SCRATCH / "existing"
        output.mkdir()
        old = output / "old.txt"
        old.write_bytes(b"immutable")
        with self.assertRaises(FileExistsError):
            self.module.collect(output)
        self.assertEqual(old.read_bytes(), b"immutable")

    def test_report_refuses_foreign_study_without_writing_status(self):
        from ppo.replicate_ppo import write_json
        output = SCRATCH / "foreign_study"
        output.mkdir()
        write_json(output / "manifest.json", dict(feature="unrelated_old_study"))
        old = output / "status.json"
        old.write_bytes(b"preserved old status")
        with self.assertRaises(ValueError):
            self.module.report(output)
        self.assertEqual(old.read_bytes(), b"preserved old status")
        self.assertFalse((output / "report_started.json").exists())

    def test_real_life_slots_padding_and_exact_chosen_poststates(self):
        import numpy as np
        arrays = forced_death_arrays(self.module)
        np.testing.assert_array_equal(arrays["mask"], [[True, True, True]])
        np.testing.assert_array_equal(arrays["valid"].sum(axis=-1), [[1, 2, 3]])
        np.testing.assert_array_equal(arrays["event_lives"][0, :, -1], [3, 2, 1])
        self.assertFalse(arrays["valid"][0, 0, :-1].any())
        self.assertTrue((arrays["window_state_step"][0, 2, -3:] == [0, 1, 2]).all())
        rows, _ = self.module.audit_alternatives(arrays)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["chosen_reproduced"] for r in rows))
        arrays["post_state_step"] = arrays["post_state_step"].copy()
        arrays["post_state_step"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "poststate.step"):
            self.module.audit_alternatives(arrays)

    def test_actual_short_cpu_render_and_decode_has_three_qa_frames(self):
        import numpy as np
        arrays = forced_death_arrays(self.module)
        output = SCRATCH / "short_render"
        cases = []
        for seed in range(3):
            folder = output / f"seed{seed}"
            folder.mkdir(parents=True)
            np.savez_compressed(folder / "compact.npz", **arrays)
            cases.append(dict(training_seed=seed, game=0, life_index=1, level=3))
        spec = dict(width=640, height=360, fps=15, seconds=.6)
        receipt = self.module.render_video(output, cases, spec)
        self.assertEqual(receipt["frames"], 9)
        self.assertEqual(len(list(output.glob("qa_frame_*.png"))), 3)

    def test_cli_help_and_report_import_do_not_import_jax(self):
        code = f"import {PACKAGE},sys;assert 'jax' not in sys.modules"
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([sys.executable, "-m", PACKAGE, "--help"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("package", result.stdout)

    def test_public_cli_packager_verifies_crc_sha_and_refuses_overwrite(self):
        from ppo.replicate_ppo import write_json, digest
        output = SCRATCH / "package_fixture"
        output.mkdir()
        (output / "report.txt").write_text("Fixture report: development only, not globally safe.")
        write_json(output / "manifest.json", dict(feature=self.module.SOURCE, input_sha256={}, source_sha256={}))
        raw_hashes = {}
        for seed in range(3):
            folder = output / f"seed{seed}"
            folder.mkdir()
            for name in ("compact.npz", "raw_evaluation.json", "alternatives.npz"):
                path = folder / name
                path.write_bytes(b"Small integrity-only fixture, no policy outcomes")
                raw_hashes[f"seed{seed}/{name}"] = digest(path)
        for name in ("selection.json", "deaths.csv", "alternatives.csv"):
            (output / name).write_text("Fixture input")
        write_json(output / "collect_complete.json", dict(passed=True, all_raw_fields_exact=True,
            all_chosen_deaths_reproduced=True, total_games=192, models=3, games_per_model=64,
            raw_sha256=raw_hashes, selection_sha256=digest(output / "selection.json"),
            deaths_sha256=digest(output / "deaths.csv"), alternatives_sha256=digest(output / "alternatives.csv")))
        write_json(output / "report_complete.json", dict(passed=True,
            collect_complete_sha256=digest(output / "collect_complete.json"), video=dict(passed=True, frames=1080),
            payload_sha256={"report.txt": digest(output / "report.txt")}))
        archive = SCRATCH / "fixture.zip"
        command = [sys.executable, "-m", PACKAGE, "--output", str(output), "--phase", "package", "--archive", str(archive)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.module.verify_archive(archive)["passed"])
        self.assertEqual(subprocess.run(command, cwd=ROOT, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
