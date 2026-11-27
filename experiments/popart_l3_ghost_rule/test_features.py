"""Static geometry and input-integrity tests; synthetic banks have no future data."""
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TEMP = Path("/mnt/c/Temp") if Path("/mnt/c/Temp").exists() else Path("C:/Temp")
SCRATCH = Path(tempfile.mkdtemp(prefix="pacman-ghost-features-", dir=TEMP))
print(f"RETAINED_SCRATCH={SCRATCH}", flush=True)


def fixture():
    import numpy as np
    from pacman_az import maze
    from ppo.replicate_ppo import digest, write_json
    bank = Path(tempfile.mkdtemp(prefix="bank-", dir=SCRATCH))
    sources = {name: digest(ROOT / name) for name in ("pacman_az/env.py", "pacman_az/maze.py")}
    write_json(bank / "protocol.json", dict(source_sha256=sources))
    pacman = np.array([[14, 0], [14, 0]], np.int32)
    legal = maze.NEIGHBOR_FLAT[14 * maze.W] >= 0
    cases = [dict(seed=s, game=2, state_row=i, step=100, lives=2, level=3,
        original_action=1, alternative_action=3, legal=legal.tolist(), probabilities=[0, .8, 0, .2])
        for i, s in enumerate((0, 1))]
    np.savez_compressed(bank / "states.npz", seed=np.array([0, 1]), game=np.array([2, 2]), state_row=np.arange(2),
        state_pacman=pacman, state_ghosts=np.array([[[14, 27]] * 4] * 2),
        state_ghost_state=np.array([[1, 0, 2, 0], [0, 0, 2, 0]]),
        state_level=np.array([3, 3]), state_lives=np.array([2, 2]), state_step=np.array([100, 100]))
    write_json(bank / "selection.json", dict(cases=cases, source_sha256=sources,
        protocol_sha256=digest(bank / "protocol.json")))
    hashes = dict(protocol_sha256=digest(bank / "protocol.json"), selection_sha256=digest(bank / "selection.json"),
                  states_sha256=digest(bank / "states.npz"))
    write_json(bank / "selection_frozen.json", dict(passed=True, before_branch_outcomes=True, **hashes))
    write_json(bank / "collection.json", dict(passed=True, selected_cases=2, source_sha256=sources,
        selection_frozen_sha256=digest(bank / "selection_frozen.json"), **hashes))
    return bank


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("experiments.popart_l3_ghost_rule.features")

    def test_native_tunnel_and_walls_are_graph_not_manhattan(self):
        graph = self.module.native_graph()
        self.assertEqual(graph.distances[14 * 28, 14 * 28 + 27], 1)
        self.assertGreater(graph.distances[3 * 28 + 1, 3 * 28 + 6], 5)
        result = graph.features((14, 0), [(14, 27)], [1], 1, 3)
        self.assertEqual((result["d_original"], result["d_current"], result["d_alternative"]), (0, 1, 2))
        self.assertEqual(result["trigger"], 1)

    def test_frightened_house_and_unreachable_ghosts_are_excluded(self):
        graph = self.module.native_graph()
        result = graph.features((14, 0), [(14, 26), (14, 0), (14, 1)], [1, 2, 0], 1, 3)
        self.assertEqual(result["d_current"], 2)
        self.assertEqual(result["normal_ghosts"], 1)
        result = graph.features((11, 13), [(14, 13)], [1], 1, 3)
        self.assertIsNone(result["d_current"])
        self.assertEqual(result["trigger"], 0)

    def test_absolute_minimum_changes_nearest_ghost_and_strict_ties_abstain(self):
        import numpy as np
        neighbors = np.full((8, 4), -1, np.int32)
        for i in range(8):
            if i: neighbors[i, 1] = i - 1
            if i < 7: neighbors[i, 3] = i + 1
        graph = self.module.GraphDistances(neighbors, width=8)
        result = graph.features((0, 3), [(0, 0), (0, 7)], [1, 1], 1, 3)
        self.assertEqual((result["d_original"], result["d_current"], result["d_alternative"]), (2, 3, 3))
        self.assertEqual(result["trigger"], 0)
        self.assertEqual(graph.features((0, 3), [], [], 1, 3)["trigger"], 0)

    def test_no_distance_cutoff_and_saved_legal_mask_must_match(self):
        import numpy as np
        neighbors = np.full((260, 4), -1, np.int32)
        for i in range(260):
            if i: neighbors[i, 1] = i - 1
            if i < 259: neighbors[i, 3] = i + 1
        graph = self.module.GraphDistances(neighbors, width=260)
        self.assertEqual(graph.features((0, 200), [(0, 0)], [1], 1, 3)["trigger"], 1)
        with self.assertRaises(ValueError):
            graph.features((0, 200), [(0, 0)], [1], 1, 3, legal=[True] * 4)

    def test_canonical_matrix_rule_is_identical_in_cpu_jit(self):
        import jax
        import jax.numpy as jnp
        graph = self.module.native_graph()
        run = jax.jit(lambda here: self.module.matrix_rule(graph.distances, graph.neighbors, here,
            jnp.array([14 * 28 + 27]), jnp.array([1]), jnp.int32(1), jnp.int32(3), xp=jnp))
        result = run(jnp.int32(14 * 28))
        self.assertTrue(bool(result["trigger"]))
        self.assertEqual((int(result["d_original"]), int(result["d_current"]), int(result["d_alternative"])), (0, 1, 2))

    def test_pre_action_export_never_opens_outcomes_and_freezes_receipt(self):
        import csv
        from ppo.replicate_ppo import digest, read_json
        bank = fixture()
        (bank / "outcomes.csv").write_text("FORBIDDEN FUTURE DATA")
        output = bank.parent / (bank.name + "-features")
        original_open = Path.open
        def guarded(path, *args, **kwargs):
            if path.name in ("outcomes.csv", "summary.json"):
                raise AssertionError("Feature extraction opened future outcomes.")
            return original_open(path, *args, **kwargs)
        with patch.object(Path, "open", guarded):
            self.module.run(bank, output)
        receipt = read_json(output / "features_receipt.json")
        self.assertTrue(receipt["passed"])
        self.assertTrue(receipt["before_outcomes"])
        self.assertEqual(receipt["features_sha256"], digest(output / "features.csv"))
        with (output / "features.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["trigger"], "1")
        self.assertEqual(rows[1]["d_current"], "")
        self.assertEqual(rows[1]["trigger"], "0")

    def test_tampered_hash_or_row_alignment_is_rejected(self):
        from ppo.replicate_ppo import digest, read_json, write_json
        bank = fixture()
        (bank / "states.npz").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.module.load_bank(bank)
        bank = fixture()
        selection = read_json(bank / "selection.json")
        selection["cases"][0]["game"] = 9
        write_json(bank / "selection.json", selection, replace=True)
        hashes = dict(protocol_sha256=digest(bank / "protocol.json"), selection_sha256=digest(bank / "selection.json"), states_sha256=digest(bank / "states.npz"))
        write_json(bank / "selection_frozen.json", dict(passed=True, before_branch_outcomes=True, **hashes), replace=True)
        receipt = read_json(bank / "collection.json")
        receipt.update(hashes, selection_frozen_sha256=digest(bank / "selection_frozen.json"))
        write_json(bank / "collection.json", receipt, replace=True)
        with self.assertRaises(ValueError):
            self.module.load_bank(bank)

    def test_cli_help_is_jax_free_and_existing_output_is_preserved(self):
        result = subprocess.run([sys.executable, "-c", "import sys;from experiments.popart_l3_ghost_rule import features;assert 'jax' not in sys.modules"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        bank = fixture()
        with self.assertRaises(FileExistsError):
            self.module.run(bank, bank)


if __name__ == "__main__":
    unittest.main()
