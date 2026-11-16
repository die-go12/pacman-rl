"""Evidence proof uses small immutable fixtures, never model-selection outcomes."""
import importlib
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from test_experiment import PACKAGE, ROOT, fixture, complete_holdout


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module(PACKAGE + ".evidence")

    def test_actual_cli_packager_crc_sha_excludes_models_and_refuses_overwrite(self):
        from ppo.replicate_ppo import write_json, digest
        runtime, output = fixture()
        exp = importlib.import_module(PACKAGE + ".experiment")
        exp.prepare(runtime, output)
        complete_holdout(exp, runtime, output)
        evidence = output / "evidence"
        evidence.mkdir()
        payload = evidence / "report.txt"
        payload.write_text("PopArt, normal level1 / 3 lives, development only")
        write_json(evidence / "replay_complete.json", {"passed": True, "payload_sha256": {}})
        write_json(evidence / "render_complete.json", {"passed": True,
            "replay_complete_sha256": digest(evidence / "replay_complete.json"), "video": {"passed": True},
            "payload_sha256": {"evidence/report.txt": digest(payload)}})
        write_json(runtime / "supervisor.json", dict(phase="finalizing", worker_alive=False,
            training_returncodes={str(i): 0 for i in range(3)}, heldout_returncode=0))
        archive = runtime / "fixture.zip"
        command = [sys.executable, "-m", PACKAGE + ".evidence", "--phase", "package",
            "--runtime-dir", str(runtime), "--experiment-dir", str(output), "--archive", str(archive)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        verification = self.module.verify_archive(archive)
        self.assertTrue(verification["passed"])
        self.assertIn("evidence/report.txt", verification["payload_sha256"])
        self.assertFalse(any("msgpack" in x for x in verification["payload_sha256"]))
        self.assertEqual(subprocess.run(command, cwd=ROOT, capture_output=True).returncode, 2)

    def test_preservation_converts_windows_paths_and_detects_changes(self):
        exp = importlib.import_module(PACKAGE + ".experiment")
        self.assertEqual(str(exp.local_path("C:\\Temp\\sample.json")), "/mnt/c/Temp/sample.json")
        runtime, output = fixture()
        self.assertTrue(self.module.verify_protected(runtime)["passed"])
        (runtime.parent / "immutable.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.module.verify_protected(runtime)

    def test_decode_checks_full_video_not_header_only(self):
        # A truncated stream must not receive a successful receipt.
        runtime, _ = fixture()
        path = runtime / "invalid.mp4"
        path.write_bytes(b"not-a-video")
        with self.assertRaises((ValueError, RuntimeError, OSError)):
            self.module.decode_video(path)

    def test_fixed_video_and_loss_units(self):
        self.assertEqual(self.module.VIDEO, dict(width=1280, height=720, fps=30, seconds=36))
        text = self.module.LOSS_NOTES
        self.assertIn("normalized", text)
        self.assertIn("raw_equivalent_value_loss", text)
        self.assertIn("combined", text)
        self.assertNotIn("curriculum", self.module.ARM_LABEL.lower())

    def test_archive_detects_payload_corruption(self):
        import zipfile
        runtime, _ = fixture()
        archive = runtime / "invalid.zip"
        with zipfile.ZipFile(archive, "x") as stream:
            stream.writestr("ARCHIVE_MANIFEST.json", '{"payload_sha256":{"data.txt":"wrong"}}')
            stream.writestr("data.txt", "data")
        with self.assertRaises(ValueError):
            self.module.verify_archive(archive)

    def test_media_waits_for_gpu_replay_exit_before_cpu_render(self):
        runtime, output = fixture()
        events = []
        class Child:
            def __init__(self, command, env):
                self.phase = command[command.index("--phase") + 1]
                events.append(("start", self.phase, env["JAX_PLATFORMS"]))
            def wait(self): events.append(("exit", self.phase)); return 0
            def poll(self): return 0
        with patch.object(self.module.subprocess, "Popen", side_effect=lambda cmd, env: Child(cmd, env)), \
             patch.object(self.module, "package", return_value={"passed": True}) as package:
            self.module.all_phases(runtime, output, runtime / "test.zip")
        self.assertEqual(events, [("start", "replay", "cuda"), ("exit", "replay"),
                                  ("start", "render", "cpu"), ("exit", "render")])
        package.assert_called_once()

    def test_media_failure_stops_before_next_child_and_archive(self):
        runtime, output = fixture()
        class Child:
            def wait(self): return 7
            def poll(self): return 7
        with patch.object(self.module.subprocess, "Popen", return_value=Child()) as start, \
             patch.object(self.module, "package") as package:
            with self.assertRaises(RuntimeError):
                self.module.all_phases(runtime, output, runtime / "test.zip")
        self.assertEqual(start.call_count, 1)
        package.assert_not_called()

    def test_real_cpu_renderer_and_all1080_decoded_frames(self):
        import jax
        import numpy as np
        from pacman_az import env
        from ppo.replicate_ppo import write_json
        runtime, output = fixture()
        folder = output / "evidence/replays"
        folder.mkdir(parents=True)
        state = env.reset(jax.random.PRNGKey(123))
        states, actions, rewards = [state], [], []
        for _ in range(2):
            action = int(np.flatnonzero(np.asarray(env.legal_actions(state)))[0])
            state, info = env.step(state, action)
            states.append(state)
            actions.append(action)
            rewards.append(float(info.reward))
        arrays = {"states_" + name: np.stack([np.asarray(getattr(s, name)) for s in states])
                  for name in state.__dataclass_fields__}
        arrays.update(length=np.array(2), action=np.asarray(actions), probability=np.eye(4)[actions],
                      value=np.zeros(2), raw_reward=np.asarray(rewards), died=np.zeros(2, bool), truncated=np.zeros(2, bool))
        for seed in range(3):
            for arm in ("control", "popart"):
                name = f"{arm}_seed{seed}"
                np.savez_compressed(folder / f"{name}_game0.npz", **arrays)
                write_json(folder / f"{name}_verification.json", {"game0": {
                    "puntaje": int(state.score), "pasos": 2}})
        result = self.module.render_video(output)
        self.assertEqual(result["frames"], 1080)
        self.assertTrue((output / "evidence/video_frame_0000.png").exists())
        self.assertEqual(result["dimensions"], [1280, 720])


if __name__ == "__main__":
    unittest.main()
