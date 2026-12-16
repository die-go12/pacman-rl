"""Exclusive standard-library supervisor for the fixed PopArt comparison.

No automatic retry, GPU initialization, policy inference or training in this parent.
"""
import argparse
from datetime import datetime, timezone
import os
import signal
from pathlib import Path
import subprocess
import sys

from . import experiment as exp
from .experiment import digest, exclusive_lock, read_json, write_json


def cleanup_owned(child):
    """Reap only the Popen object this process created, never search global PIDs."""
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def validate_start(runtime, output, archive):
    runtime, output, archive = Path(runtime), Path(output), Path(archive)
    if output.exists() or archive.exists():
        raise ValueError("Fresh experiment directory and archive are required; no automatic restart.")
    if (digest(runtime / "root_protocol.json") != exp.PROTOCOL_SHA
            or digest(runtime / "protected_files.json") != exp.PROTECTED_SHA):
        raise ValueError("Frozen protocol or preservation inventory changed.")
    paths = read_json(runtime / "paths.json")
    expected_output = exp.ROOT / paths["experiment"]
    expected_archive = exp.ROOT.parent / paths["archive"]
    if output.resolve() != expected_output.resolve() or archive.resolve() != expected_archive.resolve():
        raise ValueError("Output/archive differ from the authorized new paths.")
    hashes = exp.source_hashes()
    for name in ("validation_cpu.json", "gpu_preflight.json"):
        path = runtime / name
        if not path.exists():
            raise ValueError(f"Required parent validation is missing: {name}")
        report = read_json(path)
        if report.get("passed") is not True or report.get("source_sha256") != hashes:
            raise ValueError(f"Parent validation does not cover these exact frozen sources: {name}")
        if name == "validation_cpu.json" and report.get("returncode") != 0:
            raise ValueError("Parent CPU checks did not exit0.")
        if name == "gpu_preflight.json" and (report.get("normal_raw64_exact") is not True
                or report.get("preflight_weights_reused") is not False
                or report.get("heldout_policy_outcomes_evaluated") is not False
                or report.get("actual_shape") != [8, 128]
                or report.get("actual_steps_per_seed") != exp.STEPS
                or report.get("training_seeds") != [0, 1, 2]):
            raise ValueError("Parent GPU preflight scope/protocol changed.")
    exp.build_plan(runtime)


def save_status(runtime, status):
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(Path(runtime) / "supervisor.json", status, replace=True)


def run_child(command, status, *, runtime, platform, training=False):
    """One owned child at a time; wait for exit before advancing the pipeline."""
    child = None
    env = dict(os.environ, JAX_PLATFORMS=platform, XLA_PYTHON_CLIENT_PREALLOCATE="false",
        PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore", OPENBLAS_NUM_THREADS="1",
        SDL_VIDEODRIVER="dummy", MPLBACKEND="Agg")
    log = Path(runtime) / "pipeline.log"
    try:
        with log.open("ab", buffering=0) as stream:
            stream.write(("\nSTAGE " + " ".join(command) + "\n").encode())
            child = subprocess.Popen(command, cwd=exp.ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            status.update(worker_pid=child.pid, worker_alive=training,
                          inference_worker_alive=platform == "cuda" and not training)
            save_status(runtime, status)
            result = child.wait()
            status.update(worker_pid=None, worker_alive=False, inference_worker_alive=False)
            save_status(runtime, status)
            return result
    finally:
        cleanup_owned(child)


def verify_final(runtime, output, archive):
    from .evidence import final_guard, verify_archive, verify_protected
    final_guard(runtime, output)
    preservation = verify_protected(runtime)
    verified = verify_archive(archive)
    receipt = read_json(Path(output) / "archive_complete.json")
    if receipt["archive_sha256"] != verified["archive_sha256"]:
        raise ValueError("Archive receipt identity changed.")
    return dict(passed=True, archive_sha256=verified["archive_sha256"], preservation=preservation)


def supervise(runtime, output, archive):
    runtime, output, archive = map(Path, (runtime, output, archive))
    with exclusive_lock(runtime / "supervisor.lock"):
        validate_start(runtime, output, archive)
        status = dict(phase="starting", pid=os.getpid(), worker_pid=None, worker_alive=False,
            inference_worker_alive=False, current_seed=None, completed_seeds=[],
            training_returncodes={str(i): None for i in range(3)}, heldout_returncode=None,
            media_returncode=None, started_utc=exp.now(), source_sha256=exp.source_hashes(),
            root_protocol_sha256=exp.PROTOCOL_SHA, protected_manifest_sha256=exp.PROTECTED_SHA,
            authorized_actual_steps_per_seed=exp.STEPS, num_updates=exp.UPDATES,
            checkpoints_per_model=20, updates_per_checkpoint=976, training_seeds=[0, 1, 2],
            all_three_seeds_fresh=True, popart=True, curriculum=False, death_penalty=0,
            anneal_lr=True, learning_rate=.00025, heldout_seed=exp.HOLDOUT,
            output=str(output), archive=str(archive))
        save_status(runtime, status)
        base = [sys.executable, "-m", exp.PACKAGE + ".experiment", "--runtime-dir", str(runtime),
                "--experiment-dir", str(output)]
        def stage(phase, *, seed=None, platform="cpu"):
            status.update(phase=phase if phase != "train" else "training", current_seed=seed)
            save_status(runtime, status)
            command = base + ["--phase", phase]
            if seed is not None:
                command += ["--seed", str(seed)]
            result = run_child(command, status, runtime=runtime, platform=platform, training=phase == "train")
            if phase == "train":
                status["training_returncodes"][str(seed)] = result
                if result == 0:
                    status["completed_seeds"].append(seed)
            if phase == "holdout":
                status["heldout_returncode"] = result
            save_status(runtime, status)
            if result:
                raise RuntimeError(f"{phase} seed={seed} exited{result}; no automatic retry.")
        try:
            stage("prepare")
            for seed in range(3):
                stage("train", seed=seed, platform="cuda")
                stage("export")
            stage("holdout", platform="cuda")
            stage("export")
            status.update(phase="finalizing", current_seed=None)
            save_status(runtime, status)
            command = [sys.executable, "-m", exp.PACKAGE + ".evidence", "--runtime-dir", str(runtime),
                "--experiment-dir", str(output), "--archive", str(archive), "--phase", "all"]
            # No heartbeat or live-file writes while the evidence child snapshots the ZIP.
            result = run_child(command, status, runtime=runtime, platform="cpu")
            status["media_returncode"] = result
            if result:
                raise RuntimeError(f"Evidence exited{result}; training must not be repeated.")
            status["verification"] = verify_final(runtime, output, archive)
            status.update(phase="completed", finished_utc=exp.now())
            save_status(runtime, status)
            return 0
        except BaseException as exc:
            trained = all(code == 0 for code in status["training_returncodes"].values())
            status.update(phase="evidence_warning" if trained else "failed", worker_alive=False,
                worker_pid=None, inference_worker_alive=False, error=f"{type(exc).__name__}: {exc}",
                finished_utc=exp.now())
            save_status(runtime, status)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    def terminate(signum, frame):
        raise KeyboardInterrupt("Supervisor terminated; cleaning up owned child.")
    signal.signal(signal.SIGTERM, terminate)
    try:
        result = supervise(args.runtime_dir, args.experiment_dir, args.archive)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    raise SystemExit(result)


if __name__ == "__main__":
    main()
