"""Two fixed PPO training-seed replications; the parent imports only the standard library.

python -m ppo.replicate_ppo --experiment-dir NEW_DIRECTORY [--resume]
"""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "resultados/ppo/batch8_20261111_0d8a9d4d"
PROTOCOL = dict(TOTAL_TIMESTEPS=9_994_240, ACTUAL_TIMESTEPS=9_994_240,
    NUM_ENVS=8, NUM_STEPS=128, UPDATE_EPOCHS=4, NUM_MINIBATCHES=4, LR=.00025,
    ANNEAL_LR=True, GAMMA=.99, GAE_LAMBDA=.95, CLIP_EPS=.2, ENT_COEF=.01,
    VF_COEF=.5, MAX_GRAD_NORM=.5, REWARD_SCALE=.1, DEATH_PENALTY=0.,
    GHOST_REWARD_SCALE=1., EVAL_EPISODES=64, EVAL_MAX_PASOS=10_000,
    SEED=0, EVAL_SEED=1000, NUM_UPDATES=9760, MINIBATCH_SIZE=256,
    CHECKPOINT_VERSION=1, UPDATES_PER_CHECKPOINT=976)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_write(path, data, *, replace=False):
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data, *, replace=False):
    atomic_write(path, (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
                 replace=replace)


@contextmanager
def exclusive_lock(path):
    with path.open("a+b") as stream:
        if sys.platform == "win32":
            import msvcrt
            stream.write(b"0")
            stream.flush()
            stream.seek(0)
            acquire = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            raise ValueError(f"Another process holds {path.name}; duplicate work is refused.") from exc
        try:
            yield
        finally:
            stream.seek(0)
            release()


def final_evaluation(run, config):
    return run / "evaluations" / f"eval_{config['NUM_UPDATES']:06d}.json"


def validate_evaluation(document, config):
    summary = document["progreso"]
    if (summary["actualizaciones"] != config["NUM_UPDATES"]
            or summary["pasos_entorno"] != config["ACTUAL_TIMESTEPS"]
            or summary["partidas_evaluadas"] != config["EVAL_EPISODES"]
            or any(len(values) != config["EVAL_EPISODES"] for values in document["partidas"].values())):
        raise ValueError("Final evaluation budget or game denominator changed.")
    return summary


def build_plan(baseline_dir=BASELINE):
    baseline = Path(baseline_dir).resolve()
    config = read_json(baseline / "run/config.json")
    if any(config.get(key) != value for key, value in PROTOCOL.items()):
        raise ValueError("The baseline is not the approved batch8 seed0 protocol.")
    for name, expected in config["SOURCE_SHA256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A pinned training source changed: {name}")
    evaluation = final_evaluation(baseline / "run", config)
    validate_evaluation(read_json(evaluation), config)
    receipt = read_json(baseline / "complete.json")
    if (receipt["model_sha256"] != digest(baseline / "run/params.msgpack")
            or receipt["final_evaluation_sha256"] != digest(evaluation)
            or receipt["actual_interactions"] != config["ACTUAL_TIMESTEPS"]
            or receipt["optimizer_steps"] != config["NUM_UPDATES"] * config["UPDATE_EPOCHS"] * config["NUM_MINIBATCHES"]):
        raise ValueError("The completed baseline receipt changed.")
    names = tuple(config["SOURCE_SHA256"]) + ("agentes/ppo/search_ppo.py", "agentes/ppo/batch_experiment.py", "agentes/ppo/replicate_ppo.py")
    inputs = (baseline / "run/config.json", baseline / "run/params.msgpack", evaluation, baseline / "complete.json")
    return dict(version=1, baseline_dir=str(baseline), config=config, seeds=[1, 2],
        updates_per_checkpoint=config["UPDATES_PER_CHECKPOINT"],
        baseline_sha256={str(path.relative_to(baseline)): digest(path) for path in inputs},
        source_sha256={name: digest(ROOT / name) for name in names},
        note="Only training SEED changes; fixed greedy evaluation key1000. No search, holdout or automatic retries.")


def verify_plan(experiment_dir, plan):
    if build_plan(plan["baseline_dir"]) != plan:
        raise ValueError("Baseline, protocol or source changed; resume is refused.")
    for name, expected in plan["source_sha256"].items():
        if digest(experiment_dir / "sources" / name) != expected:
            raise ValueError(f"An immutable source copy changed: {name}")


def seed_config(plan, seed):
    if type(seed) is not int or seed not in plan["seeds"]:
        raise ValueError("Only declared training seeds1 and2 are allowed.")
    return dict(plan["config"], SEED=seed)


def seed_folder(experiment_dir, seed):
    return experiment_dir / "seeds" / f"seed{seed}"


def completion_receipt(run, config):
    validate_evaluation(read_json(final_evaluation(run, config)), config)
    return dict(seed=config["SEED"], model_sha256=digest(run / "params.msgpack"),
                final_evaluation_sha256=digest(final_evaluation(run, config)))


def completed_seed(experiment_dir, plan, seed):
    run = seed_folder(experiment_dir, seed)
    if not (run / "complete.json").exists():
        return False
    config = seed_config(plan, seed)
    if (read_json(run / "config.json") != config
            or read_json(run / "complete.json") != completion_receipt(run, config)):
        raise ValueError("A completed replica changed; its budget will not be repeated.")
    return True


def launch_worker(experiment_dir, phase, seed=""):
    command = "import sys; from ppo.replicate_ppo import run_worker; run_worker(*sys.argv[1:])"
    environment = dict(os.environ)
    if phase == "export":
        environment["JAX_PLATFORMS"] = "cpu"
    subprocess.run([sys.executable, "-c", command, str(experiment_dir), phase, str(seed)],
                   cwd=ROOT, env=environment, check=True)


def run_worker(experiment_dir, phase, seed=""):
    experiment_dir = Path(experiment_dir).resolve()
    plan = read_json(experiment_dir / "plan.json")
    verify_plan(experiment_dir, plan)
    if phase == "export":
        with exclusive_lock(experiment_dir / "export.lock"):
            export_reports(experiment_dir, plan)
        return
    if phase != "train":
        raise ValueError("Unknown worker phase.")
    seed = int(seed)
    config = seed_config(plan, seed)
    with exclusive_lock(experiment_dir / f"seed{seed}.lock"):
        if completed_seed(experiment_dir, plan, seed):
            return
        from . import checkpointed_ppo as checkpointed
        from . import batch_experiment as batch
        run = seed_folder(experiment_dir, seed)
        checkpointed.run_experiment(run, config, resume=run.exists(),
                                    updates_per_checkpoint=plan["updates_per_checkpoint"])
        verify_plan(experiment_dir, plan)
        batch.evaluation_rows(run)
        write_json(run / "complete.json", completion_receipt(run, config))


def aggregate_models(models, expected_seeds=(0, 1, 2)):
    scores = [model["summary"]["puntaje_medio"] for model in models]
    rates = [model["summary"]["partidas_nivel_2"] / model["summary"]["partidas_evaluadas"] for model in models]
    completed = [model["training_seed"] for model in models]
    return dict(partial=completed != list(expected_seeds), completed_training_seeds=completed,
        expected_training_seeds=list(expected_seeds), independent_training_models=len(models),
        score_mean=statistics.mean(scores), score_sample_sd=statistics.stdev(scores) if len(scores) > 1 else None,
        level2_rate_mean=statistics.mean(rates),
        level2_rate_sample_sd=statistics.stdev(rates) if len(rates) > 1 else None,
        aggregation="Equal weight per training seed; sample SD between models, not192 independent training replications.",
        caveat="Descriptive replications on the same evaluation starts; no holdout or reliability guarantee.", models=models)


def export_reports(experiment_dir, plan=None):
    """CPU-only derived outputs; never writes baseline files, checkpoints or raw evaluations."""
    experiment_dir = Path(experiment_dir).resolve()
    plan = read_json(experiment_dir / "plan.json") if plan is None else plan
    verify_plan(experiment_dir, plan)
    from . import batch_experiment as batch
    import matplotlib.pyplot as plt
    baseline = Path(plan["baseline_dir"]) / "run"
    document = read_json(final_evaluation(baseline, plan["config"]))
    models = [dict(training_seed=0, summary=document["progreso"], games=document["partidas"])]
    for seed in plan["seeds"]:
        run = seed_folder(experiment_dir, seed)
        config = seed_config(plan, seed)
        if run.exists():
            rows = batch.diagnostic_rows(run, config)
            if rows:
                batch.save_csv(experiment_dir / f"diagnostics_seed{seed}.csv", rows)
                batch.draw_diagnostics(rows, experiment_dir / f"diagnostics_seed{seed}.png")
        if completed_seed(experiment_dir, plan, seed):
            evaluations = batch.evaluation_rows(run)
            document = read_json(final_evaluation(run, config))
            if evaluations[-1] != document["progreso"]:
                raise ValueError("Final replica evaluation changed.")
            models.append(dict(training_seed=seed, summary=document["progreso"], games=document["partidas"]))
    report = aggregate_models(models)
    write_json(experiment_dir / "aggregate.json", report, replace=True)
    rows = [dict(training_seed=m["training_seed"], evaluation_games=m["summary"]["partidas_evaluadas"],
                 score_mean=m["summary"]["puntaje_medio"], score_std_games=m["summary"]["puntaje_std"],
                 level2_games=m["summary"]["partidas_nivel_2"],
                 level2_rate=m["summary"]["partidas_nivel_2"] / m["summary"]["partidas_evaluadas"],
                 board_coverage_percent=m["summary"]["tablero_completado_pct"], partial=report["partial"]) for m in models]
    batch.save_csv(experiment_dir / "aggregate.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(axes, ("score_mean", "level2_rate"), ("Raw mean score", "First-level completion rate")):
        ax.bar([str(row["training_seed"]) for row in rows], [row[key] for row in rows], color="#008675")
        ax.set(title=title, xlabel="Training seed")
        ax.axhline(report[f"{key}_mean"] if key == "level2_rate" else report["score_mean"], linestyle="--", color="#444444")
        ax.grid(axis="y", alpha=.2)
    axes[1].set_ylim(0, 1)
    fig.suptitle(f"{'PARTIAL' if report['partial'] else 'FINAL'}: {len(models)}/3 training seeds; same evaluation starts, no holdout")
    fig.savefig(experiment_dir / "aggregate.png", dpi=140)
    plt.close(fig)
    verify_plan(experiment_dir, plan)
    return report


def last_summary(run):
    paths = sorted((run / "evaluations").glob("eval_*.json"))
    return read_json(paths[-1])["progreso"] if paths else None


def run_replicates(experiment_dir, *, resume=False, baseline_dir=BASELINE):
    experiment_dir = Path(experiment_dir).resolve()
    if not resume:
        experiment_dir.mkdir(parents=True, exist_ok=False)
    with exclusive_lock(experiment_dir / "process.lock"):
        if resume:
            plan = read_json(experiment_dir / "plan.json")
            if Path(plan["baseline_dir"]) != Path(baseline_dir).resolve():
                raise ValueError("The baseline path changed.")
            verify_plan(experiment_dir, plan)
        else:
            plan = build_plan(baseline_dir)
            (experiment_dir / "seeds").mkdir()
            for name, expected in plan["source_sha256"].items():
                data = (ROOT / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("Sources changed while creating the immutable plan.")
                target = experiment_dir / "sources" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(target, data)
            write_json(experiment_dir / "plan.json", plan)
        status = dict(phase="training", current_seed=None, last_summary=None,
                      seeds={"0": dict(state="completed", last_summary=last_summary(Path(plan["baseline_dir"]) / "run"))})
        for seed in plan["seeds"]:
            status["seeds"][str(seed)] = dict(state="completed" if completed_seed(experiment_dir, plan, seed) else "pending",
                                             last_summary=last_summary(seed_folder(experiment_dir, seed)))
        try:
            for seed in plan["seeds"]:
                status.update(current_seed=seed, phase="training")
                status["last_summary"] = status["seeds"][str(seed)]["last_summary"]
                if not completed_seed(experiment_dir, plan, seed):
                    status["seeds"][str(seed)]["state"] = "running"
                    write_json(experiment_dir / "status.json", status, replace=True)
                    launch_worker(experiment_dir, "train", seed)
                    if not completed_seed(experiment_dir, plan, seed):
                        raise ValueError("Worker exited without a complete replica.")
                status["last_summary"] = last_summary(seed_folder(experiment_dir, seed))
                status["seeds"][str(seed)] = dict(state="completed", last_summary=status["last_summary"])
                status["phase"] = "exporting"
                write_json(experiment_dir / "status.json", status, replace=True)
                launch_worker(experiment_dir, "export")
            verify_plan(experiment_dir, plan)
            status.update(phase="completed", current_seed=None)
            write_json(experiment_dir / "status.json", status, replace=True)
            return status
        except BaseException as exc:
            status["phase"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            status["error"] = f"{type(exc).__name__}: {exc}"
            if status["current_seed"] is not None:
                status["last_summary"] = last_summary(seed_folder(experiment_dir, status["current_seed"]))
                status["seeds"][str(status["current_seed"])]["last_summary"] = status["last_summary"]
            write_json(experiment_dir / "status.json", status, replace=True)
            try:
                launch_worker(experiment_dir, "export")
            except Exception as report_error:
                print(f"REPORT_WARNING: {report_error}", file=sys.stderr, flush=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_replicates(args.experiment_dir, resume=args.resume)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; repeat the same command with --resume.\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
