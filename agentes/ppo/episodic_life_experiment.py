"""One fixed episodic-life target ablation; no reward or environment changes.

python -m ppo.episodic_life_experiment --experiment-dir NEW_DIRECTORY [--resume]
"""
import argparse
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

from .replicate_ppo import atomic_write, digest, exclusive_lock, read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "resultados/ppo/replicas_batch8_20261111_df696a5d/seeds/seed1"
INTERVAL = 976
ACTUAL_STEPS = 9_994_240
SOURCE_FILES = ("agentes/ppo/ppo_pacman.py", "agentes/ppo/checkpointed_ppo.py", "pacman_az/env.py", "pacman_az/maze.py",
                "agentes/ppo/replicate_ppo.py", "agentes/ppo/batch_experiment.py", "agentes/ppo/episodic_life_experiment.py")
NOTE = ("One factor: life loss is terminal for training targets and GAE only. Actual game states, "
        "pellets, score, raw rewards, reset rules and full-game evaluation stay unchanged. "
        "This changes the surrogate return per life; it is not policy-invariant shaping or a proven improvement.")


def load_private_source(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def isolated_modules(enabled=True):
    """Adapt private copies, never functions or globals of the shared PPO/environment modules."""
    core = load_private_source("ppo._episodic_life_core", "agentes/ppo/ppo_pacman.py")
    runner = load_private_source("ppo._episodic_life_checkpointed", "agentes/ppo/checkpointed_ppo.py")
    if enabled:
        real_env, real_reset, real_metrics = core.env, core.reset_auto, core.collect_step_metrics

        def life_step(state, action):
            following, info = real_env.step(state, action)
            # A simultaneous life loss and safety cut is a terminal learning target.
            learning_info = info.replace(terminated=info.terminated | info.died,
                                         truncated=info.truncated & ~info.died)
            return following, learning_info

        def actual_info(states, info):
            return info.replace(terminated=states.terminated, truncated=states.truncated)

        def actual_reset(states, info, rng):
            return real_reset(states, actual_info(states, info), rng)

        def actual_metrics(states, info):
            return real_metrics(states, actual_info(states, info))

        core.env = SimpleNamespace(**dict(vars(real_env), step=life_step))
        core.reset_auto = actual_reset
        core.collect_step_metrics = actual_metrics
    runner.ppo = core
    return core, runner


def build_plan(control_dir=CONTROL):
    control_dir = Path(control_dir).resolve()
    config = read_json(control_dir / "config.json")
    required = dict(SEED=1, EVAL_SEED=1000, NUM_ENVS=8, NUM_STEPS=128, UPDATE_EPOCHS=4, NUM_MINIBATCHES=4,
                    LR=.00025, ANNEAL_LR=True, GAMMA=.99, GAE_LAMBDA=.95, CLIP_EPS=.2,
                    VF_COEF=.5, MAX_GRAD_NORM=.5, ENT_COEF=.01, REWARD_SCALE=.1, DEATH_PENALTY=0., GHOST_REWARD_SCALE=1.,
                    TOTAL_TIMESTEPS=ACTUAL_STEPS, ACTUAL_TIMESTEPS=ACTUAL_STEPS, NUM_UPDATES=9760,
                    MINIBATCH_SIZE=256, UPDATES_PER_CHECKPOINT=INTERVAL, EVAL_EPISODES=64, EVAL_MAX_PASOS=10_000)
    if any(config.get(name) != value for name, value in required.items()):
        raise ValueError("Control does not match the fixed batch8 seed1 protocol.")
    for name, expected in config["SOURCE_SHA256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A pinned control source changed: {name}")
    final = control_dir / "evaluations" / f"eval_{config['NUM_UPDATES']:06d}.json"
    receipt = read_json(control_dir / "complete.json")
    if receipt["model_sha256"] != digest(control_dir / "params.msgpack") or receipt["final_evaluation_sha256"] != digest(final):
        raise ValueError("The preserved control completion receipt changed.")
    sources = {name: digest(ROOT / name) for name in SOURCE_FILES}
    adapted = dict(config, EPISODIC_LIFE_TARGETS=True, ADAPTER_SHA256=sources["agentes/ppo/episodic_life_experiment.py"])
    return dict(version=1, control_dir=str(control_dir), config=adapted, updates_per_checkpoint=INTERVAL,
                source_sha256=sources, control_sha256={str(path.relative_to(control_dir)): digest(path)
                    for path in (control_dir / "config.json", control_dir / "params.msgpack", final, control_dir / "complete.json")},
                factor="life_loss_terminal_for_targets_only", explanation=NOTE)


def verify_plan(experiment_dir, plan):
    if build_plan(plan["control_dir"]) != plan:
        raise ValueError("Control, configuration or experiment source changed; resume is refused.")
    for name, expected in plan["source_sha256"].items():
        if digest(experiment_dir / "sources" / name) != expected:
            raise ValueError(f"An immutable source copy changed: {name}")


def export_reports(experiment_dir, plan):
    """Read only committed checkpoints/evaluations; replace derived reports in this new experiment."""
    from . import batch_experiment as batch
    import matplotlib.pyplot as plt
    run, config = experiment_dir / "run", plan["config"]
    diagnostics = batch.diagnostic_rows(run, config)
    if diagnostics:
        batch.save_csv(experiment_dir / "diagnostics.csv", diagnostics)
        batch.draw_diagnostics(diagnostics, experiment_dir / "diagnostics.png")
    control = {r["pasos_entorno"]: r for r in batch.evaluation_rows(Path(plan["control_dir"]))}
    variant = batch.evaluation_rows(run)
    rows = []
    for current in variant:
        old = control[current["pasos_entorno"]]
        if (old["partidas_evaluadas"], current["partidas_evaluadas"]) != (64, 64):
            raise ValueError("Both evaluations must retain all64 games.")
        row = dict(environment_steps=current["pasos_entorno"])
        for label, values in (("control", old), ("episodic_life", current)):
            row.update({f"{label}_{key}": values[key] for key in (
                "partidas_nivel_2", "puntaje_medio", "tablero_completado_pct", "muertes_por_1000_pasos",
                "corte_sin_comer", "corte_limite_entorno", "corte_limite_evaluacion")})
        rows.append(row)
    if not rows:
        return
    batch.save_csv(experiment_dir / "comparison.csv", rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key, title in zip(axes, ("partidas_nivel_2", "tablero_completado_pct", "puntaje_medio"),
            ("Partidas que alcanzan nivel 2 (de 64)", "Primer tablero completado (%)", "Puntaje bruto medio")):
        for prefix, label, color in (("control", "Control: partida completa", "#4169a1"),
                                     ("episodic_life", "Corte de aprendizaje por vida", "#008675")):
            ax.plot([r["environment_steps"] / 1e6 for r in rows], [r[f"{prefix}_{key}"] for r in rows],
                    "-o", label=label, color=color, markersize=4)
        ax.set(title=title, xlabel="Pasos de entorno (millones)")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Una semilla, un factor: misma recompensa y evaluación de partidas completas")
    fig.savefig(experiment_dir / "comparison.png", dpi=140)
    plt.close(fig)
    write_json(experiment_dir / "comparison.json", dict(partial=len(rows) != 10, matched_evaluations=len(rows),
        explanation=NOTE, latest=rows[-1], training_seed=1, eval_seed=1000), replace=True)


def run_experiment(experiment_dir, *, resume=False, control_dir=CONTROL):
    experiment_dir = Path(experiment_dir).resolve()
    if not resume:
        experiment_dir.mkdir(parents=True, exist_ok=False)
    with exclusive_lock(experiment_dir / "process.lock"):
        if resume:
            plan = read_json(experiment_dir / "plan.json")
            if Path(plan["control_dir"]) != Path(control_dir).resolve():
                raise ValueError("The control path changed.")
            verify_plan(experiment_dir, plan)
        else:
            plan = build_plan(control_dir)
            for name, expected in plan["source_sha256"].items():
                data = (ROOT / name).read_bytes()
                if digest(ROOT / name) != expected:
                    raise ValueError("Sources changed while creating the plan.")
                target = experiment_dir / "sources" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(target, data)
            write_json(experiment_dir / "plan.json", plan)
        status = dict(phase="training", training_seed=1, last_summary=None, explanation=NOTE)
        write_json(experiment_dir / "status.json", status, replace=True)
        failure = None
        try:
            _, runner = isolated_modules(enabled=True)
            run = experiment_dir / "run"
            runner.run_experiment(run, plan["config"], resume=run.exists(), updates_per_checkpoint=INTERVAL)
            verify_plan(experiment_dir, plan)
            final = run / "evaluations" / f"eval_{plan['config']['NUM_UPDATES']:06d}.json"
            receipt = dict(model_sha256=digest(run / "params.msgpack"), final_evaluation_sha256=digest(final),
                           actual_interactions=ACTUAL_STEPS, training_seed=1, explanation=NOTE)
            complete = experiment_dir / "complete.json"
            if complete.exists():
                if read_json(complete) != receipt:
                    raise ValueError("The immutable completion receipt changed.")
            else:
                write_json(complete, receipt)
            status.update(phase="completed", last_summary=read_json(final)["progreso"])
            write_json(experiment_dir / "status.json", status, replace=True)
        except BaseException as exc:
            failure = exc
            saved = sorted((experiment_dir / "run/evaluations").glob("eval_*.json"))
            status.update(phase="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                          error=f"{type(exc).__name__}: {exc}",
                          last_summary=read_json(saved[-1])["progreso"] if saved else None)
            write_json(experiment_dir / "status.json", status, replace=True)
            raise
        finally:
            try:
                export_reports(experiment_dir, plan)
                verify_plan(experiment_dir, plan)
            except Exception as exc:
                if failure is None:
                    status.update(phase="failed", error=f"{type(exc).__name__}: {exc}")
                    write_json(experiment_dir / "status.json", status, replace=True)
                    raise
                print(f"REPORT_WARNING: {exc}", file=sys.stderr, flush=True)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_experiment(args.experiment_dir, resume=args.resume)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; repeat the same command with --resume.\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
