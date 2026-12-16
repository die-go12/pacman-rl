"""Fixed episodic-life replications on training seeds0 and2; seed1 is preserved, not rerun.

python -m ppo.replicate_episodic_life --experiment-dir NEW_DIRECTORY [--resume]
The parent imports only the standard library and stdlib-only orchestration helpers.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from . import replicate_ppo as shared
from .replicate_ppo import atomic_write, digest, exclusive_lock, read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "resultados/ppo/episodic_life_seed1_20261111_beff2529"
CONTROLS = {0: ROOT / "resultados/ppo/batch8_20261111_0d8a9d4d/run",
    1: ROOT / "resultados/ppo/replicas_batch8_20261111_df696a5d/seeds/seed1",
    2: ROOT / "resultados/ppo/replicas_batch8_20261111_df696a5d/seeds/seed2"}
PROTOCOL = dict(shared.PROTOCOL, SEED=1, EPISODIC_LIFE_TARGETS=True)
seed_folder = shared.seed_folder
completed_seed = shared.completed_seed


def seed_config(plan, seed):
    if type(seed) is not int or seed not in plan["seeds"]:
        raise ValueError("Only the declared new training seeds0 and2 are allowed.")
    return dict(plan["config"], SEED=seed)


def pin_model(folder, receipt_path, inputs):
    config = read_json(folder / "config.json")
    evaluation = shared.final_evaluation(folder, config)
    shared.validate_evaluation(read_json(evaluation), config)
    receipt = read_json(receipt_path)
    if (receipt["model_sha256"] != digest(folder / "params.msgpack")
            or receipt["final_evaluation_sha256"] != digest(evaluation)):
        raise ValueError("A preserved model completion receipt changed.")
    for path in (folder / "config.json", folder / "params.msgpack", evaluation, receipt_path):
        inputs[str(path)] = digest(path)
    return config


def build_plan(pilot_dir=PILOT, controls=None):
    pilot_dir = Path(pilot_dir).resolve()
    controls = CONTROLS if controls is None else {int(k): Path(v).resolve() for k, v in controls.items()}
    if set(controls) != {0, 1, 2}:
        raise ValueError("All three matched-seed controls are required.")
    inputs = {}
    config = pin_model(pilot_dir / "run", pilot_dir / "complete.json", inputs)
    if any(config.get(name) != value for name, value in PROTOCOL.items()):
        raise ValueError("The pilot does not match the approved episodic-life seed1 protocol.")
    pilot_plan_path = pilot_dir / "plan.json"
    pilot_plan = read_json(pilot_plan_path)
    if pilot_plan["config"] != config or config["ADAPTER_SHA256"] != digest(ROOT / "agentes/ppo/episodic_life_experiment.py"):
        raise ValueError("The pilot adapter or configuration changed.")
    inputs[str(pilot_plan_path)] = digest(pilot_plan_path)
    for name, expected in pilot_plan["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A pinned pilot source changed: {name}")
    references = {}
    raw = {k: v for k, v in config.items() if k not in ("EPISODIC_LIFE_TARGETS", "ADAPTER_SHA256")}
    for seed, folder in controls.items():
        receipt = folder / "complete.json"
        if not receipt.exists():
            receipt = folder.parent / "complete.json"
        control = pin_model(folder, receipt, inputs)
        if control != dict(raw, SEED=seed):
            raise ValueError("A matched-seed control differs beyond the episodic-life intervention.")
        references[str(seed)] = dict(folder=str(folder), receipt=str(receipt))
    sources = dict(pilot_plan["source_sha256"])
    sources["agentes/ppo/replicate_episodic_life.py"] = digest(Path(__file__))
    return dict(version=1, pilot_dir=str(pilot_dir), controls={str(k): str(v) for k,v in controls.items()},
        control_refs=references, config=config, seeds=[0, 2], updates_per_checkpoint=config["UPDATES_PER_CHECKPOINT"],
        source_sha256=sources, input_sha256=inputs,
        note="Only training SEED changes from the episodic-life pilot. Seed1 is reused, not rerun. "
             "Two new fixed budgets, no extra candidates, no holdout, no automatic retry.")


def verify_plan(experiment_dir, plan):
    if build_plan(plan["pilot_dir"], plan["controls"]) != plan:
        raise ValueError("Pilot, controls, protocol or source changed; resume is refused.")
    for name, expected in plan["source_sha256"].items():
        if digest(experiment_dir / "sources" / name) != expected:
            raise ValueError(f"An immutable source copy changed: {name}")


def launch_worker(experiment_dir, phase, seed=""):
    command = "import sys; from ppo.replicate_episodic_life import run_worker; run_worker(*sys.argv[1:])"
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
        from .episodic_life_experiment import isolated_modules
        from . import batch_experiment as batch
        _, runner = isolated_modules(enabled=True)
        run = seed_folder(experiment_dir, seed)
        runner.run_experiment(run, config, resume=run.exists(), updates_per_checkpoint=plan["updates_per_checkpoint"])
        verify_plan(experiment_dir, plan)
        batch.evaluation_rows(run)
        write_json(run / "complete.json", shared.completion_receipt(run, config))


def export_reports(experiment_dir, plan=None):
    """Run in a separate CPU worker; only new derived reports are replaced."""
    experiment_dir = Path(experiment_dir).resolve()
    plan = read_json(experiment_dir / "plan.json") if plan is None else plan
    verify_plan(experiment_dir, plan)
    from . import batch_experiment as batch
    import matplotlib.pyplot as plt
    control_models, variant_models, comparisons = [], [], []
    for seed in (0, 1, 2):
        control = Path(plan["controls"][str(seed)])
        control_evaluations = batch.evaluation_rows(control)
        document = read_json(control / "evaluations" / f"eval_{plan['config']['NUM_UPDATES']:06d}.json")
        control_models.append(dict(training_seed=seed, summary=document["progreso"], games=document["partidas"]))
        run = Path(plan["pilot_dir"]) / "run" if seed == 1 else seed_folder(experiment_dir, seed)
        config = dict(plan["config"], SEED=seed)
        if seed != 1 and run.exists():
            diagnostic_rows = batch.diagnostic_rows(run, config)
            if diagnostic_rows:
                batch.save_csv(experiment_dir / f"diagnostics_seed{seed}.csv", diagnostic_rows)
                batch.draw_diagnostics(diagnostic_rows, experiment_dir / f"diagnostics_seed{seed}.png")
        variant_evaluations = batch.evaluation_rows(run)
        old_by_step = {row["pasos_entorno"]: row for row in control_evaluations}
        for row in variant_evaluations:
            old = old_by_step[row["pasos_entorno"]]
            if (old["partidas_evaluadas"], row["partidas_evaluadas"]) != (config["EVAL_EPISODES"], config["EVAL_EPISODES"]):
                raise ValueError("Matched evaluations must include every game.")
            comparison = dict(training_seed=seed, environment_steps=row["pasos_entorno"])
            for label, values in (("control", old), ("episodic_life", row)):
                comparison.update({f"{label}_{key}": values[key] for key in (
                    "partidas_nivel_2", "puntaje_medio", "tablero_completado_pct", "muertes_por_1000_pasos",
                    "corte_sin_comer", "corte_limite_entorno", "corte_limite_evaluacion")})
            comparisons.append(comparison)
        if seed == 1 or completed_seed(experiment_dir, plan, seed):
            document = read_json(shared.final_evaluation(run, config))
            variant_models.append(dict(training_seed=seed, summary=document["progreso"], games=document["partidas"]))
    report = shared.aggregate_models(variant_models)
    available = set(report["completed_training_seeds"])
    report["matched_controls"] = shared.aggregate_models([m for m in control_models if m["training_seed"] in available])
    report["all_controls"] = shared.aggregate_models(control_models)
    report["pilot_seed1_retrained"] = False
    report["intervention"] = "Life-loss target and GAE cuts only; rewards, game resets and full-game evaluation unchanged."
    write_json(experiment_dir / "aggregate.json", report, replace=True)
    rows = []
    for label, models in (("control", control_models), ("episodic_life", variant_models)):
        for model in models:
            summary = model["summary"]
            rows.append(dict(method=label, training_seed=model["training_seed"], partial=report["partial"],
                evaluation_games=summary["partidas_evaluadas"], level2_games=summary["partidas_nivel_2"],
                level2_rate=summary["partidas_nivel_2"] / summary["partidas_evaluadas"],
                score_mean=summary["puntaje_medio"], score_std_games=summary["puntaje_std"],
                board_coverage_percent=summary["tablero_completado_pct"],
                environment_cuts=summary["corte_sin_comer"] + summary["corte_limite_entorno"],
                evaluation_caps=summary["corte_limite_evaluacion"]))
    batch.save_csv(experiment_dir / "aggregate.csv", rows)
    batch.save_csv(experiment_dir / "comparison.csv", comparisons)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(axes, ("score_mean", "level2_rate"), ("Puntaje bruto medio", "Fracción que alcanza nivel 2")):
        for method, offset, color, label in (("control", -.18, "#4169a1", "Control"),
                ("episodic_life", .18, "#008675", "Corte de aprendizaje por vida")):
            values = [r for r in rows if r["method"] == method]
            ax.bar([r["training_seed"] + offset for r in values], [r[key] for r in values], width=.36, label=label, color=color)
        ax.set(title=title, xlabel="Semilla de entrenamiento", xticks=[0,1,2])
        ax.grid(axis="y", alpha=.2)
    axes[1].set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{'PARCIAL' if report['partial'] else 'FINAL'}: {len(variant_models)}/3 modelos; mismos inicios, sin holdout")
    fig.savefig(experiment_dir / "aggregate.png", dpi=140)
    plt.close(fig)
    verify_plan(experiment_dir, plan)
    return report


def run_replicates(experiment_dir, *, resume=False, pilot_dir=PILOT, controls=None):
    experiment_dir = Path(experiment_dir).resolve()
    if not resume:
        experiment_dir.mkdir(parents=True, exist_ok=False)
    with exclusive_lock(experiment_dir / "process.lock"):
        if resume:
            plan = read_json(experiment_dir / "plan.json")
            if Path(plan["pilot_dir"]) != Path(pilot_dir).resolve():
                raise ValueError("The pilot path changed.")
            if controls is not None and {str(k): str(Path(v).resolve()) for k,v in controls.items()} != plan["controls"]:
                raise ValueError("The matched controls changed.")
            verify_plan(experiment_dir, plan)
        else:
            plan = build_plan(pilot_dir, controls)
            (experiment_dir / "seeds").mkdir()
            for name, expected in plan["source_sha256"].items():
                if digest(ROOT / name) != expected:
                    raise ValueError("Sources changed while creating the plan.")
                target = experiment_dir / "sources" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(target, (ROOT / name).read_bytes())
            write_json(experiment_dir / "plan.json", plan)
        pilot_summary = shared.last_summary(Path(plan["pilot_dir"]) / "run")
        status = dict(phase="training", current_seed=None, last_summary=None,
            seeds={"1": dict(state="completed_reference", last_summary=pilot_summary)}, pilot_seed1_retrained=False)
        for seed in plan["seeds"]:
            status["seeds"][str(seed)] = dict(state="completed" if completed_seed(experiment_dir, plan, seed) else "pending",
                last_summary=shared.last_summary(seed_folder(experiment_dir, seed)))
        try:
            for seed in plan["seeds"]:
                status.update(current_seed=seed, phase="training")
                if not completed_seed(experiment_dir, plan, seed):
                    status["seeds"][str(seed)]["state"] = "running"
                    write_json(experiment_dir / "status.json", status, replace=True)
                    launch_worker(experiment_dir, "train", seed)
                    if not completed_seed(experiment_dir, plan, seed):
                        raise ValueError("Worker exited without a completed replica.")
                status["last_summary"] = shared.last_summary(seed_folder(experiment_dir, seed))
                status["seeds"][str(seed)] = dict(state="completed", last_summary=status["last_summary"])
                status["phase"] = "exporting"
                write_json(experiment_dir / "status.json", status, replace=True)
                launch_worker(experiment_dir, "export")
            verify_plan(experiment_dir, plan)
            status.update(phase="completed", current_seed=None)
            write_json(experiment_dir / "status.json", status, replace=True)
            return status
        except BaseException as exc:
            status.update(phase="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=f"{type(exc).__name__}: {exc}")
            if status["current_seed"] is not None:
                seed = status["current_seed"]
                status["last_summary"] = shared.last_summary(seed_folder(experiment_dir, seed))
                status["seeds"][str(seed)].update(state=status["phase"], last_summary=status["last_summary"])
            write_json(experiment_dir / "status.json", status, replace=True)
            try:
                launch_worker(experiment_dir, "export")
            except Exception as error:
                print(f"REPORT_WARNING: {error}", file=sys.stderr, flush=True)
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
