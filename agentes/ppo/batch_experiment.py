"""Matched-interaction PPO batch comparison.

    python -m ppo.batch_experiment --experiment-dir NEW_DIRECTORY [--resume]

Only the training batch changes:64 environments ->8. The nominal timestep
request is aligned to the control's actual9,994,240 interactions, not increased.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from flax import serialization

from . import checkpointed_ppo as checkpointed
from . import ppo_pacman as ppo
from .search_ppo import exclusive_lock


CONTROL = Path(ppo.RAIZ) / "resultados/ppo/search_first_level_20261110_4ea91dff/trials/screen_02"
ACTUAL_STEPS = 9_994_240
INTERVAL = 976
SOURCE_FILES = checkpointed.SOURCE_FILES + ("agentes/ppo/search_ppo.py", "agentes/ppo/batch_experiment.py")
DIAGNOSTICS = ("approx_kl", "clip_fraction", "explained_variance")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def inventory(folder):
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def experiment_config(control):
    """Do not inherit old derived/source fields or silently use new defaults."""
    config = {key: control[key] for key in ppo.CONFIG_BASE}
    config.update({key: control[key] for key in ("SEED", "EVAL_SEED")})
    required = dict(NUM_ENVS=64, NUM_STEPS=128, NUM_MINIBATCHES=4, UPDATE_EPOCHS=4,
                    GAMMA=.99, ENT_COEF=.01, REWARD_SCALE=.1, DEATH_PENALTY=0.,
                    GHOST_REWARD_SCALE=1., SEED=0, EVAL_SEED=1000,
                    EVAL_EPISODES=64, EVAL_MAX_PASOS=10_000, ANNEAL_LR=True)
    if any(config[key] != value for key, value in required.items()):
        raise ValueError("The control is not the approved original-reward screen_02 configuration.")
    if control["ACTUAL_TIMESTEPS"] != ACTUAL_STEPS:
        raise ValueError("Unexpected control interaction budget.")
    config.update(NUM_ENVS=8, TOTAL_TIMESTEPS=ACTUAL_STEPS)
    return config


def build_plan(control_dir=CONTROL):
    control_dir = Path(control_dir).resolve()
    control = read_json(control_dir / "config.json")
    for name in ("pacman_az/env.py", "pacman_az/maze.py"):
        if digest(Path(ppo.RAIZ) / name) != control["SOURCE_SHA256"][name]:
            raise ValueError(f"The environment differs from the control: {name}")
    config, _, _ = checkpointed.prepare_runner(experiment_config(control), INTERVAL)
    if (config["NUM_UPDATES"], config["MINIBATCH_SIZE"], config["ACTUAL_TIMESTEPS"]) != (9760, 256, ACTUAL_STEPS):
        raise ValueError("The matched batch/update arithmetic is inconsistent.")
    sources = {name: digest(Path(ppo.RAIZ) / name) for name in SOURCE_FILES}
    return dict(version=1, control_dir=str(control_dir), control_sha256=inventory(control_dir),
        source_sha256=sources, config=config, updates_per_checkpoint=INTERVAL,
        control_nominal_timesteps=control["TOTAL_TIMESTEPS"],
        matched_actual_timesteps=ACTUAL_STEPS, factor=dict(NUM_ENVS=[64, 8]),
        derived=dict(rollout_samples=[8192, 1024], minibatch_samples=[2048, 256],
                     updates=[1220, 9760], optimizer_steps=[19520, 156160]),
        budget_note="TOTAL_TIMESTEPS9,994,240 aligns the old rounded10M budget; only training batch is intentionally changed.",
        caveat="Same seed does not produce identical rollouts with a different environment batch. One training seed, no holdout.")


def verify_plan(experiment_dir, plan):
    if build_plan(Path(plan["control_dir"])) != plan:
        raise ValueError("Configuration, source, or preserved control changed; resume is refused.")
    for name, expected in plan["source_sha256"].items():
        if digest(experiment_dir / "sources" / name) != expected:
            raise ValueError(f"An immutable source copy changed: {name}")


def save_csv(path, rows):
    import csv
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        checkpointed.atomic_write(path, stream.getvalue().encode("utf-8"), replace=True)


def diagnostic_rows(run_dir, config):
    rows, previous = [], 0
    for path in sorted((run_dir / "checkpoints").glob("checkpoint_*.msgpack")):
        payload = serialization.msgpack_restore(path.read_bytes())
        update = int(payload["updates"])
        metrics = {key: np.asarray(value) for key, value in payload["metrics"].items()}
        if payload["config"] != config or update != previous + config["UPDATES_PER_CHECKPOINT"]:
            raise ValueError("Saved diagnostic checkpoints are not contiguous or match a different configuration.")
        if any(key not in metrics for key in DIAGNOSTICS):
            raise ValueError("This checkpoint lacks the approved PPO diagnostics.")
        count = update - previous
        if any(value.shape != (count,) for value in metrics.values()):
            raise ValueError("Diagnostics must contain exactly one scalar per PPO update.")
        required_finite = ("approx_kl", "clip_fraction", "perdida_valor", "perdida_actor", "entropia")
        for key, value in metrics.items():
            if np.isinf(value).any() or (key in required_finite and not np.isfinite(value).all()):
                raise ValueError(f"Invalid non-finite training diagnostic: {key} in {path.name}")
        for i in range(count):
            number = previous + i + 1
            row = dict(update=number, environment_steps=number * config["NUM_ENVS"] * config["NUM_STEPS"],
                       optimizer_steps=number * config["UPDATE_EPOCHS"] * config["NUM_MINIBATCHES"])
            row.update({key: value[i].item() if np.isfinite(value[i]) else "" for key, value in metrics.items()})
            rows.append(row)
        previous = update
    return rows


def evaluation_rows(run_dir):
    result = []
    for path in sorted((run_dir / "evaluations").glob("eval_*.json")):
        document = read_json(path)
        row = document["progreso"]
        actual = checkpointed.summarize_evaluation({k: np.asarray(v) for k, v in document["partidas"].items()})
        if any(not np.isclose(row[key], value, rtol=1e-10, atol=1e-8) for key, value in actual.items()):
            raise ValueError(f"An evaluation summary no longer matches its games: {path}")
        result.append(row)
    return result


def comparison_rows(control, variant):
    by_step = {row["pasos_entorno"]: row for row in control}
    result = []
    for row in variant:
        if row["pasos_entorno"] not in by_step:
            raise ValueError("Evaluation horizons are not exactly matched.")
        old = by_step[row["pasos_entorno"]]
        if (old["partidas_evaluadas"], row["partidas_evaluadas"]) != (64, 64):
            raise ValueError("Both compared evaluations must retain all64 games.")
        result.append(dict(environment_steps=row["pasos_entorno"],
            control_updates=old["actualizaciones"], batch8_updates=row["actualizaciones"],
            **{f"{prefix}_{metric}": data[metric] for prefix, data in (("control", old), ("batch8", row))
               for metric in ("partidas_nivel_2", "tablero_completado_pct", "puntaje_medio", "puntaje_std",
                              "muertes_por_1000_pasos", "corte_sin_comer", "corte_limite_entorno", "corte_limite_evaluacion")}))
    return result


def draw_diagnostics(rows, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    titles = ("KL aproximada: promedio de minibatches y épocas", "Fracción fuera del clip",
              "Varianza explicada: crítico antes de actualizar")
    for ax, key, title in zip(axes, DIAGNOSTICS, titles):
        x = np.array([r["environment_steps"] for r in rows]) / 1e6
        y = np.array([float(r[key]) if r[key] != "" else np.nan for r in rows])
        ax.plot(x, y, color="#2878a9", linewidth=.7, alpha=.8)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Pasos de entorno (millones)")
    axes[1].set_ylim(-.02, 1.02)
    fig.suptitle("PPO con lote1024: diagnóstico durante entrenamiento (una semilla)", fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_comparison(rows, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for ax, metric, title in zip(axes, ("partidas_nivel_2", "tablero_completado_pct", "puntaje_medio"),
            ("Partidas que alcanzan nivel2 (de64)", "Avance medio del primer tablero (%)", "Puntaje bruto medio")):
        for prefix, label, color in (("control", "Control: lote8192", "#627ba4"), ("batch8", "Nuevo: lote1024", "#008675")):
            ax.plot([r["environment_steps"] / 1e6 for r in rows], [r[f"{prefix}_{metric}"] for r in rows],
                    "-o", color=color, label=label, markersize=4)
        ax.set(title=title, xlabel="Pasos de entorno (millones)")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Evaluación greedy: mismos64 inicios y pasos; una semilla, sin holdout", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_reports(experiment_dir, plan):
    """Only derived reports are replaced; raw checkpoints/evaluations remain untouched."""
    run = experiment_dir / "run"
    rows = diagnostic_rows(run, plan["config"])
    if rows:
        save_csv(experiment_dir / "diagnostics.csv", rows)
        draw_diagnostics(rows, experiment_dir / "diagnostics.png")
    matches = comparison_rows(evaluation_rows(Path(plan["control_dir"])), evaluation_rows(run))
    if not matches:
        return
    save_csv(experiment_dir / "comparison.csv", matches)
    draw_comparison(matches, experiment_dir / "comparison.png")
    last = matches[-1]
    report = (
        "PPO: comparación de lote8192 frente a lote1024\n\n"
        f"Último punto guardado: {last['environment_steps']:,} interacciones; {len(matches)} de10 evaluaciones.\n"
        f"Nivel2: control {last['control_partidas_nivel_2']}/64; lote pequeño {last['batch8_partidas_nivel_2']}/64.\n"
        f"Primer tablero: {last['control_tablero_completado_pct']:.2f}% frente a {last['batch8_tablero_completado_pct']:.2f}%.\n"
        f"Puntaje bruto: {last['control_puntaje_medio']:.2f} frente a {last['batch8_puntaje_medio']:.2f}.\n\n"
        "Sólo cambió NUM_ENVS de64 a8: rollout1024, minibatch256. Se conservaron128 pasos por entorno,\n"
        "4 épocas y4 minibatches, gamma0,99, entropía0,01 y recompensa original×0,1.\n"
        "No hay penalización por muerte ni reducción de puntos por fantasmas. Evaluación greedy64/key1000,\n"
        "máximo10000 pasos; se incluyen todas las partidas, también las cortadas.\n"
        "El objetivo nominal se alineó a9 994 240 pasos efectivos, exactamente los mismos del control10M.\n"
        "Hay9760 actualizaciones y156160 pasos del optimizador frente a1220 y19520 en el control;\n"
        "ambos recorren el presupuesto con reducción lineal de la tasa de aprendizaje.\n\n"
        "Una sola semilla; misma semilla no implica los mismos rollouts con distinto número de entornos.\n"
        "Estos resultados son descriptivos: no prueban una mejora general, no usan holdoutkey2000 ni semillas extra.\n"
        "KL/fracción de clip se promedian sobre minibatches/épocas; varianza explicada usa valores preactualización.\n"
        "La varianza explicada puede ser indefinida si los targets son constantes; se deja vacía, no en cero.\n"
        "El control se eligió entre cuatro candidatos usando los mismos inicios de tuning; esta comparación\n"
        "no es una evaluación independiente ni libre del sesgo de selección.\n"
        "El control no tiene KL, clip_fraction ni varianza explicada históricas: faltan, no valen cero.\n")
    checkpointed.atomic_write(experiment_dir / "conclusiones.txt", report.encode("utf-8"), replace=True)


def run_comparison(experiment_dir, *, resume=False, control_dir=CONTROL):
    experiment_dir = Path(experiment_dir).resolve()
    if resume:
        if not experiment_dir.is_dir():
            raise ValueError("The experiment does not exist; resume cannot create a new plan.")
    else:
        experiment_dir.mkdir(parents=True, exist_ok=False)
    with exclusive_lock(experiment_dir / "process.lock"):
        if resume:
            plan = read_json(experiment_dir / "plan.json")
            if Path(plan["control_dir"]) != Path(control_dir).resolve():
                raise ValueError("The preserved control changed.")
            verify_plan(experiment_dir, plan)
        else:
            plan = build_plan(control_dir)
            for name, expected in plan["source_sha256"].items():
                data = (Path(ppo.RAIZ) / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("Sources changed while the plan was being written.")
                target = experiment_dir / "sources" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                checkpointed.atomic_write(target, data)
            checkpointed.atomic_write(experiment_dir / "plan.json", checkpointed.json_bytes(plan))
        failure = None
        try:
            run = experiment_dir / "run"
            checkpointed.run_experiment(run, plan["config"], resume=run.exists(),
                                        updates_per_checkpoint=INTERVAL)
            verify_plan(experiment_dir, plan)
            final_evaluation = run / "evaluations" / f"eval_{plan['config']['NUM_UPDATES']:06d}.json"
            receipt = dict(model_sha256=digest(run / "params.msgpack"),
                           final_evaluation_sha256=digest(final_evaluation), actual_interactions=ACTUAL_STEPS,
                           optimizer_steps=156160)
            complete = experiment_dir / "complete.json"
            if complete.exists():
                if read_json(complete) != receipt:
                    raise ValueError("An immutable completion receipt changed.")
            else:
                checkpointed.atomic_write(complete, checkpointed.json_bytes(receipt))
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                export_reports(experiment_dir, plan)
                verify_plan(experiment_dir, plan)
            except Exception as exc:
                if failure is None:
                    raise
                print(f"REPORT_WARNING: {exc}", file=sys.stderr, flush=True)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_comparison(args.experiment_dir, resume=args.resume)
    except KeyboardInterrupt:
        parser.exit(130, "Interrumpido; reanuda el mismo --experiment-dir con --resume.\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
