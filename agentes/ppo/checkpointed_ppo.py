"""Experimento PPO de 10M pasos con reanudación desde el último bloque guardado.

Desde la raíz del repositorio: python -m ppo.checkpointed_ppo --run-dir RUTA
Para continuar, repetir el comando con --resume, la misma ruta y el mismo
--ghost-reward-scale si se cambió el valor predeterminado.
"""

import argparse
import csv
import hashlib
import io
import json
from numbers import Integral
import os
from pathlib import Path
import tempfile
import time

import jax
import numpy as np
from flax import serialization

from . import ppo_pacman as ppo


SEED = 0
EVAL_SEED = 1000
UPDATES_PER_CHECKPOINT = 122
EXPERIMENT_CONFIG = dict(ppo.CONFIG_BASE, TOTAL_TIMESTEPS=10_000_000, DEATH_PENALTY=10.0)
SOURCE_FILES = ("agentes/ppo/ppo_pacman.py", "agentes/ppo/checkpointed_ppo.py", "pacman_az/env.py", "pacman_az/maze.py")


def atomic_write(path, data, *, replace=False):
    """Publica el archivo completo; solo los informes derivados admiten reemplazo."""
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_bytes(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def prepare_runner(config, updates_per_checkpoint):
    config = dict(config)
    for name, default in (("SEED", SEED), ("EVAL_SEED", EVAL_SEED)):
        seed = config.get(name, default)
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError(f"{name} debe ser un entero entre 0 y 4294967295.")
        config[name] = int(seed)
    initialize, advance = ppo.make_runner(config)
    total = config["NUM_UPDATES"]
    if updates_per_checkpoint <= 0 or total <= 0 or total % updates_per_checkpoint:
        raise ValueError("Los bloques deben dividir exactamente el presupuesto de actualizaciones.")
    root = Path(ppo.RAIZ)
    config.update({
        "CHECKPOINT_VERSION": 1,
        "UPDATES_PER_CHECKPOINT": updates_per_checkpoint,
        "ACTUAL_TIMESTEPS": total * config["NUM_ENVS"] * config["NUM_STEPS"],
        "SOURCE_SHA256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_FILES},
    })
    return config, initialize, advance


def save_checkpoint(path, runner, config, updates, seconds, metrics):
    payload = {
        "config": config,
        "updates": updates,
        "training_seconds": seconds,
        "runner": serialization.to_state_dict(jax.device_get(runner)),
        "metrics": jax.device_get(metrics),
    }
    atomic_write(path, serialization.msgpack_serialize(payload))


def load_checkpoint(path, template, config, updates):
    payload = serialization.msgpack_restore(path.read_bytes())
    if payload["config"] != config or payload["updates"] != updates:
        raise ValueError("El checkpoint no coincide con la configuración, el código o el bloque esperado.")
    runner = serialization.from_state_dict(template, payload["runner"])
    expected_step = updates * config["UPDATE_EPOCHS"] * config["NUM_MINIBATCHES"]
    if int(runner[0].step) != expected_step:
        raise ValueError("El contador del optimizador no coincide con el progreso del checkpoint.")
    return jax.device_put(runner), float(payload["training_seconds"])


def summarize_evaluation(data):
    scores, levels = data["puntaje"], data["nivel"]
    pellets = ppo.env.TOTAL_PELLETS
    completion = np.where(levels >= 2, 100.0, 100.0 * (pellets - data["puntos_restantes"]) / pellets)
    deaths, steps = int(data["muertes"].sum()), int(data["pasos"].sum())
    return {
        "partidas_evaluadas": len(scores),
        "puntaje_medio": float(scores.mean()),
        "puntaje_std": float(scores.std()),
        "puntaje_max": int(scores.max()),
        "tablero_completado_pct": float(completion.mean()),
        "partidas_nivel_2": int((levels >= 2).sum()),
        "nivel_maximo": int(levels.max()),
        "muertes": deaths,
        "pasos_evaluacion": steps,
        "muertes_por_1000_pasos": 1000 * deaths / steps if steps else None,
        "partidas_terminadas": int(data["terminada"].sum()),
        **{key: int(data[key].sum()) for key in (
            "corte_sin_comer", "corte_limite_entorno", "corte_limite_evaluacion")},
    }


def save_evaluation(path, params, config, updates, seconds):
    data = ppo.evaluar_detallado(params, jax.random.PRNGKey(config["EVAL_SEED"]),
                                config["EVAL_EPISODES"], greedy=True, max_pasos=config["EVAL_MAX_PASOS"])
    data = {key: np.asarray(value) for key, value in data.items()}
    progress = {
        "actualizaciones": updates,
        "pasos_entorno": updates * config["NUM_ENVS"] * config["NUM_STEPS"],
        "segundos_entrenamiento_acum": seconds,
        **summarize_evaluation(data),
    }
    atomic_write(path, json_bytes({"progreso": progress, "partidas": {k: v.tolist() for k, v in data.items()}}))
    return progress


def save_progress(path, rows):
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        atomic_write(path, stream.getvalue().encode("utf-8"), replace=True)


def run_experiment(run_dir, config=None, *, resume=False, updates_per_checkpoint=UPDATES_PER_CHECKPOINT):
    """Ejecuta o reanuda un entrenamiento; cada bloque se guarda antes de evaluarlo."""
    run_dir = Path(run_dir)
    if config is None:
        config = EXPERIMENT_CONFIG
    config, initialize, advance = prepare_runner(config, updates_per_checkpoint)
    manifest = run_dir / "config.json"
    checkpoints_dir, evaluations_dir = run_dir / "checkpoints", run_dir / "evaluations"
    if resume:
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("La configuración o el código cambiaron; no se puede reanudar esta corrida.")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        checkpoints_dir.mkdir()
        evaluations_dir.mkdir()
        atomic_write(manifest, json_bytes(config))

    boundaries = range(updates_per_checkpoint, config["NUM_UPDATES"] + 1, updates_per_checkpoint)
    expected = [checkpoints_dir / f"checkpoint_{updates:06d}.msgpack" for updates in boundaries]
    saved = sorted(checkpoints_dir.glob("checkpoint_*.msgpack"))
    if saved != expected[:len(saved)]:
        raise ValueError("La secuencia de checkpoints no es continua o excede el presupuesto.")
    def evaluation_path(updates):
        return evaluations_dir / f"eval_{updates:06d}.json"

    runner = jax.jit(initialize)(jax.random.PRNGKey(config["SEED"]))
    seconds = 0.0
    completed = len(saved) * updates_per_checkpoint
    if saved:
        runner, seconds = load_checkpoint(saved[-1], runner, config, completed)

    progress = []
    for updates in boundaries[:len(saved)]:
        path = evaluation_path(updates)
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))["progreso"]
            if row["actualizaciones"] != updates:
                raise ValueError("Una evaluación no coincide con su checkpoint.")
        elif updates == completed:
            row = save_evaluation(path, runner[0].params, config, updates, seconds)
        else:
            raise ValueError("Falta la evaluación de un bloque anterior al último checkpoint.")
        progress.append(row)
    if progress:
        save_progress(run_dir / "progress.csv", progress)

    advance_block = jax.jit(lambda state: advance(state, updates_per_checkpoint))
    for updates, checkpoint in zip(boundaries[len(saved):], expected[len(saved):]):
        start = time.perf_counter()
        runner, metrics = jax.block_until_ready(advance_block(runner))
        seconds += time.perf_counter() - start
        save_checkpoint(checkpoint, runner, config, updates, seconds, metrics)
        print(f"Checkpoint: {updates * config['NUM_ENVS'] * config['NUM_STEPS']:,} pasos; evaluando.", flush=True)
        row = save_evaluation(evaluation_path(updates), runner[0].params, config, updates, seconds)
        progress.append(row)
        save_progress(run_dir / "progress.csv", progress)
        print(f"Puntaje medio: {row['puntaje_medio']:.1f}; nivel 2: {row['partidas_nivel_2']}/{row['partidas_evaluadas']}.",
              flush=True)

    final = run_dir / "params.msgpack"
    data = serialization.to_bytes(jax.device_get(runner[0].params))
    if final.exists():
        if final.read_bytes() != data:
            raise ValueError("Los parámetros finales no coinciden con el último checkpoint.")
    else:
        atomic_write(final, data)


def main():
    parser = argparse.ArgumentParser(description="PPO de 10M pasos, semilla 0 y penalización por muerte de 10.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Ruta nueva para guardar la corrida.")
    parser.add_argument("--resume", action="store_true", help="Continúa la corrida existente en la misma ruta.")
    parser.add_argument("--ghost-reward-scale", type=ppo.parse_ghost_reward_scale,
                        default=EXPERIMENT_CONFIG["GHOST_REWARD_SCALE"],
                        help="Multiplicador de puntos de fantasmas solo en entrenamiento (0 a 1; por defecto: 1).")
    args = parser.parse_args()
    try:
        config = dict(EXPERIMENT_CONFIG, GHOST_REWARD_SCALE=args.ghost_reward_scale)
        run_experiment(args.run_dir, config, resume=args.resume)
    except KeyboardInterrupt:
        parser.exit(130, "Entrenamiento interrumpido. Usa --resume con la misma ruta para continuar.\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
