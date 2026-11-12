
"""Entrenamiento DQN sobre el entorno propio Pac-Man en JAX."""

import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from dqn.collector import (
    iniciar_recolector,
    recolectar,
    almacenar_bloque,
)
from dqn.replay_buffer import ReplayBuffer
from dqn.dqn_training import (
    create_train_state,
    train_step,
    sync_target_network,
)


# Configuración
TOTAL_STEPS = 1_000_000
SEED = 2
NUM_ENVS = 4
PASOS_BLOQUE = 16
BUFFER_CAPACITY = 20_000
BATCH_SIZE = 32

GAMMA = 0.99
LEARNING_RATE = 1e-4
WARMUP_STEPS = 10_000
UPDATES_PER_BLOCK = 8
TARGET_SYNC_EVERY = 1_000

EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY_STEPS = 800_000

# Estabilidad del entrenamiento.
REWARD_SCALE = 0.001
HUBER_DELTA = 1.0
REWARD_SHAPING = False  # False para entrenar el DQN base.
POTENTIAL_SCALE = 10.0
GHOST_REWARD_WEIGHT = 1
GRAD_CLIP_NORM = 10.0

LOG_EVERY = 10_240
CHECKPOINT_EVERY = 200_000


def epsilon_actual(pasos, warmup):
    """Decaimiento lineal de epsilon."""
    progreso = min(
        max(pasos - warmup, 0) / EPSILON_DECAY_STEPS,
        1.0,
    )
    return EPSILON_START + progreso * (
        EPSILON_END - EPSILON_START
    )


def guardar_checkpoint(carpeta, state, pasos):
    """Guarda parámetros, optimizador y contador de actualizaciones."""
    contenido = {
        "params": state.params,
        "target_params": state.target_params,
        "opt_state": state.opt_state,
        "step": state.step,
    }

    contenido_cpu = jax.device_get(contenido)
    datos = serialization.to_bytes(contenido_cpu)

    destino = carpeta / f"checkpoint_{pasos:09d}.msgpack"
    temporal = destino.with_suffix(".tmp")

    temporal.write_bytes(datos)
    os.replace(temporal, destino)

    # Conservar solamente los tres checkpoints más recientes.
    checkpoints = sorted(carpeta.glob("checkpoint_*.msgpack"))
    for antiguo in checkpoints[:-5]:
        antiguo.unlink()

    print(f"Checkpoint guardado: {destino.name}", flush=True)


def registrar(carpeta, fila):
    """Agrega métricas a un archivo JSONL."""
    with (carpeta / "metrics.jsonl").open(
        "a", encoding="utf-8"
    ) as archivo:
        archivo.write(json.dumps(fila) + "\n")


def entrenar(total_steps, warmup, seed):
    bloque = NUM_ENVS * PASOS_BLOQUE

    if total_steps <= 0 or warmup < BATCH_SIZE:
        raise ValueError("Pasos o warmup inválidos.")

    # Los resultados quedan fuera del repositorio Git.
    carpeta = (
        Path.home()
        / "pacman_dqn_runs"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    carpeta.mkdir(parents=True)

    config = {
        "experiment": "M0_SEED_2",
        "seed": seed,
        "total_steps_requested": total_steps,
        "num_envs": NUM_ENVS,
        "pasos_bloque": PASOS_BLOQUE,
        "buffer_capacity": BUFFER_CAPACITY,
        "batch_size": BATCH_SIZE,
        "gamma": GAMMA,
        "learning_rate": LEARNING_RATE,
        "warmup_steps": warmup,
        "updates_per_block": UPDATES_PER_BLOCK,
        "target_sync_every": TARGET_SYNC_EVERY,
        "epsilon_start": EPSILON_START,
        "epsilon_end": EPSILON_END,
        "epsilon_decay_steps": EPSILON_DECAY_STEPS,
        "reward_scale": REWARD_SCALE,
        "reward_shaping": REWARD_SHAPING,
        "potential_scale": POTENTIAL_SCALE,
        "ghost_reward_weight": GHOST_REWARD_WEIGHT,
        "huber_delta": HUBER_DELTA,
        "grad_clip_norm": GRAD_CLIP_NORM,
    }

    (carpeta / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    key = jax.random.key(seed)
    key, key_red, key_entornos = jax.random.split(key, 3)

    state = create_train_state(
        key_red, LEARNING_RATE, GRAD_CLIP_NORM
    )
    estados, claves = iniciar_recolector(
        key_entornos, NUM_ENVS
    )
    buffer = ReplayBuffer(BUFFER_CAPACITY, seed=seed + 1)

    pasos = 0
    updates = 0
    recompensa_total = 0.0
    recompensa_objetos_total = 0.0
    recompensa_fantasmas_total = 0.0
    recompensa_entrenamiento_total = 0.0
    muertes = 0
    niveles = 0
    truncamientos = 0
    puntuaciones_episodios = []
    ultimas_metricas = None

    siguiente_log = LOG_EVERY
    siguiente_checkpoint = CHECKPOINT_EVERY
    inicio = time.perf_counter()

    print(f"GPU: {jax.devices()}", flush=True)
    print(f"Resultados: {carpeta}", flush=True)
    print("Comenzando entrenamiento...", flush=True)

    try:
        while pasos < total_steps:
            epsilon = epsilon_actual(pasos, warmup)

            # Interacción compilada en GPU.
            estados, claves, transiciones = recolectar(
                state.params,
                estados,
                claves,
                epsilon=epsilon,
                gamma=GAMMA,
                reward_shaping=REWARD_SHAPING,
                potential_scale=POTENTIAL_SCALE,
                ghost_reward_weight=GHOST_REWARD_WEIGHT,
                pasos=PASOS_BLOQUE,
            )

            # Transferir el bloque completo al Replay Buffer.
            resumen = almacenar_bloque(
                buffer, transiciones
            )

            pasos += bloque
            recompensa_total += resumen["recompensa_total"]
            recompensa_objetos_total += resumen["recompensa_objetos"]
            recompensa_fantasmas_total += resumen["recompensa_fantasmas"]
            recompensa_entrenamiento_total += (
                resumen["recompensa_entrenamiento_total"]
            )
            muertes += resumen["muertes"]
            niveles += resumen["niveles_completados"]
            truncamientos += resumen["truncamientos"]

            # Registrar puntuaciones solo de episodios acabados.
            if resumen["episodios_terminados"] > 0:
                terminados = np.asarray(
                    jax.device_get(transiciones["terminated"])
                )
                scores = np.asarray(
                    jax.device_get(transiciones["episode_score"])
                )
                puntuaciones_episodios.extend(
                    scores[terminados].tolist()
                )

            # Aprendizaje después del warmup.
            if pasos >= warmup and len(buffer) >= BATCH_SIZE:
                for _ in range(UPDATES_PER_BLOCK):
                    batch = buffer.sample(BATCH_SIZE)
                    state, ultimas_metricas = train_step(
                        state,
                        batch,
                        GAMMA,
                        REWARD_SCALE,
                        HUBER_DELTA,
                    )
                    updates += 1

                    if updates % TARGET_SYNC_EVERY == 0:
                        state = sync_target_network(state)

            # Registrar progreso.
            if pasos >= siguiente_log or pasos >= total_steps:
                transcurrido = time.perf_counter() - inicio

                loss = (
                    float(ultimas_metricas["loss"])
                    if ultimas_metricas is not None
                    else None
                )
                td = (
                    float(ultimas_metricas["td_abs_mean"])
                    if ultimas_metricas is not None
                    else None
                )

                if loss is not None and not math.isfinite(loss):
                    raise FloatingPointError(
                        "Loss no finita durante entrenamiento."
                    )

                score_mean = (
                    float(np.mean(puntuaciones_episodios))
                    if puntuaciones_episodios
                    else None
                )

                fila = {
                    "env_steps": pasos,
                    "updates": updates,
                    "epsilon": epsilon,
                    "loss": loss,
                    "td_abs_mean": td,
                    "buffer_size": len(buffer),
                    "reward_total_original": recompensa_total,
                    "reward_objects_total": recompensa_objetos_total,
                    "reward_ghosts_original_total": recompensa_fantasmas_total,
                    "reward_training_total": recompensa_entrenamiento_total,
                    "deaths": muertes,
                    "levels_cleared": niveles,
                    "truncations": truncamientos,
                    "episodes_finished": len(puntuaciones_episodios),
                    "train_episode_score_mean": score_mean,
                    "wall_time": transcurrido,
                    "steps_per_second": pasos / max(
                        transcurrido, 1e-9
                    ),
                }

                registrar(carpeta, fila)

                print(
                    f"Pasos: {pasos} | "
                    f"Updates: {updates} | "
                    f"Epsilon: {epsilon:.3f} | "
                    f"Loss: {loss} | "
                    f"Niveles: {niveles} | "
                    f"Score medio: {score_mean} | "
                    f"Recompensa fantasmas original: "
                    f"{recompensa_fantasmas_total:.1f}",
                    flush=True,
                )

                siguiente_log = pasos + LOG_EVERY

            # Checkpoint periódico.
            if pasos >= siguiente_checkpoint:
                guardar_checkpoint(carpeta, state, pasos)
                siguiente_checkpoint = pasos + CHECKPOINT_EVERY

    except KeyboardInterrupt:
        print("Entrenamiento interrumpido.", flush=True)

    # Guardar siempre al terminar normalmente o con Ctrl+C.
    guardar_checkpoint(carpeta, state, pasos)

    print(f"Pasos totales: {pasos}")
    print(f"Actualizaciones: {updates}")
    print(f"Niveles completados: {niveles}")
    print(f"Resultados: {carpeta}")
    print("ENTRENAMIENTO FINALIZADO")


if __name__ == "__main__":
    entrenar(TOTAL_STEPS, WARMUP_STEPS, SEED)
