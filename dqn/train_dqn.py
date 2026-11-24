
"""Entrenamiento DQN sobre el entorno propio Pac-Man en JAX."""

import argparse
import json
import math
import os
import re
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from dqn.collector import (
    RECOMPENSA_PELLETS,
    iniciar_recolector,
    recolectar,
    almacenar_bloque,
    almacenar_bloque_gpu,
)
from dqn.replay_buffer import ReplayBuffer, ReplayBufferGPU
from dqn.dqn_training import (
    create_train_state,
    train_step,
    sync_target_network,
)


# Configuración
TOTAL_STEPS = 1_000_000
SEED = 3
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
EPSILON_DECAY_STEPS = 300_000

# Estabilidad del entrenamiento.
REWARD_SCALE = 0.001
HUBER_DELTA = 1.0
GRAD_CLIP_NORM = 10.0

LOG_EVERY = 10_240
CHECKPOINT_EVERY = 200_000


def epsilon_actual(
    pasos, warmup, epsilon_end=EPSILON_END, epsilon_decay_steps=EPSILON_DECAY_STEPS,
):
    """Decaimiento lineal de epsilon."""
    progreso = min(
        max(pasos - warmup, 0) / epsilon_decay_steps,
        1.0,
    )
    return EPSILON_START + progreso * (
        epsilon_end - EPSILON_START
    )


def _contenido_modelo(state):
    return {
        "params": state.params,
        "target_params": state.target_params,
        "opt_state": state.opt_state,
        "step": state.step,
    }


def guardar_checkpoint(carpeta, state, pasos):
    """Guarda parámetros, optimizador y contador de actualizaciones."""
    contenido_cpu = jax.device_get(_contenido_modelo(state))
    datos = serialization.to_bytes(contenido_cpu)

    destino = carpeta / f"checkpoint_{pasos:09d}.msgpack"
    temporal = destino.with_suffix(".tmp")

    temporal.write_bytes(datos)
    os.replace(temporal, destino)

    # Conservar solamente los cinco checkpoints más recientes.
    checkpoints = sorted(carpeta.glob("checkpoint_*.msgpack"))
    for antiguo in checkpoints[:-5]:
        antiguo.unlink()

    print(f"Checkpoint guardado: {destino.name}", flush=True)


def _guardar_reanudacion(carpeta, config, state, estados, claves, buffer, progreso):
    destino = carpeta / "resume.npz"
    temporal = destino.with_suffix(".tmp")
    metadatos = {
        "version": 1,
        "config": config,
        "progreso": progreso,
        "replay": {
            "size": len(buffer),
            "position": buffer.position,
            "rng": buffer.rng.bit_generator.state,
        },
        "prng_impl": str(jax.random.key_impl(claves)),
    }
    contenido = {
        "modelo": _contenido_modelo(state),
        "entornos": estados,
        "claves": jax.random.key_data(claves),
    }
    estado_bytes = serialization.to_bytes(jax.device_get(contenido))
    try:
        with temporal.open("wb") as archivo:
            np.savez(
                archivo,
                metadata=json.dumps(metadatos),
                estado=np.frombuffer(estado_bytes, dtype=np.uint8),
                **jax.device_get(buffer.arrays_reanudacion()),
            )
        os.replace(temporal, destino)
    finally:
        temporal.unlink(missing_ok=True)
    print(f"Reanudación guardada: {destino.name}", flush=True)


def _validar_config_reanudacion(anterior, config):
    if anterior.get("n_step", 1) != 1:
        raise ValueError("El checkpoint no corresponde a DQN de un paso.")

    diferencias = []
    for clave, valor in config.items():
        if clave == "total_steps_requested":
            continue
        previo = anterior.get(clave, "cpu" if clave == "replay_device" else None)
        if previo != valor:
            diferencias.append(f"{clave}={previo!r} (solicitado {valor!r})")
    if diferencias:
        raise ValueError("Configuración incompatible: " + ", ".join(diferencias))


def _cargar_reanudacion(ruta, config, state, estados, claves, crear_buffer):
    if ruta.suffix == ".msgpack":
        nombre = re.fullmatch(r"checkpoint_(\d+)\.msgpack", ruta.name)
        if nombre is None:
            raise ValueError("Se espera un archivo checkpoint_<transiciones>.msgpack.")
        anterior = json.loads((ruta.parent / "config.json").read_text(encoding="utf-8"))
        _validar_config_reanudacion(anterior, config)
        modelo = serialization.from_bytes(_contenido_modelo(state), ruta.read_bytes())
        state = state.replace(**jax.device_put(modelo))
        pasos = int(nombre[1])
        progreso = {
            "env_steps": pasos,
            "warmup_until": pasos + config["warmup_steps"],
        }
        return state, estados, claves, crear_buffer(), progreso, "model_checkpoint"

    if ruta.suffix != ".npz":
        raise ValueError("Se espera un checkpoint .msgpack o una reanudación .npz.")
    with np.load(ruta, allow_pickle=False) as archivo:
        meta = json.loads(archivo["metadata"].item())
        if meta["version"] != 1 or meta["prng_impl"] != str(jax.random.key_impl(claves)):
            raise ValueError("Versión o generador JAX incompatible con la reanudación.")
        _validar_config_reanudacion(meta["config"], config)
        plantilla = {
            "modelo": _contenido_modelo(state),
            "entornos": estados,
            "claves": jax.random.key_data(claves),
        }
        contenido = jax.device_put(
            serialization.from_bytes(plantilla, archivo["estado"].tobytes())
        )
        state = state.replace(**contenido["modelo"])
        claves = jax.random.wrap_key_data(
            contenido["claves"], impl=jax.random.key_impl(claves)
        )
        buffer = crear_buffer(resume=(archivo, meta["replay"]))
        return state, contenido["entornos"], claves, buffer, meta["progreso"], "full_state"


def registrar(carpeta, fila):
    """Agrega métricas a un archivo JSONL."""
    with (carpeta / "metrics.jsonl").open(
        "a", encoding="utf-8"
    ) as archivo:
        archivo.write(json.dumps(fila) + "\n")


def entrenar(
    total_steps, warmup, seed, gamma=GAMMA, epsilon_end=EPSILON_END,
    buffer_capacity=BUFFER_CAPACITY, epsilon_decay_steps=EPSILON_DECAY_STEPS,
    reward_mode="original", replay_device="cpu", resume_from=None, save_resume=False,
):
    bloque = NUM_ENVS * PASOS_BLOQUE

    if total_steps <= 0 or warmup < BATCH_SIZE:
        raise ValueError("Pasos o warmup inválidos.")
    if epsilon_decay_steps <= 0:
        raise ValueError("epsilon_decay_steps debe ser mayor que cero.")
    if reward_mode not in ("original", "pellets"):
        raise ValueError("reward_mode debe ser original o pellets.")
    if replay_device not in ("cpu", "gpu"):
        raise ValueError("replay_device debe ser cpu o gpu.")

    config = {
        "experiment": f"dqn_reward_{reward_mode}",
        "reward_mode": reward_mode,
        "reward_weights": RECOMPENSA_PELLETS if reward_mode == "pellets" else None,
        "seed": seed,
        "total_steps_requested": total_steps,
        "num_envs": NUM_ENVS,
        "pasos_bloque": PASOS_BLOQUE,
        "buffer_capacity": buffer_capacity,
        "replay_device": replay_device,
        "batch_size": BATCH_SIZE,
        "gamma": gamma,
        "learning_rate": LEARNING_RATE,
        "warmup_steps": warmup,
        "updates_per_block": UPDATES_PER_BLOCK,
        "target_sync_every": TARGET_SYNC_EVERY,
        "epsilon_start": EPSILON_START,
        "epsilon_end": epsilon_end,
        "epsilon_decay_steps": epsilon_decay_steps,
        "reward_scale": REWARD_SCALE,
        "huber_delta": HUBER_DELTA,
        "grad_clip_norm": GRAD_CLIP_NORM,
    }

    key = jax.random.key(seed)
    _, key_red, key_entornos = jax.random.split(key, 3)

    state = create_train_state(
        key_red, LEARNING_RATE, GRAD_CLIP_NORM
    )
    estados, claves = iniciar_recolector(
        key_entornos, NUM_ENVS
    )
    if replay_device == "gpu":
        crear_buffer = partial(
            ReplayBufferGPU, buffer_capacity,
            seed=seed + 1, device=jax.local_devices(backend="gpu")[0],
        )
        almacenar = almacenar_bloque_gpu
    else:
        crear_buffer = partial(ReplayBuffer, buffer_capacity, seed=seed + 1)
        almacenar = almacenar_bloque

    progreso = {}
    if resume_from is None:
        buffer = crear_buffer()
        updates = 0
    else:
        ruta = Path(resume_from).expanduser().resolve()
        state, estados, claves, buffer, progreso, modo = _cargar_reanudacion(
            ruta, config, state, estados, claves, crear_buffer
        )
        updates = int(jax.device_get(state.step))
        if modo == "model_checkpoint":
            estados, claves = iniciar_recolector(
                jax.random.fold_in(key_entornos, progreso["env_steps"]), NUM_ENVS
            )
        config.update(
            resume_from=str(ruta),
            resume_mode=modo,
            start_env_steps=progreso["env_steps"],
            start_updates=updates,
        )

    pasos_iniciales = pasos = progreso.get("env_steps", 0)
    if total_steps <= pasos_iniciales:
        raise ValueError("El presupuesto total debe superar los pasos del checkpoint.")
    if save_resume:
        config["save_resume"] = True
    warmup_until = progreso.get("warmup_until", warmup)
    recompensa_total = progreso.get("reward_total_original", 0.0)
    muertes = progreso.get("deaths", 0)
    niveles = progreso.get("levels_cleared", 0)
    truncamientos = progreso.get("truncations", 0)
    puntuaciones_episodios = progreso.get("episode_scores", [])
    ultimas_metricas = None

    carpeta = (
        Path(__file__).resolve().parents[1] / "runs" / "dqn"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    carpeta.mkdir(parents=True)
    (carpeta / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    siguiente_log = pasos + LOG_EVERY
    siguiente_checkpoint = pasos + CHECKPOINT_EVERY
    inicio = time.perf_counter()

    print(f"GPU: {jax.devices()}", flush=True)
    print(f"Resultados: {carpeta}", flush=True)
    print("Comenzando entrenamiento...", flush=True)

    try:
        while pasos < total_steps:
            epsilon = epsilon_actual(pasos, warmup, epsilon_end, epsilon_decay_steps)

            # Interacción compilada en GPU.
            estados, claves, transiciones = recolectar(
                state.params,
                estados,
                claves,
                epsilon=epsilon,
                pasos=PASOS_BLOQUE,
            )

            resumen = almacenar(
                buffer, transiciones, reward_mode=reward_mode
            )

            pasos += bloque
            recompensa_total += resumen["recompensa_total"]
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
            if pasos >= warmup_until and len(buffer) >= BATCH_SIZE:
                for _ in range(UPDATES_PER_BLOCK):
                    batch = buffer.sample(BATCH_SIZE)
                    state, ultimas_metricas = train_step(
                        state,
                        batch,
                        gamma,
                        REWARD_SCALE,
                        HUBER_DELTA,
                    )
                    updates += 1

                    if updates % TARGET_SYNC_EVERY == 0:
                        state = sync_target_network(state)

            # Registrar progreso.
            if pasos >= siguiente_log or pasos >= total_steps:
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
                transcurrido = time.perf_counter() - inicio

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
                    "deaths": muertes,
                    "levels_cleared": niveles,
                    "truncations": truncamientos,
                    "episodes_finished": len(puntuaciones_episodios),
                    "train_episode_score_mean": score_mean,
                    "wall_time": transcurrido,
                    "steps_per_second": (pasos - pasos_iniciales) / max(
                        transcurrido, 1e-9
                    ),
                }
                if resume_from is not None:
                    fila["segment_env_steps"] = pasos - pasos_iniciales

                registrar(carpeta, fila)

                print(
                    f"Pasos: {pasos} | "
                    f"Updates: {updates} | "
                    f"Epsilon: {epsilon:.3f} | "
                    f"Loss: {loss} | "
                    f"Niveles: {niveles} | "
                    f"Score medio: {score_mean}",
                    flush=True,
                )

                siguiente_log = pasos + LOG_EVERY

            # Checkpoint periódico.
            if pasos >= siguiente_checkpoint:
                guardar_checkpoint(carpeta, state, pasos)
                siguiente_checkpoint = pasos + CHECKPOINT_EVERY

    except KeyboardInterrupt:
        interrumpido = True
        print("Entrenamiento interrumpido.", flush=True)
    else:
        interrumpido = False

    # Guardar siempre al terminar normalmente o con Ctrl+C.
    guardar_checkpoint(carpeta, state, pasos)
    if save_resume and not interrumpido:
        progreso = {
            "env_steps": pasos,
            "warmup_until": warmup_until,
            "reward_total_original": recompensa_total,
            "deaths": muertes,
            "levels_cleared": niveles,
            "truncations": truncamientos,
            "episode_scores": puntuaciones_episodios,
        }
        _guardar_reanudacion(carpeta, config, state, estados, claves, buffer, progreso)

    print(f"Pasos totales: {pasos}")
    print(f"Actualizaciones: {updates}")
    print(f"Niveles completados: {niveles}")
    print(f"Resultados: {carpeta}")
    print("ENTRENAMIENTO FINALIZADO")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena DQN en el entorno Pac-Man.")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="Factor de descuento.")
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla de entrenamiento (por defecto: %(default)s).")
    parser.add_argument(
        "--total-steps", type=int,
        help="Presupuesto acumulado de transiciones, incluyendo el checkpoint.",
    )
    parser.add_argument(
        "--resume-from", type=Path,
        help="Checkpoint .msgpack o estado completo resume.npz para continuar.",
    )
    parser.add_argument(
        "--save-resume", action="store_true",
        help="Guarda un estado completo de reanudación al alcanzar el presupuesto.",
    )
    parser.add_argument(
        "--epsilon-end", type=float, default=EPSILON_END,
        help="Epsilon final de entrenamiento (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--buffer-capacity", type=int, default=BUFFER_CAPACITY,
        help="Capacidad del replay buffer en transiciones (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--replay-device", choices=("cpu", "gpu"), default="cpu",
        help="Ubicación del replay buffer (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--epsilon-decay-steps", type=int, default=EPSILON_DECAY_STEPS,
        help="Transiciones de decaimiento tras el warmup (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--reward-mode", choices=("original", "pellets"), default="original",
        help="Recompensa de aprendizaje de DQN (por defecto: %(default)s).",
    )
    args = parser.parse_args()
    if args.resume_from is not None and args.total_steps is None:
        parser.error("--resume-from requiere un --total-steps acumulado.")
    if args.total_steps is not None and args.total_steps <= 0:
        parser.error("--total-steps debe ser mayor que cero.")
    if args.epsilon_decay_steps <= 0:
        parser.error("--epsilon-decay-steps debe ser mayor que cero.")
    if args.buffer_capacity < BATCH_SIZE:
        parser.error(f"--buffer-capacity debe ser al menos {BATCH_SIZE}.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed debe estar entre 0 y 4294967295.")
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma debe estar entre 0 y 1.")
    if not 0.0 <= args.epsilon_end <= EPSILON_START:
        parser.error("--epsilon-end debe estar entre 0 y el epsilon inicial.")
    entrenar(
        args.total_steps if args.total_steps is not None else TOTAL_STEPS,
        WARMUP_STEPS, args.seed,
        gamma=args.gamma, epsilon_end=args.epsilon_end,
        buffer_capacity=args.buffer_capacity,
        epsilon_decay_steps=args.epsilon_decay_steps,
        reward_mode=args.reward_mode,
        replay_device=args.replay_device,
        resume_from=args.resume_from,
        save_resume=args.save_resume,
    )
