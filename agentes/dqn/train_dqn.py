
"""Entrenamiento DQN sobre el entorno propio Pac-Man en JAX."""

import argparse
import csv
import json
import math
import os
import re
import time
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from dqn.collector import (
    ESCALA_PELLETS_COMPARACION,
    MODOS_COMPARACION,
    MODOS_RECOMPENSA,
    RECOMPENSA_COMPARACION,
    RECOMPENSA_PELLETS,
    iniciar_recolector,
    recolectar,
    almacenar_bloque,
    almacenar_bloque_gpu,
)
from dqn.replay_buffer import ReplayBuffer, ReplayBufferGPU
from dqn.dqn_training import (
    create_train_state,
    train_block,
    train_step,
    sync_target_network,
)


# Baseline DQN de CleanRL adaptado al entorno compartido.
TOTAL_STEPS = 10_000_000
SEED = 3
NUM_ENVS = 16
TRANSICIONES_POR_BLOQUE = 64
BUFFER_CAPACITY = 20_000
BATCH_SIZE = 32

GAMMA = 0.99
LEARNING_RATE = 1e-4
WARMUP_STEPS = 80_000
UPDATES_PER_BLOCK = 16
TARGET_SYNC_EVERY = 250

EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = 1_000_000

REWARD_SCALE = 1.0

LOG_EVERY = 10_240
PROFILE_START = 102_400
PROFILE_END = 112_640
CHECKPOINT_EVERY = 200_000
HITOS_COMPARACION = (4_997_120, 9_994_240, 14_991_360, 19_988_480)


def epsilon_actual(
    pasos, epsilon_end=EPSILON_END, epsilon_decay_steps=EPSILON_DECAY_STEPS,
):
    """Decaimiento lineal de epsilon."""
    progreso = min(
        max(pasos, 0) / epsilon_decay_steps,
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
    """Guarda parámetros, optimizador y contadores de entrenamiento."""
    contenido_cpu = jax.device_get({**_contenido_modelo(state), "env_steps": pasos})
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


def registrar(carpeta, fila, *, exportar_csv=False):
    """Agrega métricas a un archivo JSONL."""
    with (carpeta / "metrics.jsonl").open(
        "a", encoding="utf-8"
    ) as archivo:
        archivo.write(json.dumps(fila) + "\n")
    if exportar_csv:
        with (carpeta / "training_metrics.csv").open(
            "a", encoding="utf-8", newline=""
        ) as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=list(fila))
            if archivo.tell() == 0:
                escritor.writeheader()
            escritor.writerow(fila)


def entrenar(
    total_steps, warmup, seed, gamma=GAMMA, epsilon_end=EPSILON_END,
    buffer_capacity=BUFFER_CAPACITY, epsilon_decay_steps=EPSILON_DECAY_STEPS,
    reward_mode="original", replay_device="gpu", resume_from=None, save_resume=False,
    *, reward_scale=None, num_envs=NUM_ENVS, profile=False, huber_delta=None,
    learning_rate=LEARNING_RATE,
):
    bloque = TRANSICIONES_POR_BLOQUE
    if num_envs <= 0 or bloque % num_envs != 0:
        raise ValueError(f"num_envs debe ser un divisor positivo de {bloque}.")
    pasos_bloque = bloque // num_envs
    comparacion = reward_mode in MODOS_COMPARACION
    diagnostico_pellets = reward_mode == "comparison-pellets"
    usa_pellets = reward_mode == "pellets" or diagnostico_pellets
    if comparacion:
        escala_comparacion = (
            ESCALA_PELLETS_COMPARACION if diagnostico_pellets else RECOMPENSA_COMPARACION["escala"]
        )
        if seed not in (0, 1, 2) or gamma != GAMMA:
            raise ValueError("La comparación requiere semilla 0, 1 o 2 y gamma 0.99.")
        if num_envs != 16 or total_steps not in HITOS_COMPARACION or total_steps % bloque:
            raise ValueError("La comparación requiere 16 entornos y un presupuesto en un hito exacto.")
        if reward_scale is None:
            reward_scale = escala_comparacion
        elif not diagnostico_pellets and reward_scale != escala_comparacion:
            raise ValueError(f"La escala de recompensa de {reward_mode} debe ser {escala_comparacion}.")
        if resume_from is not None and Path(resume_from).suffix != ".npz":
            raise ValueError("La comparación se reanuda solo desde un estado completo resume.npz.")
    elif reward_scale is None:
        reward_scale = REWARD_SCALE
    # En comparación la recompensa ya queda escalada al insertarla en el replay.
    escala_target = 1.0 if comparacion else reward_scale

    if total_steps <= 0 or warmup < BATCH_SIZE:
        raise ValueError("Pasos o warmup inválidos.")
    if epsilon_decay_steps <= 0:
        raise ValueError("epsilon_decay_steps debe ser mayor que cero.")
    if not math.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("reward_scale debe ser finito y mayor que cero.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate debe ser finito y mayor que cero.")
    if huber_delta is not None and (not math.isfinite(huber_delta) or huber_delta <= 0):
        raise ValueError("huber_delta debe ser finito y mayor que cero.")
    if reward_mode not in MODOS_RECOMPENSA:
        raise ValueError(f"reward_mode debe ser uno de {', '.join(MODOS_RECOMPENSA)}.")
    if replay_device not in ("cpu", "gpu"):
        raise ValueError("replay_device debe ser cpu o gpu.")

    config = {
        "protocol": "cleanrl_adaptado",
        "experiment": f"dqn_reward_{reward_mode}",
        "reward_mode": reward_mode,
        "reward_weights": RECOMPENSA_PELLETS if usa_pellets else None,
        "seed": seed,
        "total_steps_requested": total_steps,
        "num_envs": num_envs,
        "pasos_bloque": pasos_bloque,
        "buffer_capacity": buffer_capacity,
        "replay_device": replay_device,
        "batch_size": BATCH_SIZE,
        "gamma": gamma,
        "learning_rate": learning_rate,
        "warmup_steps": warmup,
        "updates_per_block": UPDATES_PER_BLOCK,
        "target_sync_every": TARGET_SYNC_EVERY,
        "epsilon_start": EPSILON_START,
        "epsilon_end": epsilon_end,
        "epsilon_decay_steps": epsilon_decay_steps,
        "epsilon_decay_start": 0,
        "reward_scale": reward_scale,
        "loss": "huber" if huber_delta is not None else "mse",
        "huber_delta": huber_delta,
        "grad_clip_norm": None,
    }
    if comparacion:
        config.update(
            protocol="diagnostico_recompensa" if diagnostico_pellets else "comparacion",
            death_penalty=(
                RECOMPENSA_PELLETS["muerte"] * reward_scale
                if diagnostico_pellets else RECOMPENSA_COMPARACION["muerte"]
            ),
            episodic_life=True,
            checkpoint_steps=list(HITOS_COMPARACION),
        )

    key = jax.random.key(seed)
    _, key_red, key_entornos = jax.random.split(key, 3)

    state = create_train_state(key_red, learning_rate)
    estados, claves = iniciar_recolector(
        key_entornos, num_envs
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
    if diagnostico_pellets:
        almacenar = partial(almacenar, escala_pellets=reward_scale)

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
                jax.random.fold_in(key_entornos, progreso["env_steps"]), num_envs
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
    if profile and (pasos_iniciales > PROFILE_START or total_steps < PROFILE_END):
        raise ValueError(f"--profile requiere cubrir el tramo {PROFILE_START} a {PROFILE_END}.")
    if profile:
        config["profile"] = True
    if save_resume:
        config["save_resume"] = True
    warmup_until = progreso.get("warmup_until", warmup)
    recompensa_total = progreso.get("reward_total_original", 0.0)
    muertes = progreso.get("deaths", 0)
    niveles = progreso.get("levels_cleared", 0)
    truncamientos = progreso.get("truncations", 0)
    puntuaciones_episodios = progreso.get("episode_scores", [])
    ultimas_metricas = None
    metricas_pendientes = []

    def recoger_metricas_gpu():
        nonlocal recompensa_total, muertes, niveles, truncamientos
        for datos in jax.device_get(metricas_pendientes):
            recompensa_total += float(datos["rewards"].sum())
            muertes += int(datos["died"].sum())
            niveles += int(datos["level_cleared"].sum())
            truncamientos += int(datos["truncated"].sum())
            puntuaciones_episodios.extend(
                datos["episode_score"][datos["terminated"]].tolist()
            )
        metricas_pendientes.clear()

    carpeta = (
        Path(__file__).resolve().parents[2] / "runs" / "dqn"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    carpeta.mkdir(parents=True)
    (carpeta / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    siguiente_log = pasos + LOG_EVERY
    siguiente_checkpoint = pasos + CHECKPOINT_EVERY
    inicio = time.perf_counter()
    tiempo_previo = progreso.get("wall_time", 0.0)
    perfilando = False

    def anotar(nombre):
        if perfilando:
            return jax.profiler.TraceAnnotation(nombre)
        return nullcontext()

    def guardar_estado_completo():
        avance = {
            "env_steps": pasos,
            "warmup_until": warmup_until,
            "reward_total_original": recompensa_total,
            "deaths": muertes,
            "levels_cleared": niveles,
            "truncations": truncamientos,
            "episode_scores": puntuaciones_episodios,
            "wall_time": tiempo_previo + (time.perf_counter() - inicio),
        }
        _guardar_reanudacion(carpeta, config, state, estados, claves, buffer, avance)

    print(f"GPU: {jax.devices()}", flush=True)
    print(f"Resultados: {carpeta}", flush=True)
    print("Comenzando entrenamiento...", flush=True)

    try:
        while pasos < total_steps:
            if profile and not perfilando and PROFILE_START <= pasos < PROFILE_START + bloque:
                jax.block_until_ready((state, estados))
                ruta_traza = carpeta / "trace"
                print(f"Perfil JAX: {ruta_traza}", flush=True)
                jax.profiler.start_trace(ruta_traza, create_perfetto_trace=True)
                perfilando = True

            epsilon = epsilon_actual(pasos, epsilon_end, epsilon_decay_steps)

            # Interacción compilada en GPU.
            with anotar("dqn/recolectar"):
                estados, claves, transiciones = recolectar(
                    state.params,
                    estados,
                    claves,
                    epsilon=epsilon,
                    pasos=pasos_bloque,
                )

            with anotar("dqn/insertar_replay"):
                resumen = almacenar(buffer, transiciones, reward_mode=reward_mode)

            pasos += bloque
            hito = comparacion and pasos in HITOS_COMPARACION
            if replay_device == "gpu":
                metricas_pendientes.append(resumen)
            else:
                recompensa_total += resumen["recompensa_total"]
                muertes += resumen["muertes"]
                niveles += resumen["niveles_completados"]
                truncamientos += resumen["truncamientos"]

                if resumen["episodios_terminados"] > 0:
                    terminados = np.asarray(
                        jax.device_get(transiciones["terminated"])
                    )
                    scores = np.asarray(
                        jax.device_get(transiciones["episode_score"])
                    )
                    puntuaciones_episodios.extend(scores[terminados].tolist())

            # Aprendizaje después del warmup.
            if pasos > warmup_until and len(buffer) >= BATCH_SIZE:
                if replay_device == "gpu":
                    with anotar("dqn/muestrear_replay"):
                        batches = buffer.sample_batches(BATCH_SIZE, UPDATES_PER_BLOCK)
                    with anotar("dqn/actualizar"):
                        state, ultimas_metricas = train_block(
                            state,
                            batches,
                            updates,
                            TARGET_SYNC_EVERY,
                            gamma,
                            escala_target,
                            huber_delta,
                        )
                    updates += UPDATES_PER_BLOCK
                else:
                    for _ in range(UPDATES_PER_BLOCK):
                        with anotar("dqn/muestrear_replay"):
                            batch = buffer.sample(BATCH_SIZE)
                        with anotar("dqn/actualizar"):
                            state, ultimas_metricas = train_step(
                                state, batch, gamma, escala_target, huber_delta
                            )
                        updates += 1
                        if updates % TARGET_SYNC_EVERY == 0:
                            state = sync_target_network(state)

            # Registrar progreso.
            if pasos >= siguiente_log or pasos >= total_steps or hito:
                if metricas_pendientes:
                    with anotar("dqn/recoger_metricas"):
                        recoger_metricas_gpu()
                loss = td = td_p99 = q_mean = None
                if ultimas_metricas is not None:
                    with anotar("dqn/recoger_metricas"):
                        metricas_cpu = jax.device_get(ultimas_metricas)
                    loss = float(metricas_cpu["loss"])
                    td = float(metricas_cpu["td_abs_mean"])
                    q_mean = float(metricas_cpu["q_mean"])
                    td_abs = metricas_cpu["td_abs"]
                    td_p99 = float(np.percentile(td_abs, 99))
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
                    "td_abs_p99": td_p99,
                    "buffer_size": len(buffer),
                    "reward_total_original": recompensa_total,
                    "deaths": muertes,
                    "levels_cleared": niveles,
                    "truncations": truncamientos,
                    "episodes_finished": len(puntuaciones_episodios),
                    "train_episode_score_mean": score_mean,
                    "wall_time": tiempo_previo + transcurrido,
                    "steps_per_second": (pasos - pasos_iniciales) / max(
                        transcurrido, 1e-9
                    ),
                }
                if comparacion:
                    fila["q_mean"] = q_mean
                if resume_from is not None:
                    fila["segment_env_steps"] = pasos - pasos_iniciales
                if huber_delta is not None:
                    fila["td_huber_linear_fraction"] = (
                        float(np.mean(td_abs > huber_delta))
                        if ultimas_metricas is not None
                        else None
                    )

                with anotar("dqn/registrar_metricas"):
                    registrar(carpeta, fila, exportar_csv=comparacion)

                print(
                    f"Pasos: {pasos} | "
                    f"Updates: {updates} | "
                    f"Epsilon: {epsilon:.3f} | "
                    f"Loss: {loss} | "
                    f"Niveles: {niveles} | "
                    f"Score medio: {score_mean}",
                    flush=True,
                )

                if pasos >= siguiente_log:
                    siguiente_log = pasos + LOG_EVERY

            if perfilando and pasos >= PROFILE_END:
                jax.block_until_ready((state, estados))
                perfilando = False
                jax.profiler.stop_trace()
                print(f"Traza guardada: {ruta_traza}", flush=True)

            if hito:
                guardar_checkpoint(carpeta, state, pasos)
                guardar_estado_completo()
            elif not comparacion and pasos >= siguiente_checkpoint:
                guardar_checkpoint(carpeta, state, pasos)
                siguiente_checkpoint = pasos + CHECKPOINT_EVERY

    except KeyboardInterrupt:
        interrumpido = True
        print("Entrenamiento interrumpido.", flush=True)
        if comparacion:
            raise
    else:
        interrumpido = False
    finally:
        if perfilando:
            jax.profiler.stop_trace()

    if not comparacion:
        if metricas_pendientes:
            recoger_metricas_gpu()
        guardar_checkpoint(carpeta, state, pasos)
        if save_resume and not interrumpido:
            guardar_estado_completo()

    print(f"Pasos totales: {pasos}")
    print(f"Actualizaciones: {updates}")
    print(f"Niveles completados: {niveles}")
    print(f"Resultados: {carpeta}")
    print("ENTRENAMIENTO FINALIZADO")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena DQN en el entorno Pac-Man.")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="Factor de descuento.")
    parser.add_argument(
        "--learning-rate", type=float, default=LEARNING_RATE,
        help="Tasa de aprendizaje de Adam (por defecto: %(default)s).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla de entrenamiento (por defecto: %(default)s).")
    parser.add_argument(
        "--num-envs", type=int, default=NUM_ENVS,
        help=f"Entornos paralelos, divisor de {TRANSICIONES_POR_BLOQUE} (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--profile", action="store_true",
        help=f"Guarda una traza de JAX entre {PROFILE_START} y {PROFILE_END} transiciones.",
    )
    parser.add_argument(
        "--total-steps", type=int,
        help=f"Presupuesto acumulado (por defecto: {TOTAL_STEPS}, o {HITOS_COMPARACION[-1]} en comparación).",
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
        "--replay-device", choices=("cpu", "gpu"), default="gpu",
        help="Ubicación del replay buffer (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--epsilon-decay-steps", type=int, default=EPSILON_DECAY_STEPS,
        help="Duración del decaimiento en transiciones desde el inicio (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--reward-mode", choices=MODOS_RECOMPENSA, default="original",
        help="Recompensa de DQN. comparison-pellets es un diagnóstico con el presupuesto común.",
    )
    parser.add_argument(
        "--reward-scale", type=float,
        help="Escala de recompensa (1.0 por defecto, 0.1 fija en comparison y 1/30 por defecto en comparison-pellets).",
    )
    parser.add_argument(
        "--huber-delta", type=float,
        help="Umbral positivo de la pérdida de Huber. Si se omite, se usa MSE.",
    )
    args = parser.parse_args()
    if args.num_envs <= 0 or TRANSICIONES_POR_BLOQUE % args.num_envs != 0:
        parser.error(f"--num-envs debe ser un divisor positivo de {TRANSICIONES_POR_BLOQUE}.")
    if args.resume_from is not None and args.total_steps is None:
        parser.error("--resume-from requiere un --total-steps acumulado.")
    if args.total_steps is not None and args.total_steps <= 0:
        parser.error("--total-steps debe ser mayor que cero.")
    if args.epsilon_decay_steps <= 0:
        parser.error("--epsilon-decay-steps debe ser mayor que cero.")
    if args.reward_scale is not None and (
        not math.isfinite(args.reward_scale) or args.reward_scale <= 0
    ):
        parser.error("--reward-scale debe ser finito y mayor que cero.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate debe ser finita y mayor que cero.")
    if args.huber_delta is not None and (not math.isfinite(args.huber_delta) or args.huber_delta <= 0):
        parser.error("--huber-delta debe ser finito y mayor que cero.")
    if args.buffer_capacity < BATCH_SIZE:
        parser.error(f"--buffer-capacity debe ser al menos {BATCH_SIZE}.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed debe estar entre 0 y 4294967295.")
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma debe estar entre 0 y 1.")
    if not 0.0 <= args.epsilon_end <= EPSILON_START:
        parser.error("--epsilon-end debe estar entre 0 y el epsilon inicial.")
    total_steps = args.total_steps
    if total_steps is None:
        total_steps = HITOS_COMPARACION[-1] if args.reward_mode in MODOS_COMPARACION else TOTAL_STEPS
    entrenar(
        total_steps,
        WARMUP_STEPS, args.seed,
        gamma=args.gamma, epsilon_end=args.epsilon_end,
        buffer_capacity=args.buffer_capacity,
        epsilon_decay_steps=args.epsilon_decay_steps,
        reward_mode=args.reward_mode,
        replay_device=args.replay_device,
        resume_from=args.resume_from,
        save_resume=args.save_resume,
        reward_scale=args.reward_scale,
        learning_rate=args.learning_rate,
        huber_delta=args.huber_delta,
        num_envs=args.num_envs,
        profile=args.profile,
    )
