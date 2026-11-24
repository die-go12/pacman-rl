
"""Evaluación independiente de un DQN entrenado."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from pacman_az import env
from dqn.dqn_network import QNetwork


NUM_ENVS = 4
PASOS_BLOQUE = 32
SPATIAL_CHANNELS = env.OBS_SPATIAL_CHANNELS


def cargar_modelo(ruta):
    """Recupera los parámetros online del checkpoint."""

    datos = serialization.msgpack_restore(Path(ruta).expanduser().read_bytes())

    if "params" not in datos:
        raise ValueError("Checkpoint sin parámetros de la red.")

    return jax.device_put(datos["params"])


def acumular_fases(estados, info, pasos_fase, pellets_fase):
    """Cruza la vida actual con la presencia de píldoras en el mapa."""
    entornos = jnp.arange(estados.lives.shape[0])
    vidas = jnp.clip(env.START_LIVES - estados.lives, 0, env.START_LIVES - 1)
    # La transición pertenece a la vida y al mapa anteriores al movimiento.
    sin_pildoras = (~jnp.any(estados.pellets == 2, axis=(1, 2))).astype(jnp.int32)
    activa = ~estados.terminated
    indice = (entornos, vidas, sin_pildoras)
    return (
        pasos_fase.at[indice].add(activa.astype(jnp.int32)),
        pellets_fase.at[indice].add(jnp.where(activa, info.pellets_eaten, 0)),
    )


@partial(jax.jit, static_argnames=("pasos",))
def evaluar_bloque(params, estados, contadores, pasos=PASOS_BLOQUE):
    """Ejecuta movimientos sin exploración ni aprendizaje."""

    red = QNetwork()

    def avanzar(carry, _):
        estados, pellets, fantasmas, muertes, niveles, pasos_fase, pellets_fase = carry

        # Observación e inferencia.
        obs = jax.vmap(env.observe)(estados)

        espacial = obs[..., :SPATIAL_CHANNELS]
        globales = obs[:, 0, 0, SPATIAL_CHANNELS:]

        q = red.apply(
            {"params": params},
            espacial,
            globales,
        )

        # Política greedy: solo acciones legales.
        legales = jax.vmap(env.legal_actions)(estados)
        q_legales = jnp.where(legales, q, -jnp.inf)
        acciones = jnp.argmax(q_legales, axis=1)

        siguientes, info = jax.vmap(env.step)(
            estados, acciones
        )

        # Acumular eventos del episodio.
        pellets = pellets + info.pellets_eaten
        fantasmas = fantasmas + info.ghosts_eaten
        muertes = muertes + info.died.astype(jnp.int32)
        niveles = niveles + info.level_cleared.astype(jnp.int32)
        pasos_fase, pellets_fase = acumular_fases(
            estados, info, pasos_fase, pellets_fase
        )

        # env.step mantiene congeladas las partidas terminadas.
        return (
            siguientes, pellets, fantasmas, muertes, niveles, pasos_fase, pellets_fase
        ), None

    contadores = jax.lax.scan(
        avanzar,
        (estados, *contadores),
        xs=None,
        length=pasos,
    )[0]

    return contadores[0], contadores[1:]


def evaluar(checkpoint, num_episodios, seed):
    """Evalúa la política en episodios independientes."""

    if num_episodios <= 0:
        raise ValueError("Se necesita al menos un episodio.")

    params = cargar_modelo(checkpoint)

    num_bloques = (num_episodios + NUM_ENVS - 1) // NUM_ENVS
    claves = jax.random.split(
        jax.random.key(seed),
        num_bloques * NUM_ENVS,
    )

    resultados = []

    for bloque in range(num_bloques):
        claves_bloque = claves[
            bloque * NUM_ENVS:(bloque + 1) * NUM_ENVS
        ]

        estados = jax.vmap(env.reset)(claves_bloque)

        contadores = tuple(
            jnp.zeros(NUM_ENVS, dtype=jnp.int32)
            for _ in range(4)
        ) + tuple(
            jnp.zeros((NUM_ENVS, env.START_LIVES, 2), dtype=jnp.int32)
            for _ in range(2)
        )

        # Continuar hasta terminar todas las partidas.
        while not bool(jnp.all(estados.terminated)):
            estados, contadores = evaluar_bloque(
                params,
                estados,
                contadores,
            )

        # Transferencia final a CPU.
        score = np.asarray(jax.device_get(estados.score))
        steps = np.asarray(jax.device_get(estados.step))
        truncated = np.asarray(
            jax.device_get(estados.truncated)
        )

        pellets, fantasmas, muertes, niveles, pasos_fase, pellets_fase = [
            np.asarray(jax.device_get(x))
            for x in contadores
        ]

        for i in range(NUM_ENVS):
            if len(resultados) >= num_episodios:
                break

            resultado = {
                "episodio": len(resultados) + 1,
                "score": int(score[i]),
                "pasos": int(steps[i]),
                "pellets": int(pellets[i]),
                "fantasmas": int(fantasmas[i]),
                "muertes": int(muertes[i]),
                "niveles_completados": int(niveles[i]),
                "truncado": bool(truncated[i]),
                "por_vida": [
                    {
                        "vida": vida + 1,
                        "pasos": int(pasos_fase[i, vida].sum()),
                        "pellets": int(pellets_fase[i, vida].sum()),
                        **{
                            fase: {
                                "pasos": int(pasos_fase[i, vida, j]),
                                "pellets": int(pellets_fase[i, vida, j]),
                            }
                            for j, fase in enumerate(("con_pildoras", "sin_pildoras"))
                        },
                    }
                    for vida in range(env.START_LIVES)
                    if pasos_fase[i, vida].any()
                ],
                "por_fase_pildoras": {
                    fase: {
                        "pasos": int(pasos_fase[i, :, j].sum()),
                        "pellets": int(pellets_fase[i, :, j].sum()),
                    }
                    for j, fase in enumerate(("con_pildoras", "sin_pildoras"))
                },
            }

            resultados.append(resultado)

            print(
                f"Episodio {resultado['episodio']}: "
                f"Score={resultado['score']} | "
                f"Pasos={resultado['pasos']} | "
                f"Niveles={resultado['niveles_completados']} | "
                f"Truncado={resultado['truncado']}",
                flush=True,
            )

    scores = [r["score"] for r in resultados]

    resumen = {
        "checkpoint": str(checkpoint),
        "seed": seed,
        "episodios": num_episodios,
        "score_promedio": float(np.mean(scores)),
        "score_mediana": float(np.median(scores)),
        "score_maximo": int(max(scores)),
        "pasos_promedio": float(np.mean([
            r["pasos"] for r in resultados
        ])),
        "niveles_completados_total": sum(
            r["niveles_completados"] for r in resultados
        ),
        "episodios_superan_nivel_1": sum(
            r["niveles_completados"] >= 1
            for r in resultados
        ),
        "episodios_truncados": sum(
            r["truncado"] for r in resultados
        ),
    }

    salida = checkpoint.parent / (
        f"eval_{checkpoint.stem}_seed{seed}.json"
    )

    salida.write_text(
        json.dumps(
            {"resumen": resumen, "resultados": resultados},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nRESULTADOS DE EVALUACIÓN")
    print("Score promedio:", resumen["score_promedio"])
    print("Score mediana:", resumen["score_mediana"])
    print("Score máximo:", resumen["score_maximo"])
    print("Pasos promedio:", resumen["pasos_promedio"])
    print(
        "Episodios que superaron nivel 1:",
        resumen["episodios_superan_nivel_1"],
    )
    print("Resultados guardados:", salida)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint", type=Path, required=True
    )
    parser.add_argument(
        "--episodes", type=int, default=4
    )
    parser.add_argument(
        "--seed", type=int, default=123
    )

    args = parser.parse_args()

    evaluar(args.checkpoint, args.episodes, args.seed)
