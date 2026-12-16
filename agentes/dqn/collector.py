"""Recolección vectorizada de experiencias para DQN en Pac-Man."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from pacman_az import env
from dqn.dqn_network import QNetwork
from dqn.dqn_policy import seleccionar_accion
from dqn.replay_buffer import ReplayBatch


SPATIAL_CHANNELS = env.OBS_SPATIAL_CHANNELS


def iniciar_recolector(key, num_envs=4):
    """Crea partidas independientes y sus claves aleatorias."""
    key_env, key_policy = jax.random.split(key)

    claves_entorno = jax.random.split(key_env, num_envs)
    claves_politica = jax.random.split(key_policy, num_envs)

    estados = jax.vmap(env.reset)(claves_entorno)

    return estados, claves_politica


@partial(jax.jit, static_argnames=("pasos",))
def recolectar(
    params,
    estados,
    claves,
    epsilon,
    pasos=16,
):
    """Ejecuta varios movimientos de múltiples partidas en GPU."""
    network = QNetwork()

    def avanzar(carry, _):
        estados, claves = carry

        # 1. Obtener observaciones y movimientos disponibles.
        obs = jax.vmap(env.observe)(estados)
        legales = jax.vmap(env.legal_actions)(estados)

        espacial = obs[..., :SPATIAL_CHANNELS]
        globales = obs[:, 0, 0, SPATIAL_CHANNELS:]

        # 2. Inferencia de la red online.
        valores_q = network.apply(
            {"params": params},
            espacial,
            globales,
        )

        # 3. Epsilon-greedy independiente por partida.
        claves, acciones = jax.vmap(
            seleccionar_accion,
            in_axes=(0, 0, 0, None),
        )(claves, valores_q, legales, epsilon)

        # 4. Avanzar todos los entornos simultáneamente.
        siguientes, info = jax.vmap(env.step)(estados, acciones)

        # 5. Guardar el estado siguiente antes de reiniciar.
        obs_siguiente = jax.vmap(env.observe)(siguientes)
        legales_siguientes = jax.vmap(env.legal_actions)(siguientes)

        transicion = {
            "obs_spatial": espacial.astype(jnp.float16),
            "obs_global": globales,
            "actions": acciones,
            "rewards": info.reward,
            "next_obs_spatial": obs_siguiente[
                ..., :SPATIAL_CHANNELS
            ].astype(jnp.float16),
            "next_obs_global": obs_siguiente[
                :, 0, 0, SPATIAL_CHANNELS:
            ],
            "next_legal": legales_siguientes,
            "terminated": info.terminated,
            "truncated": info.truncated,
            # Señales para registrar resultados.
            "died": info.died,
            "level_cleared": info.level_cleared,
            "pellets_eaten": info.pellets_eaten,
            "ghosts_eaten": info.ghosts_eaten,
            "episode_score": siguientes.score,
        }

        # 6. Obtener nuevas claves para el próximo movimiento.
        claves_divididas = jax.vmap(jax.random.split)(claves)
        claves = claves_divididas[:, 0]
        claves_reset = claves_divididas[:, 1]

        # 7. Preparar nuevos estados para partidas terminadas.
        reiniciados = jax.vmap(env.reset)(claves_reset)

        def elegir_estado(actual, reiniciado):
            mascara = info.terminated.reshape(
                (info.terminated.shape[0],)
                + (1,) * (actual.ndim - 1)
            )
            return jnp.where(mascara, reiniciado, actual)

        estados_siguientes = jax.tree.map(
            elegir_estado, siguientes, reiniciados
        )

        return (estados_siguientes, claves), transicion

    # Ejecutar pasos movimientos sin bucle Python.
    (estados, claves), transiciones = jax.lax.scan(
        avanzar,
        (estados, claves),
        xs=None,
        length=pasos,
    )

    return estados, claves, transiciones


RECOMPENSA_PELLETS = {"pellet": 30, "fantasma": 25, "muerte": -100}
RECOMPENSA_COMPARACION = {"escala": 0.1, "muerte": -10.0}
ESCALA_PELLETS_COMPARACION = 1.0 / RECOMPENSA_PELLETS["pellet"]
MODOS_COMPARACION = ("comparison", "comparison-pellets")
MODOS_RECOMPENSA = ("original", "pellets", *MODOS_COMPARACION)


def _recompensas(datos, reward_mode, escala_pellets=ESCALA_PELLETS_COMPARACION):
    if reward_mode == "comparison":
        return (
            RECOMPENSA_COMPARACION["escala"] * datos["rewards"]
            + RECOMPENSA_COMPARACION["muerte"] * datos["died"]
        )
    if reward_mode in ("pellets", "comparison-pellets"):
        recompensas = (
            RECOMPENSA_PELLETS["pellet"] * datos["pellets_eaten"]
            + RECOMPENSA_PELLETS["fantasma"] * datos["ghosts_eaten"]
            + RECOMPENSA_PELLETS["muerte"] * datos["died"]
        )
        if reward_mode == "comparison-pellets":
            recompensas = recompensas * escala_pellets
        return recompensas
    return datos["rewards"]


def _aplanar_bloque(array):
    return array.reshape((-1,) + array.shape[2:])


def almacenar_bloque(
    buffer, transiciones, reward_mode="original", *,
    escala_pellets=ESCALA_PELLETS_COMPARACION,
):
    """Transfiere un bloque a RAM y lo incorpora al Replay Buffer."""
    datos = jax.device_get(transiciones)

    # Convertir [pasos, entornos, ...] a [experiencias, ...].
    datos = {
        nombre: _aplanar_bloque(np.asarray(valor))
        for nombre, valor in datos.items()
    }

    buffer.add_batch(
        obs_spatial=datos["obs_spatial"],
        obs_global=datos["obs_global"],
        actions=datos["actions"],
        rewards=_recompensas(datos, reward_mode, escala_pellets),
        next_obs_spatial=datos["next_obs_spatial"],
        next_obs_global=datos["next_obs_global"],
        next_legal=datos["next_legal"],
        terminated=datos["terminated"],
        truncated=datos["truncated"],
        died=datos["died"] if reward_mode in MODOS_COMPARACION else None,
    )

    return _resumir_bloque(datos)


def _resumir_bloque(datos):
    return {
        "transiciones": datos["rewards"].size,
        "recompensa_total": float(datos["rewards"].sum()),
        "muertes": int(datos["died"].sum()),
        "niveles_completados": int(datos["level_cleared"].sum()),
        "pellets": int(datos["pellets_eaten"].sum()),
        "fantasmas": int(datos["ghosts_eaten"].sum()),
        "episodios_terminados": int(datos["terminated"].sum()),
        "truncamientos": int(datos["truncated"].sum()),
    }


@partial(jax.jit, static_argnames=("reward_mode",))
def _preparar_lote_gpu(
    transiciones, reward_mode, *, escala_pellets=ESCALA_PELLETS_COMPARACION,
):
    datos = jax.tree.map(_aplanar_bloque, transiciones)
    terminals = datos["terminated"] & ~datos["truncated"]
    if reward_mode in MODOS_COMPARACION:
        terminals = terminals | datos["died"]
    return ReplayBatch(
        obs_spatial=datos["obs_spatial"],
        obs_global=datos["obs_global"],
        actions=datos["actions"],
        rewards=_recompensas(datos, reward_mode, escala_pellets),
        next_obs_spatial=datos["next_obs_spatial"],
        next_obs_global=datos["next_obs_global"],
        terminals=terminals,
        next_legal=datos["next_legal"],
    )


def almacenar_bloque_gpu(
    buffer, transiciones, reward_mode="original", *,
    escala_pellets=ESCALA_PELLETS_COMPARACION,
):
    """Inserta las experiencias y devuelve las métricas aún en el dispositivo."""
    buffer.add_batch(_preparar_lote_gpu(transiciones, reward_mode, escala_pellets=escala_pellets))
    return {
        nombre: transiciones[nombre]
        for nombre in (
            "rewards", "died", "level_cleared", "truncated",
            "terminated", "episode_score",
        )
    }
