"""Recolección vectorizada de experiencias para DQN en Pac-Man."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from pacman_az import env
from dqn.dqn_network import QNetwork
from dqn.dqn_policy import seleccionar_accion


SPATIAL_CHANNELS = env.OBS_SPATIAL_CHANNELS


def iniciar_recolector(key, num_envs=4):
    """Crea partidas independientes y sus claves aleatorias."""
    key_env, key_policy = jax.random.split(key)

    claves_entorno = jax.random.split(key_env, num_envs)
    claves_politica = jax.random.split(key_policy, num_envs)

    estados = jax.vmap(env.reset)(claves_entorno)

    return estados, claves_politica


def descomponer_recompensa(estados, acciones, info):
    """Separa la recompensa original entre objetos y fantasmas."""

    # Identificar la casilla a la que se mueve Pac-Man.
    posiciones = estados.pacman[:, 0] * env.W + estados.pacman[:, 1]
    vecinos = jnp.asarray(env._NEIGHBOR)[posiciones]

    destinos = jnp.take_along_axis(
        vecinos, acciones[:, None], axis=1
    ).squeeze(1)

    # Si el movimiento está bloqueado, permanece en su casilla.
    destinos = jnp.where(destinos >= 0, destinos, posiciones)

    # Identificar el objeto consumido.
    tableros = estados.pellets.reshape(
        (estados.pacman.shape[0], -1)
    )

    objetos = jnp.take_along_axis(
        tableros, destinos[:, None], axis=1
    ).squeeze(1)

    # Recompensa original por pellets y píldoras.
    recompensa_objetos = (
        jnp.where(objetos == 1, 10.0, 0.0)
        + jnp.where(objetos == 2, 50.0, 0.0)
    )

    # La recompensa restante corresponde a los fantasmas.
    recompensa_fantasmas = info.reward - recompensa_objetos

    return recompensa_objetos, recompensa_fantasmas

@partial(jax.jit, static_argnames=("pasos",))
def recolectar(
    params,
    estados,
    claves,
    epsilon,
    gamma=0.99,
    reward_shaping=True,
    potential_scale=10.0,
    ghost_reward_weight=1.0,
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

        # 5. Separar recompensa por objetos y fantasmas.
        recompensa_objetos, recompensa_fantasmas = (
            descomponer_recompensa(estados, acciones, info)
        )
        recompensa_ponderada = (
            recompensa_objetos
            + ghost_reward_weight * recompensa_fantasmas
        )

        # 6. Calcular PBRS antes de reiniciar los entornos.
        def potencial(estado):
            consumidos = (
                (estado.level - 1) * env.TOTAL_PELLETS
                + (env.TOTAL_PELLETS - estado.pellets_left)
            )
            progreso = 1.0 - jnp.power(
                0.5,
                consumidos.astype(jnp.float32) / env.TOTAL_PELLETS,
            )
            supervivencia = (
                estado.lives.astype(jnp.float32) / env.START_LIVES
            )
            return potential_scale * (
                0.8 * progreso + 0.2 * supervivencia
            )

        potencial_actual = jax.vmap(potencial)(estados)
        potencial_siguiente = jax.vmap(potencial)(siguientes)

        # Solo el game over real es terminal; los truncamientos conservan bootstrap.
        terminal_real = info.terminated & ~info.truncated
        potencial_siguiente = jnp.where(
            terminal_real, 0.0, potencial_siguiente
        )
        shaping = gamma * potencial_siguiente - potencial_actual

        reward_training = jnp.where(
            reward_shaping,
            recompensa_ponderada + shaping,
            recompensa_ponderada,
        )

        # 7. Guardar el estado siguiente ANTES de reiniciar.
        obs_siguiente = jax.vmap(env.observe)(siguientes)
        legales_siguientes = jax.vmap(env.legal_actions)(siguientes)

        transicion = {
            "obs_spatial": espacial.astype(jnp.float16),
            "obs_global": globales,
            "actions": acciones,
            "rewards": reward_training,
            # Se conserva la recompensa original para trazabilidad.
            "original_rewards": info.reward,
            "shaping_rewards": jnp.where(
                reward_shaping, shaping, 0.0
            ),
            "object_rewards": recompensa_objetos,
            "ghost_rewards": recompensa_fantasmas,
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

        # 8. Obtener nuevas claves para el próximo movimiento.
        claves_divididas = jax.vmap(jax.random.split)(claves)
        claves = claves_divididas[:, 0]
        claves_reset = claves_divididas[:, 1]

        # 9. Preparar nuevos estados para partidas terminadas.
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


def almacenar_bloque(buffer, transiciones):
    """Transfiere un bloque a RAM y lo incorpora al Replay Buffer."""
    datos = jax.device_get(transiciones)

    # Convertir [pasos, entornos, ...] a [experiencias, ...].
    def aplanar(array):
        array = np.asarray(array)
        return array.reshape((-1,) + array.shape[2:])

    datos = {
        nombre: aplanar(valor)
        for nombre, valor in datos.items()
    }

    buffer.add_batch(
        obs_spatial=datos["obs_spatial"],
        obs_global=datos["obs_global"],
        actions=datos["actions"],
        rewards=datos["rewards"],
        original_rewards=datos["original_rewards"],
        next_obs_spatial=datos["next_obs_spatial"],
        next_obs_global=datos["next_obs_global"],
        next_legal=datos["next_legal"],
        terminated=datos["terminated"],
        truncated=datos["truncated"],
    )

    # Resumen del bloque, usando recompensas originales.
    return {
        "transiciones": len(datos["actions"]),
        "recompensa_total": float(datos["original_rewards"].sum()),
        "recompensa_entrenamiento_total": float(datos["rewards"].sum()),
        "recompensa_objetos": float(datos["object_rewards"].sum()),
        "recompensa_fantasmas": float(datos["ghost_rewards"].sum()),
        "shaping_medio": float(datos["shaping_rewards"].mean()),
        "muertes": int(datos["died"].sum()),
        "niveles_completados": int(datos["level_cleared"].sum()),
        "pellets": int(datos["pellets_eaten"].sum()),
        "fantasmas": int(datos["ghosts_eaten"].sum()),
        "episodios_terminados": int(datos["terminated"].sum()),
        "truncamientos": int(datos["truncated"].sum()),
    }
