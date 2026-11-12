
"""Visualiza una partida utilizando un checkpoint DQN."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import serialization

from pacman_az import env
from dqn.dqn_network import QNetwork
from visor import grabar_partida


SPATIAL_CHANNELS = env.OBS_SPATIAL_CHANNELS


def cargar_parametros(checkpoint):
    """Carga los parámetros online de un checkpoint."""

    datos = serialization.msgpack_restore(
        Path(checkpoint).expanduser().read_bytes()
    )

    if "params" not in datos:
        raise ValueError("El checkpoint no contiene parámetros.")

    return jax.device_put(datos["params"])


def crear_politica(params):
    """Construye una política greedy que respeta acciones legales."""

    red = QNetwork()

    def politica(estado, key):
        obs = env.observe(estado)

        espacial = obs[None, ..., :SPATIAL_CHANNELS]
        globales = obs[0, 0, SPATIAL_CHANNELS:][None, :]

        q = red.apply(
            {"params": params},
            espacial,
            globales,
        )[0]

        legales = env.legal_actions(estado)

        q = jnp.where(legales, q, -jnp.inf)

        return jnp.argmax(q).astype(jnp.int32)

    return politica


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--salida", type=Path, default=Path("dqn.mp4"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--segundos", type=int, default=30)

    args = parser.parse_args()

    args.salida = args.salida.expanduser()
    args.salida.parent.mkdir(parents=True, exist_ok=True)

    print("Cargando checkpoint...", flush=True)

    params = cargar_parametros(args.checkpoint)
    politica = crear_politica(params)

    print("Generando partida greedy...", flush=True)

    score = grabar_partida(
        politica,
        str(args.salida),
        seed=args.seed,
        segundos=args.segundos,
    )

    print("Vídeo guardado:", args.salida)
    print("Puntuación del último frame:", score)


if __name__ == "__main__":
    main()
