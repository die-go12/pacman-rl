
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import serialization

from pacman_az import env
from dqn.dqn_network import QNetwork
from visor import grabar_partida


# Ubicación del modelo guardado.
MODEL_PATH = Path(__file__).resolve().parent / "models" / "dqn_model.msgpack"


def main():
    """Carga el modelo entrenado y graba una partida."""

    # Crear la estructura de parámetros esperada por la red.
    network = QNetwork()
    estado = env.reset(jax.random.PRNGKey(0))
    obs = env.observe(estado)[None, ...]
    parametros_iniciales = network.init(jax.random.PRNGKey(2), obs)

    # Recuperar los parámetros aprendidos.
    with open(MODEL_PATH, "rb") as archivo:
        parametros = serialization.from_bytes(
            parametros_iniciales, archivo.read()
        )

    print("Modelo DQN cargado correctamente.")



    def politica_dqn(estado, key):
        """Selecciona la mejor acción legal sin exploración."""

        obs = env.observe(estado)[None, ...]
        q_values = network.apply(parametros, obs)[0]

        # Excluir acciones ilegales antes de elegir el mayor Q.
        q_validos = jnp.where(
            env.legal_actions(estado), q_values, -jnp.inf
        )

        return jnp.argmax(q_validos).astype(jnp.int32)

    # Crear la carpeta de videos si no existe.
    video_dir = Path(__file__).resolve().parent / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    # Grabar una partida con el modelo recuperado.
    video_path = video_dir / "dqn_modelo_3.mp4"

    puntaje = grabar_partida(
        politica_dqn,
        video_path,
        seed=100,
        segundos=30
    )

    print(f"Video generado: {video_path}")
    print(f"Puntaje reportado por el visor: {puntaje}")


if __name__ == "__main__":
    main()
