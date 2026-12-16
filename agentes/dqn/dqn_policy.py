
import jax
import jax.numpy as jnp


def seleccionar_accion(key, valores_q, acciones_legales, epsilon):
    """Selecciona una acción legal mediante epsilon-greedy."""

    key, key_explorar, key_aleatoria = jax.random.split(key, 3)

    # Explotación: elegir la acción legal con mayor Q.
    q_validos = jnp.where(acciones_legales, valores_q, -jnp.inf)
    mejor_accion = jnp.argmax(q_validos)

    # Exploración: todas las acciones legales tienen igual probabilidad.
    logits = jnp.where(acciones_legales, 0.0, -jnp.inf)
    accion_aleatoria = jax.random.categorical(key_aleatoria, logits)

    # Decidir entre explorar y explotar sin condiciones de Python.
    explorar = jax.random.bernoulli(key_explorar, epsilon)
    accion = jnp.where(explorar, accion_aleatoria, mejor_accion)

    return key, accion
