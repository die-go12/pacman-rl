import jax
import jax.numpy as jnp


def select_action(key, q_values, legal_mask, epsilon):

    key, k_explore, k_action = jax.random.split(key, 3)

    # Mejor acción legal según la red
    q_validos = jnp.where(legal_mask, q_values, -jnp.inf)
    greedy_action = jnp.argmax(q_validos)

    # Acción aleatoria entre las legales
    probabilities = legal_mask.astype(jnp.float32)
    probabilities = probabilities / jnp.sum(probabilities)
    random_action = jax.random.choice(
        k_action, 4, p=probabilities
    )

    # Decidir entre explorar y explotar
    explore = jax.random.bernoulli(k_explore, epsilon)

    action = jnp.where(explore, random_action, greedy_action)

    return key, action