from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state

from pacman_az import env
from dqn.dqn_network import QNetwork


# Dimensiones de las observaciones.
H, W, _ = env.OBS_SHAPE
SPATIAL_CHANNELS = env.OBS_SPATIAL_CHANNELS
GLOBAL_CHANNELS = env.OBS_SHAPE[-1] - SPATIAL_CHANNELS

class DQNTrainState(train_state.TrainState):
    """Estado de entrenamiento con red online y red objetivo."""

    target_params: Any


def create_train_state(
    rng, learning_rate=1e-4, grad_clip_norm=10.0
):
    """Inicializa la red, el optimizador y la red objetivo."""

    network = QNetwork()

    # Entradas ficticias para inicializar los parámetros.
    dummy_spatial = jnp.zeros(
        (1, H, W, SPATIAL_CHANNELS),
        dtype=jnp.float32,
    )

    dummy_global = jnp.zeros(
        (1, GLOBAL_CHANNELS),
        dtype=jnp.float32,
    )

    params = network.init(
        rng,
        dummy_spatial,
        dummy_global,
    )["params"]

    # Adam con clipping global de gradientes.
    optimizer = optax.chain(
        optax.clip_by_global_norm(grad_clip_norm),
        optax.adam(learning_rate),
    )

    return DQNTrainState.create(
        apply_fn=network.apply,
        params=params,
        target_params=params,
        tx=optimizer,
    )


@jax.jit
def train_step(state, batch, gamma, reward_scale, huber_delta):
    """Realiza una actualización de gradiente del DQN."""

    # Recuperar el minibatch y convertir las entradas
    # espaciales comprimidas a float32 para la red.
    spatial = jnp.asarray(
        batch.obs_spatial, dtype=jnp.float32
    )
    globales = jnp.asarray(
        batch.obs_global, dtype=jnp.float32
    )

    actions = jnp.asarray(batch.actions, dtype=jnp.int32)
    rewards = jnp.asarray(batch.rewards, dtype=jnp.float32)

    next_spatial = jnp.asarray(
        batch.next_obs_spatial, dtype=jnp.float32
    )
    next_global = jnp.asarray(
        batch.next_obs_global, dtype=jnp.float32
    )

    terminals = jnp.asarray(batch.terminals, dtype=jnp.bool_)
    next_legal = jnp.asarray(batch.next_legal, dtype=jnp.bool_)

    def loss_fn(params):

        # Q(s,a): predicción de la red online.
        q_values = state.apply_fn(
            {"params": params},
            spatial,
            globales,
        )

        q_selected = jnp.take_along_axis(
            q_values,
            actions[:, None],
            axis=1,
        ).squeeze(axis=1)

        # Q(s',a'): estimación de la red objetivo.
        next_q_values = state.apply_fn(
            {"params": state.target_params},
            next_spatial,
            next_global,
        )

        # Excluir acciones ilegales del siguiente estado.
        next_q_values = jnp.where(
            next_legal,
            next_q_values,
            jnp.finfo(next_q_values.dtype).min,
        )

        max_next_q = jnp.max(next_q_values, axis=1)

        # Game over real: no se realiza bootstrap.
        # Los safety cuts sí permiten bootstrap.
        max_next_q = jnp.where(
            terminals,
            0.0,
            max_next_q,
        )

        scaled_rewards = rewards * reward_scale

        targets = scaled_rewards + gamma * max_next_q

        # El objetivo TD no debe recibir gradientes.
        targets = jax.lax.stop_gradient(targets)

        td_errors = targets - q_selected

        loss = jnp.mean(
            optax.huber_loss(
                q_selected,
                targets,
                delta=huber_delta,
            )
        )

        metrics = {
            "q_mean": jnp.mean(q_selected),
            "target_mean": jnp.mean(targets),
            "td_abs_mean": jnp.mean(jnp.abs(td_errors)),
            "reward_mean": jnp.mean(rewards),
            "scaled_reward_mean": jnp.mean(scaled_rewards),
        }

        return loss, metrics

    # Calcular pérdida y gradientes en una misma evaluación.
    (loss, metrics), grads = jax.value_and_grad(
        loss_fn,
        has_aux=True,
    )(state.params)

    grad_norm = optax.global_norm(grads)

    # Actualizar exclusivamente la red online.
    state = state.apply_gradients(grads=grads)

    metrics = {
        **metrics,
        "loss": loss,
        "grad_norm": grad_norm,
    }

    return state, metrics


@jax.jit
def sync_target_network(state):
    """Copia los parámetros online a la red objetivo."""

    return state.replace(
        target_params=state.params,
    )
