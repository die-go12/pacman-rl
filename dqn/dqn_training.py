import jax.numpy as jnp
import jax
import optax

def compute_bellman_targets(rewards, q_next, terminals, legal_masks, gamma):
    """Calcula los objetivos de Bellman para un batch de experiencias."""

    # Excluir las acciones ilegales del siguiente estado.
    q_validos = jnp.where(legal_masks, q_next, -jnp.inf)

    # Obtener el mayor valor Q futuro para cada experiencia.
    best_q = jnp.max(q_validos, axis=1)

    # Evitar valores infinitos cuando no hay acciones legales.
    best_q = jnp.where(jnp.isfinite(best_q), best_q, 0.0)

    # No considerar recompensas futuras si la partida terminó realmente.
    targets = rewards + gamma * jnp.where(terminals, 0.0, best_q)

    return targets

def sync_target_network(online_params):
    """Copia los parámetros de la red Online a la red Target."""

    # Crear una copia de todos los arreglos de parámetros.
    return jax.tree.map(lambda x: x.copy(), online_params)

def huber_loss(q_pred, targets, delta=1.0):
    """Calcula la pérdida Huber promedio de un batch."""

    # Diferencia entre el valor esperado y la predicción de la red.
    error = targets - q_pred
    abs_error = jnp.abs(error)

    # Separar la parte cuadrática de la parte lineal.
    quadratic = jnp.minimum(abs_error, delta)
    linear = abs_error - quadratic

    # Calcular la pérdida Huber para cada experiencia.
    losses = 0.5 * quadratic**2 + delta * linear

    # Promediar las pérdidas de todas las experiencias.
    return jnp.mean(losses)

def apply_online_update(online_params, optimizer_state, gradients, optimizer):
    """Actualiza los parámetros de la Online Network usando el optimizador."""

    # Calcular las actualizaciones a partir de los gradientes.
    updates, optimizer_state = optimizer.update(
        gradients, optimizer_state, online_params
    )

    # Aplicar las actualizaciones a los parámetros de la red.
    online_params = optax.apply_updates(online_params, updates)

    # Devolver los parámetros y el estado actualizado del optimizador.
    return online_params, optimizer_state

def dqn_loss(online_params, target_params, network, batch, gamma):
    """Calcula la pérdida de entrenamiento de DQN para un batch."""

    # Predecir los cuatro valores Q de cada estado.
    q_values = network.apply(online_params, batch["obs"])

    # Seleccionar únicamente el Q de la acción que realmente se ejecutó.
    actions = batch["actions"][:, None]
    q_pred = jnp.take_along_axis(q_values, actions, axis=1)[:, 0]

    # Estimar los valores Q futuros utilizando la Target Network.
    q_next = network.apply(target_params, batch["next_obs"])

    # Calcular los objetivos de Bellman con las acciones legales.
    targets = compute_bellman_targets(
        batch["rewards"],
        q_next,
        batch["terminals"],
        batch["next_legal_masks"],
        gamma
    )

    # Mantener los objetivos fijos durante el cálculo de gradientes.
    targets = jax.lax.stop_gradient(targets)

    # Medir el error entre las predicciones y los objetivos.
    return huber_loss(q_pred, targets)

def train_step(online_params, target_params, optimizer_state,
               optimizer, network, batch, gamma):
    """Realiza una actualización de entrenamiento de la Online Network."""

    # Definir la pérdida utilizando los parámetros actuales de Online.
    # Target permanece fija durante esta actualización.
    def loss_fn(params):
        return dqn_loss(params, target_params, network, batch, gamma)

    # Calcular simultáneamente la pérdida y sus gradientes.
    loss, gradients = jax.value_and_grad(loss_fn)(online_params)

    # Utilizar Adam para actualizar únicamente los parámetros de Online.
    online_params, optimizer_state = apply_online_update(
        online_params,
        optimizer_state,
        gradients,
        optimizer
    )

    # Devolver los parámetros actualizados y la pérdida calculada.
    return online_params, optimizer_state, loss