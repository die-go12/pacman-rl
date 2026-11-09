import jax.numpy as jnp
from flax import linen as nn


class QNetwork(nn.Module):

    @nn.compact
    def __call__(self, obs):

        # Separar observaciones
        spatial = obs[:, :, :, :14]
        global_state = obs[:, 0, 0, 14:]

        # Procesamiento espacial
        x = nn.Conv(16, (3, 3), strides=(2, 2))(spatial)
        x = nn.relu(x)

        x = nn.Conv(32, (3, 3), strides=(2, 2))(x)
        x = nn.relu(x)

        # Combinar información
        x = x.reshape((x.shape[0], -1))
        x = jnp.concatenate([x, global_state], axis=-1)

        # Calcular valores Q
        x = nn.Dense(128)(x)
        x = nn.relu(x)

        return nn.Dense(4)(x)