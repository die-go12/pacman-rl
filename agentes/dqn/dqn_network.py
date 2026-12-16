import jax.numpy as jnp
from flax import linen as nn


class QNetwork(nn.Module):
    """Estima los cuatro valores Q a partir de la observación."""

    @nn.compact
    def __call__(self, espacial, globales):
        # Rama espacial: extrae características del tablero.
        x = nn.Conv(32, (3, 3), strides=(2, 2), padding="SAME")(espacial)
        x = nn.relu(x)

        x = nn.Conv(64, (3, 3), strides=(2, 2), padding="SAME")(x)
        x = nn.relu(x)

        x = x.reshape((x.shape[0], -1))
        x = nn.relu(nn.Dense(128)(x))

        # Rama global: procesa las 21 variables del estado.
        g = nn.relu(nn.Dense(32)(globales))

        # Combinamos ambas representaciones.
        x = jnp.concatenate([x, g], axis=-1)
        x = nn.relu(nn.Dense(128)(x))

        # Un valor Q por acción, sin softmax.
        return nn.Dense(4)(x)
