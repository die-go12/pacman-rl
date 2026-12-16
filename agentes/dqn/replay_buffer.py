from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from pacman_az import env


# Dimensiones obtenidas directamente del entorno.
H, W, _ = env.OBS_SHAPE
SPATIAL_CHANNELS = env.OBS_SPATIAL_CHANNELS
GLOBAL_CHANNELS = env.OBS_SHAPE[-1] - SPATIAL_CHANNELS
NUM_ACTIONS = env.NUM_ACTIONS


class ReplayBatch(NamedTuple):
    """Minibatch de experiencias muestreadas."""

    obs_spatial: np.ndarray
    obs_global: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs_spatial: np.ndarray
    next_obs_global: np.ndarray
    terminals: np.ndarray
    next_legal: np.ndarray


_LAYOUT = {
    "obs_spatial": ((H, W, SPATIAL_CHANNELS), np.float16),
    "obs_global": ((GLOBAL_CHANNELS,), np.float32),
    "actions": ((), np.int8),
    "rewards": ((), np.float32),
    "next_obs_spatial": ((H, W, SPATIAL_CHANNELS), np.float16),
    "next_obs_global": ((GLOBAL_CHANNELS,), np.float32),
    "terminals": ((), np.bool_),
    "next_legal": ((NUM_ACTIONS,), np.bool_),
}


def _crear_almacen(buffer, capacity, seed, nuevo, resume):
    if capacity <= 0:
        raise ValueError("La capacidad debe ser positiva.")

    buffer.capacity = int(capacity)
    buffer.rng = np.random.default_rng(seed)
    buffer.position = 0
    buffer.size = 0
    if resume is None:
        return ReplayBatch(**{
            name: nuevo((capacity, *shape), dtype=dtype)
            for name, (shape, dtype) in _LAYOUT.items()
        })

    archivo, datos = resume
    size, position = datos["size"], datos["position"]
    if not 0 <= size <= capacity or not 0 <= position < capacity:
        raise ValueError("Tamaño o posición inválidos en el replay guardado.")
    if size < capacity and position != size:
        raise ValueError("Posición inválida en el replay parcialmente lleno.")
    buffer.size, buffer.position = size, position
    buffer.rng.bit_generator.state = datos["rng"]
    return ReplayBatch(**{
        name: _cargar_array_replay(archivo, name, shape, dtype, size, capacity)
        for name, (shape, dtype) in _LAYOUT.items()
    })


def _cargar_array_replay(archivo, name, shape, dtype, size, capacity):
    datos = archivo[f"replay_{name}"]
    if datos.shape != (size, *shape) or datos.dtype != dtype:
        raise ValueError(f"El arreglo {name} del replay es incompatible.")
    if size < capacity:
        almacen = np.empty((capacity, *shape), dtype=dtype)
        almacen[:size] = datos
        datos = almacen
    return datos


@partial(jax.jit, donate_argnums=(0,))
def _insertar_en_dispositivo(almacen, lote, inicio):
    capacidad = almacen.actions.shape[0]
    indices = (inicio + jnp.arange(lote.actions.shape[0])) % capacidad
    return jax.tree.map(
        lambda destino, datos: destino.at[indices].set(datos.astype(destino.dtype)),
        almacen,
        lote,
    )


@jax.jit
def _muestrear_en_dispositivo(almacen, indices):
    lote = jax.tree.map(lambda datos: datos[indices], almacen)
    return lote._replace(actions=lote.actions.astype(jnp.int32))


class ReplayBufferGPU:
    """Buffer circular para los lotes producidos por el recolector de JAX."""

    def __init__(self, capacity, seed, device, resume=None):
        self.device = device
        with jax.default_device(device):
            almacen = _crear_almacen(self, capacity, seed, jnp.zeros, resume)
        self.almacen = jax.device_put(almacen, device) if resume is not None else almacen

    def arrays_reanudacion(self):
        return {
            f"replay_{name}": getattr(self.almacen, name)[:self.size]
            for name in _LAYOUT
        }

    def add_batch(self, lote):
        """Inserta transiciones del recolector que ya están en el dispositivo."""
        n = lote.actions.shape[0]
        if n == 0:
            return

        inicio = self.position
        if n > self.capacity:
            offset = n - self.capacity
            lote = jax.tree.map(lambda datos: datos[offset:], lote)
            inicio = (inicio + offset) % self.capacity

        self.almacen = _insertar_en_dispositivo(self.almacen, lote, inicio)
        self.position = (self.position + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size):
        return self._sample(batch_size, (batch_size,))

    def sample_batches(self, batch_size, num_batches):
        """Muestrea varios minibatches independientes con una sola transferencia."""
        return self._sample(batch_size, (num_batches, batch_size))

    def _sample(self, batch_size, shape):
        if batch_size <= 0:
            raise ValueError("batch_size debe ser positivo.")
        if self.size < batch_size:
            raise ValueError("No hay suficientes experiencias.")

        # Reutilizar la secuencia del buffer CPU. Solo se transfieren los índices.
        indices = self.rng.integers(0, self.size, size=shape).astype(np.int32)
        return _muestrear_en_dispositivo(
            self.almacen, jax.device_put(indices, self.device)
        )

    def __len__(self):
        return self.size


class ReplayBuffer:
    """Buffer circular de experiencias para DQN."""

    def __init__(self, capacity=20_000, seed=0, resume=None):
        almacen = _crear_almacen(self, capacity, seed, np.empty, resume)
        for name in _LAYOUT:
            setattr(self, name, getattr(almacen, name))

    def arrays_reanudacion(self):
        return {
            f"replay_{name}": getattr(self, name)[:self.size]
            for name in _LAYOUT
        }

    def add_batch(
        self,
        obs_spatial,
        obs_global,
        actions,
        rewards,
        next_obs_spatial,
        next_obs_global,
        next_legal,
        terminated,
        truncated,
        *,
        died=None,
    ):
        """Agrega un bloque de transiciones al buffer.

        Las entradas deben estar en memoria CPU.
        """

        obs_spatial = np.asarray(obs_spatial)
        obs_global = np.asarray(obs_global)
        actions = np.asarray(actions, dtype=np.int32)
        rewards = np.asarray(rewards, dtype=np.float32)

        next_obs_spatial = np.asarray(next_obs_spatial)
        next_obs_global = np.asarray(next_obs_global)
        next_legal = np.asarray(next_legal, dtype=np.bool_)

        terminated = np.asarray(terminated, dtype=np.bool_)
        truncated = np.asarray(truncated, dtype=np.bool_)

        if actions.ndim != 1:
            raise ValueError("actions debe tener forma (B,).")

        n = len(actions)

        if n == 0:
            return

        expected_shapes = {
            "obs_spatial": (n, H, W, SPATIAL_CHANNELS),
            "obs_global": (n, GLOBAL_CHANNELS),
            "rewards": (n,),
            "next_obs_spatial": (n, H, W, SPATIAL_CHANNELS),
            "next_obs_global": (n, GLOBAL_CHANNELS),
            "next_legal": (n, NUM_ACTIONS),
            "terminated": (n,),
            "truncated": (n,),
        }

        arrays = {
            "obs_spatial": obs_spatial,
            "obs_global": obs_global,
            "rewards": rewards,
            "next_obs_spatial": next_obs_spatial,
            "next_obs_global": next_obs_global,
            "next_legal": next_legal,
            "terminated": terminated,
            "truncated": truncated,
        }

        for name, expected in expected_shapes.items():
            if arrays[name].shape != expected:
                raise ValueError(
                    f"{name}: forma {arrays[name].shape}, "
                    f"se esperaba {expected}."
                )

        if np.any((actions < 0) | (actions >= NUM_ACTIONS)):
            raise ValueError("Se encontró una acción inválida.")

        if not np.all(np.isfinite(rewards)):
            raise ValueError("Se encontraron recompensas de entrenamiento no finitas.")

        terminals = terminated & ~truncated
        if died is not None:
            died = np.asarray(died, dtype=np.bool_)
            if died.shape != (n,):
                raise ValueError("died debe tener forma (B,).")
            terminals = terminals | died

        if np.any(~np.any(next_legal, axis=1) & ~terminals):
            raise ValueError(
                "Una transición no terminal no tiene acciones legales."
            )

        original_n = n

        # Si el bloque supera la capacidad, conservamos
        # únicamente sus transiciones más recientes.
        if n > self.capacity:
            offset = n - self.capacity

            obs_spatial = obs_spatial[offset:]
            obs_global = obs_global[offset:]
            actions = actions[offset:]
            rewards = rewards[offset:]
            next_obs_spatial = next_obs_spatial[offset:]
            next_obs_global = next_obs_global[offset:]
            next_legal = next_legal[offset:]
            terminals = terminals[offset:]

            start = (self.position + offset) % self.capacity
            n = self.capacity
        else:
            start = self.position

        indices = (
            start + np.arange(n)
        ) % self.capacity

        # Escritura circular.
        self.obs_spatial[indices] = obs_spatial
        self.obs_global[indices] = obs_global
        self.actions[indices] = actions.astype(np.int8)
        self.rewards[indices] = rewards

        self.next_obs_spatial[indices] = next_obs_spatial
        self.next_obs_global[indices] = next_obs_global
        self.next_legal[indices] = next_legal
        self.terminals[indices] = terminals

        self.position = (
            self.position + original_n
        ) % self.capacity

        self.size = min(
            self.capacity,
            self.size + original_n
        )

    def sample(self, batch_size):
        """Obtiene un minibatch mediante muestreo uniforme."""

        if batch_size <= 0:
            raise ValueError("batch_size debe ser positivo.")

        if self.size < batch_size:
            raise ValueError("No hay suficientes experiencias.")

        indices = self.rng.integers(
            0, self.size, size=batch_size
        )

        return ReplayBatch(
            obs_spatial=self.obs_spatial[indices],
            obs_global=self.obs_global[indices],
            actions=self.actions[indices].astype(np.int32),
            rewards=self.rewards[indices],
            next_obs_spatial=self.next_obs_spatial[indices],
            next_obs_global=self.next_obs_global[indices],
            terminals=self.terminals[indices],
            next_legal=self.next_legal[indices],
        )

    def __len__(self):
        return self.size
