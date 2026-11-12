from typing import NamedTuple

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
    original_rewards: np.ndarray
    next_obs_spatial: np.ndarray
    next_obs_global: np.ndarray
    terminals: np.ndarray
    next_legal: np.ndarray


class ReplayBuffer:
    """Buffer circular de experiencias para DQN."""

    def __init__(self, capacity=20_000, seed=0):
        if capacity <= 0:
            raise ValueError("La capacidad debe ser positiva.")

        self.capacity = int(capacity)
        self.position = 0
        self.size = 0

        self.rng = np.random.default_rng(seed)

        # Observaciones espaciales comprimidas.
        self.obs_spatial = np.empty(
            (capacity, H, W, SPATIAL_CHANNELS), dtype=np.float16
        )
        self.next_obs_spatial = np.empty_like(self.obs_spatial)

        # Variables globales sin compresión.
        self.obs_global = np.empty(
            (capacity, GLOBAL_CHANNELS), dtype=np.float32
        )
        self.next_obs_global = np.empty_like(self.obs_global)

        # Información de las transiciones.
        self.actions = np.empty(capacity, dtype=np.int8)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.original_rewards = np.empty(capacity, dtype=np.float32)
        self.terminals = np.empty(capacity, dtype=np.bool_)
        self.next_legal = np.empty(
            (capacity, NUM_ACTIONS), dtype=np.bool_
        )

    def add_batch(
        self,
        obs_spatial,
        obs_global,
        actions,
        rewards,
        original_rewards,
        next_obs_spatial,
        next_obs_global,
        next_legal,
        terminated,
        truncated,
    ):
        """Agrega un bloque de transiciones al buffer.

        Las entradas deben estar en memoria CPU.
        """

        obs_spatial = np.asarray(obs_spatial)
        obs_global = np.asarray(obs_global)
        actions = np.asarray(actions, dtype=np.int32)
        rewards = np.asarray(rewards, dtype=np.float32)
        original_rewards = np.asarray(original_rewards, dtype=np.float32)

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
            "original_rewards": (n,),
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
            "original_rewards": original_rewards,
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
        if not np.all(np.isfinite(original_rewards)):
            raise ValueError("Se encontraron recompensas originales no finitas.")

        # Solo el game over real impide el bootstrap.
        terminals = terminated & ~truncated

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
            original_rewards = original_rewards[offset:]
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
        self.original_rewards[indices] = original_rewards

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
            original_rewards=self.original_rewards[indices],
            next_obs_spatial=self.next_obs_spatial[indices],
            next_obs_global=self.next_obs_global[indices],
            terminals=self.terminals[indices],
            next_legal=self.next_legal[indices],
        )

    def __len__(self):
        return self.size

    @property
    def memory_bytes(self):
        """Memoria reservada por los arreglos del buffer."""

        arrays = (
            self.obs_spatial,
            self.obs_global,
            self.actions,
            self.rewards,
            self.original_rewards,
            self.next_obs_spatial,
            self.next_obs_global,
            self.terminals,
            self.next_legal,
        )

        return sum(array.nbytes for array in arrays)
