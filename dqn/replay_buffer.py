from collections import deque
import random
import jax.numpy as jnp



class ReplayBuffer:
    """Almacena las experiencias que el agente utilizará para aprender."""

    def __init__(self, capacity, seed=0):
        # Memoria con capacidad máxima definida.
        # Al llenarse, descarta automáticamente la experiencia más antigua.
        self.memory = deque(maxlen=capacity)
        # Generador aleatorio independiente con semilla fija.
        self.rng = random.Random(seed)

    def add(self, obs, action, reward, next_obs, terminal, next_legal_mask):
        """Agrega una experiencia a la memoria del agente."""

        # Guardamos los datos de la transición como una tupla.
        experience = (
            obs,
            action,
            reward,
            next_obs,
            terminal,
            next_legal_mask
        )

        # Si la memoria está llena, deque elimina la más antigua.
        self.memory.append(experience)

    def sample(self, batch_size):
        """Selecciona un conjunto aleatorio de experiencias."""

        # Comprobamos que existan suficientes experiencias.
        if batch_size > len(self.memory):
            raise ValueError("No hay suficientes experiencias almacenadas.")

        # Elegimos índices aleatorios sin repetir.
        indices = self.rng.sample(range(len(self.memory)), batch_size)

        # Recuperamos las experiencias correspondientes.
        return [self.memory[i] for i in indices]

    def sample_batch(self, batch_size):
        """Prepara un batch de experiencias para entrenar DQN."""

        # Seleccionar experiencias aleatorias de la memoria.
        batch = self.sample(batch_size)

        # Agrupar cada componente en un tensor.
        return {
            "obs": jnp.stack([exp[0] for exp in batch]),
            "actions": jnp.array([exp[1] for exp in batch], dtype=jnp.int32),
            "rewards": jnp.array([exp[2] for exp in batch], dtype=jnp.float32),
            "next_obs": jnp.stack([exp[3] for exp in batch]),
            "terminals": jnp.array([exp[4] for exp in batch], dtype=jnp.bool_),
            "next_legal_masks": jnp.array([exp[5] for exp in batch], dtype=jnp.bool_)
        }