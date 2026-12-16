"""Device-resident uniform replay ring buffer of compact env states + targets.

Observations are NOT stored: the learner regenerates them with vmap(env.observe)
inside the jitted update, which keeps the buffer ~1 KB per item.
"""

from __future__ import annotations

from typing import Any

import flax.struct
import jax
import jax.numpy as jnp


@flax.struct.dataclass
class ReplayItem:
    state: Any          # EnvState pytree (before the action)
    legal: jax.Array    # bool [A]
    policy: jax.Array   # f32 [A]  MCTS action weights
    value: jax.Array    # f32      TD(lambda) value target (scaled reward units)


@flax.struct.dataclass
class ReplayBuffer:
    data: ReplayItem    # every leaf has a leading [capacity] axis
    pos: jax.Array      # int32 next write index
    size: jax.Array     # int32 number of valid items

    @property
    def capacity(self) -> int:
        return jax.tree_util.tree_leaves(self.data)[0].shape[0]


def _zeros(shape: tuple[int, ...], dtype: Any) -> jax.Array:
    if jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):  # typed PRNG keys (default impl)
        return jax.random.wrap_key_data(jnp.zeros((*shape, 2), jnp.uint32))
    return jnp.zeros(shape, dtype)


def init_buffer(example: ReplayItem, capacity: int) -> ReplayBuffer:
    """Zero buffer shaped like `example` (one unbatched item; arrays or ShapeDtypeStructs)."""
    data = jax.tree_util.tree_map(lambda x: _zeros((capacity, *x.shape), x.dtype), example)
    return ReplayBuffer(data=data, pos=jnp.int32(0), size=jnp.int32(0))


def buffer_nbytes(buffer: ReplayBuffer) -> int:
    return int(sum(x.nbytes for x in jax.tree_util.tree_leaves(buffer.data)))


def add(buffer: ReplayBuffer, items: ReplayItem) -> ReplayBuffer:
    """Writes a batch of N items (N <= capacity) at the ring position, wrapping around."""
    n = jax.tree_util.tree_leaves(items)[0].shape[0]
    capacity = buffer.capacity
    if n > capacity:
        raise ValueError(f"cannot add {n} items to a buffer of capacity {capacity}")
    idx = (buffer.pos + jnp.arange(n, dtype=jnp.int32)) % capacity
    data = jax.tree_util.tree_map(
        lambda buf, x: buf.at[idx].set(x if x.dtype == buf.dtype else x.astype(buf.dtype)),
        buffer.data, items)
    return ReplayBuffer(
        data=data,
        pos=((buffer.pos + n) % capacity).astype(jnp.int32),
        size=jnp.minimum(buffer.size + n, capacity).astype(jnp.int32),
    )


def sample(buffer: ReplayBuffer, key: jax.Array, batch_size: int) -> ReplayItem:
    """Uniform sample (with replacement) among the valid items."""
    idx = jax.random.randint(key, (batch_size,), 0, jnp.maximum(buffer.size, 1))
    return jax.tree_util.tree_map(lambda x: x[idx], buffer.data)


def make_add_fn():
    """jit(add) donating the old buffer so the update happens in place."""
    return jax.jit(add, donate_argnums=0)


def flatten_time_batch(tree: Any) -> Any:
    """[T, B, ...] -> [T*B, ...] for every leaf."""
    return jax.tree_util.tree_map(lambda x: x.reshape((-1, *x.shape[2:])), tree)
