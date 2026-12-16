"""Policy/value ResNet (flax.linen) and the categorical value transform helpers."""

from __future__ import annotations

import dataclasses
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from agentes.gumbel.config import Config

H_EPS = 1e-3


# ---------------------------------------------------------------------------
# MuZero value transform
# ---------------------------------------------------------------------------
def h(x: jax.Array, eps: float = H_EPS) -> jax.Array:
    """h(x) = sign(x) (sqrt(|x| + 1) - 1) + eps x."""
    return jnp.sign(x) * (jnp.sqrt(jnp.abs(x) + 1.0) - 1.0) + eps * x


def h_inv(y: jax.Array, eps: float = H_EPS) -> jax.Array:
    """Exact inverse of `h`."""
    inner = (jnp.sqrt(1.0 + 4.0 * eps * (jnp.abs(y) + 1.0 + eps)) - 1.0) / (2.0 * eps)
    return jnp.sign(y) * (jnp.square(inner) - 1.0)


@dataclasses.dataclass(frozen=True)
class ValueSupport:
    """Evenly spaced atoms in h-space."""

    vmin: float
    vmax: float
    size: int

    @classmethod
    def from_config(cls, cfg: Config) -> "ValueSupport":
        return cls(cfg.value_support_min, cfg.value_support_max, cfg.value_support_size)

    @property
    def atoms(self) -> jax.Array:
        return jnp.linspace(self.vmin, self.vmax, self.size, dtype=jnp.float32)

    def encode(self, value: jax.Array) -> jax.Array:
        """Two-hot target probabilities of h(value) (value in scaled reward units)."""
        return scalar_to_two_hot(h(value), self.vmin, self.vmax, self.size)

    def decode(self, logits: jax.Array) -> jax.Array:
        """Scalar value (scaled reward units) from value logits."""
        return logits_to_scalar(logits, self.vmin, self.vmax, self.size)


def scalar_to_two_hot(x: jax.Array, vmin: float, vmax: float, size: int) -> jax.Array:
    """Projects x (already in support space) onto its two neighbouring atoms.

    The expectation of the result under the atoms equals clip(x, vmin, vmax).
    """
    x = jnp.clip(x.astype(jnp.float32), vmin, vmax)
    delta = (vmax - vmin) / (size - 1)
    pos = (x - vmin) / delta
    lower = jnp.clip(jnp.floor(pos), 0, size - 1)
    upper_w = pos - lower
    lower_i = lower.astype(jnp.int32)
    upper_i = jnp.minimum(lower_i + 1, size - 1)
    probs = jax.nn.one_hot(lower_i, size) * (1.0 - upper_w)[..., None]
    probs = probs + jax.nn.one_hot(upper_i, size) * upper_w[..., None]
    return probs


def logits_to_scalar(logits: jax.Array, vmin: float, vmax: float, size: int) -> jax.Array:
    """Expected atom under softmax(logits), mapped back through h^-1."""
    atoms = jnp.linspace(vmin, vmax, size, dtype=jnp.float32)
    probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    return h_inv(jnp.sum(probs * atoms, axis=-1))


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    """Pre-activation residual block: LN -> ReLU -> conv -> LN -> ReLU -> conv (+ skip)."""

    channels: int
    dtype: Any = jnp.bfloat16

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        y = nn.relu(nn.LayerNorm(dtype=self.dtype)(x))
        y = nn.Conv(self.channels, (3, 3), dtype=self.dtype, use_bias=False)(y)
        y = nn.relu(nn.LayerNorm(dtype=self.dtype)(y))
        # Zero-init so every block starts as identity (stable deep pre-act nets).
        y = nn.Conv(self.channels, (3, 3), dtype=self.dtype,
                    kernel_init=nn.initializers.zeros)(y)
        return x + y


def space_to_depth(x: jax.Array, block: int = 2) -> jax.Array:
    """[B, H, W, C] -> [B, ceil(H/b), ceil(W/b), b*b*C] (zero-pads odd sizes; lossless)."""
    b, hgt, wid, c = x.shape
    ph, pw = (-hgt) % block, (-wid) % block
    if ph or pw:
        x = jnp.pad(x, ((0, 0), (0, ph), (0, pw), (0, 0)))
    h2, w2 = (hgt + ph) // block, (wid + pw) // block
    x = x.reshape(b, h2, block, w2, block, c).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(b, h2, w2, block * block * c)


class PacmanNet(nn.Module):
    """obs [B, H, W, C] float32 -> (policy logits [B, A], value logits [B, S]) float32.

    stem="s2d" (default): the first `spatial_channels` obs channels are rearranged 2x2
    space-to-depth (31x28 -> 16x14, lossless) and convolved at 16x14; the remaining
    channels are constant broadcast planes, read once per sample (obs[:, 0, 0]) and added
    to the trunk through a Dense layer. No activation is ever materialized at 31x28, which
    matters because the Jetson is memory-bandwidth bound (~3x faster self-play than "full").
    stem="full": the spec's original stem (3x3 conv on all channels at 31x28, then stride 2).
    """

    num_actions: int
    stem_channels: int = 32
    channels: int = 64
    num_blocks: int = 4
    head_channels: int = 8
    value_hidden: int = 128
    value_bins: int = 101
    stem: str = "s2d"
    spatial_channels: int | None = None  # leading obs channels that vary spatially (None = all)
    dtype: Any = jnp.bfloat16

    @nn.compact
    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        if self.stem == "full":
            x = obs.astype(self.dtype)
            # Stem at full resolution (fine detail: pellets, exact positions).
            x = nn.Conv(self.stem_channels, (3, 3), dtype=self.dtype)(x)
            x = nn.relu(nn.LayerNorm(dtype=self.dtype)(x))
            # Stride-2 downsample (31x28 -> 16x14).
            x = nn.Conv(self.channels, (3, 3), strides=(2, 2), dtype=self.dtype)(x)
        elif self.stem == "s2d":
            total = obs.shape[-1]
            cs = self.spatial_channels if self.spatial_channels and self.spatial_channels < total else total
            spatial = obs[..., :cs]
            pad_c = (-cs) % 4  # 4*C input channels -> multiple of 16 (tensor-core friendly)
            if pad_c:
                spatial = jnp.pad(spatial, ((0, 0), (0, 0), (0, 0), (0, pad_c)))
            x = space_to_depth(spatial.astype(self.dtype))
            x = nn.Conv(self.channels, (3, 3), dtype=self.dtype)(x)
            if cs < total:
                # float32 (and full-precision dot, not TF32): the countdown planes (e.g. the
                # scatter/chase progress, 1/620 per step) move far below bf16 resolution near 1.
                # Same params.
                scalars = obs[:, 0, 0, cs:].astype(jnp.float32)
                bias = nn.Dense(self.channels, dtype=jnp.float32,
                                precision=jax.lax.Precision.HIGHEST)(scalars)
                x = x + bias.astype(self.dtype)[:, None, None, :]
        else:
            raise ValueError(f"unknown stem {self.stem!r}")
        for _ in range(self.num_blocks):
            x = ResBlock(self.channels, dtype=self.dtype)(x)
        x = nn.relu(nn.LayerNorm(dtype=self.dtype)(x))

        p = nn.Conv(self.head_channels, (1, 1), dtype=self.dtype)(x)
        p = nn.relu(nn.LayerNorm(dtype=self.dtype)(p))
        p = p.reshape(p.shape[0], -1)
        policy_logits = nn.Dense(self.num_actions, dtype=self.dtype,
                                 kernel_init=nn.initializers.zeros)(p)

        v = nn.Conv(self.head_channels, (1, 1), dtype=self.dtype)(x)
        v = nn.relu(nn.LayerNorm(dtype=self.dtype)(v))
        v = v.reshape(v.shape[0], -1)
        v = nn.relu(nn.Dense(self.value_hidden, dtype=self.dtype)(v))
        value_logits = nn.Dense(self.value_bins, dtype=self.dtype,
                                kernel_init=nn.initializers.zeros)(v)
        return policy_logits.astype(jnp.float32), value_logits.astype(jnp.float32)


def make_network(cfg: Config, num_actions: int, spatial_channels: int | None = None) -> PacmanNet:
    """`spatial_channels`: env.OBS_SPATIAL_CHANNELS when the env exports it (s2d stem only)."""
    return PacmanNet(
        num_actions=num_actions,
        stem_channels=cfg.stem_channels,
        channels=cfg.channels,
        num_blocks=cfg.num_blocks,
        head_channels=cfg.head_channels,
        value_hidden=cfg.value_hidden,
        value_bins=cfg.value_support_size,
        stem=cfg.stem,
        spatial_channels=spatial_channels,
        dtype=jnp.dtype(cfg.compute_dtype),
    )


def init_params(net: PacmanNet, key: jax.Array, obs_shape: tuple[int, ...]) -> Any:
    """f32 params for a batch-1 dummy observation."""
    dummy = jnp.zeros((1, *obs_shape), jnp.float32)
    return net.init(key, dummy)


def param_count(params: Any) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
