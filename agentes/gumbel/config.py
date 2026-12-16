"""Training configuration: a flat dataclass with defaults plus `key=value` overrides."""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any, Iterable, Mapping


# Defaults tuned on the Jetson Orin Nano (8 GB shared RAM, 25 W mode), see scripts/bench_selfplay.py.
# The GPU is memory-bandwidth and launch bound, not FLOP bound: self-play cost is ~17 network
# evaluations per env step (16 simulations + root), so the network size dominates everything.
# Measured (s2d stem, command buffers on, iteration = self-play + K updates):
#   ch32 x2 blocks, B=256, T=64, 16 sims: 5.7 s/iter, 2.9k env steps/s, 11 steps/s per env, ~1 GB RAM
#   ch32 x2 blocks, B=256, T=64,  8 sims: 3.6 s/iter, 4.6k env steps/s, 18 steps/s per env
#   ch64 x4 blocks, B=256, T=32, 16 sims: 7.3 s/iter, 1.1k env steps/s, 4.4 steps/s per env (too slow
#                                          for the live view; the learner also runs 3x slower)
# B=256 already saturates the GPU (B=512 adds only ~10% throughput but halves the per-env
# playback the dashboard shows); T=64 keeps iterations in the 3-10 s range and gives TD(lambda)
# targets a longer horizon before they are truncated at the segment end.
@dataclasses.dataclass
class Config:
    # --- self-play / search ---
    num_envs: int = 256              # B parallel envs
    unroll: int = 64                 # T steps per self-play segment (one iteration)
    num_simulations: int = 16        # 8 is 1.6x faster; 16 searches ~2 plies deeper (ghost dodging)
    max_considered: int = 4          # Gumbel max_num_considered_actions
    gumbel_scale: float = 1.0
    gamma: float = 0.99
    td_lambda: float = 0.95
    reward_scale: float = 0.1        # reward_train = score_delta * reward_scale - death_penalty * died
    death_penalty: float = 10.0
    # Every death ends the game for the value targets (the "episodic life" trick from Atari),
    # while the game itself goes on with the lives left. Without it a spare life is worth only
    # the death penalty at gamma 0.99 (~100-step horizon), and the agent spent two lives in its
    # first ~1000 steps (a death also restarts the scatter/chase schedule) before playing
    # carefully on the last one.
    episodic_life: bool = True

    # --- network ---
    stem: str = "s2d"                # "s2d" (space-to-depth, all convs at 16x14) | "full" (spec stem at 31x28)
    stem_channels: int = 32          # full-resolution stem width (stem="full" only)
    channels: int = 32               # trunk width at 16x14 (64 costs ~2.5x in self-play and training)
    num_blocks: int = 2              # pre-activation residual blocks
    head_channels: int = 8           # 1x1 conv width feeding each head
    value_hidden: int = 128
    value_support_min: float = -25.0  # categorical value support, in h-space
    value_support_max: float = 25.0
    value_support_size: int = 101
    compute_dtype: str = "bfloat16"  # params are always float32

    # --- optimisation ---
    lr: float = 3e-4
    lr_warmup_steps: int = 500
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    batch: int = 512
    value_loss_weight: float = 1.0
    policy_loss_weight: float = 1.0

    # --- replay ---
    replay_capacity: int = 131072
    replay_ratio: float = 2.0        # sampled items per generated env step (K = 64 updates/iter)
    min_replay: int = 16384
    # The replay buffer is not checkpointed: after a resume, train only once it is this full
    # (and >= min_replay), so the first fresh segments are not heavily oversampled.
    resume_replay_fraction: float = 0.5

    # --- outputs / bookkeeping ---
    export_games: int = 4
    keep_segments: int = 12
    checkpoint_every: int = 25
    keep_ckpts: int = 3
    archive_every: int = 1000        # also keep every Nth checkpoint in ckpt/archive/ (0 = off)
    keep_archived: int = 10
    seed: int = 0

    # ------------------------------------------------------------------
    @property
    def steps_per_iteration(self) -> int:
        return self.num_envs * self.unroll

    @property
    def updates_per_iteration(self) -> int:
        """K SGD updates per iteration so that sampled/generated ~= replay_ratio."""
        return max(1, int(round(self.replay_ratio * self.steps_per_iteration / self.batch)))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def validate(self) -> "Config":
        if self.num_envs < 1 or self.unroll < 1:
            raise ValueError("num_envs and unroll must be >= 1")
        if self.num_simulations < 1:
            raise ValueError("num_simulations must be >= 1")
        if not 0 < self.export_games <= self.num_envs:
            raise ValueError("export_games must be in [1, num_envs]")
        if self.steps_per_iteration > self.replay_capacity:
            raise ValueError("replay_capacity must hold at least one segment (num_envs*unroll)")
        if self.min_replay > self.replay_capacity:
            raise ValueError("min_replay must be <= replay_capacity")
        if not 0.0 <= self.resume_replay_fraction <= 1.0:
            raise ValueError("resume_replay_fraction must be in [0, 1]")
        if self.value_support_size < 2 or self.value_support_max <= self.value_support_min:
            raise ValueError("invalid value support")
        if self.stem not in ("s2d", "full"):
            raise ValueError(f"unknown stem {self.stem!r} (use 's2d' or 'full')")
        if self.compute_dtype not in ("bfloat16", "float32", "float16"):
            raise ValueError(f"unsupported compute_dtype {self.compute_dtype!r}")
        return self


FIELD_TYPES = {f.name: f.type for f in dataclasses.fields(Config)}

# Fields whose change makes an existing checkpoint incompatible (or silently reinterprets it:
# the value head's logits only mean something on the atom grid linspace(min, max, size)).
ARCHITECTURE_FIELDS = (
    "stem", "stem_channels", "channels", "num_blocks", "head_channels", "value_hidden",
    "value_support_min", "value_support_max", "value_support_size",
)

# Fields that may change on resume but shift the scale of what the value head has learned.
VALUE_SCALE_FIELDS = ("gamma", "td_lambda", "reward_scale", "death_penalty", "episodic_life")


def _coerce(name: str, raw: Any) -> Any:
    kind = FIELD_TYPES[name]
    if isinstance(raw, str):
        text = raw.strip()
        if kind in ("bool", bool):
            if text.lower() in ("1", "true", "yes", "on"):
                return True
            if text.lower() in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"{name}: cannot parse bool from {raw!r}")
        if kind in ("int", int):
            return int(float(text)) if any(c in text for c in ".eE") else int(text)
        if kind in ("float", float):
            return float(text)
        return text
    if kind in ("int", int):
        return int(raw)
    if kind in ("float", float):
        return float(raw)
    if kind in ("bool", bool):
        return bool(raw)
    return raw


def apply_overrides(cfg: Config, overrides: Mapping[str, Any]) -> Config:
    """Returns a copy of `cfg` with the given (possibly string) values applied."""
    values = {}
    for name, raw in overrides.items():
        if name not in FIELD_TYPES:
            raise KeyError(f"unknown config key {name!r}; valid keys: {sorted(FIELD_TYPES)}")
        values[name] = _coerce(name, raw)
    return dataclasses.replace(cfg, **values)


def parse_set_args(items: Iterable[str]) -> dict[str, str]:
    """Parses ['key=value', ...] as given to `--set`."""
    out: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value
    return out


def from_dict(data: Mapping[str, Any]) -> Config:
    """Builds a Config from a dict (e.g. a run's config.json), ignoring unknown keys."""
    known = {k: v for k, v in data.items() if k in FIELD_TYPES}
    if "num_blocks" in data and "stem" not in data:
        known["stem"] = "full"  # runs created before the `stem` option used the spec stem
    return apply_overrides(Config(), known)


def load_run_config(path: str) -> Config | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return from_dict(json.load(f))
