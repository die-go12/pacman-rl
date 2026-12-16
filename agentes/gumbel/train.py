"""Gumbel AlphaZero trainer for Pac-Man.

    python -m agentes.gumbel.train [--set key=value ...] [--runs-dir DIR] [--new-run]
                              [--max-iterations N] [--seed S] [--env-module MOD]

Each iteration: jitted self-play segment -> replay add -> K fused SGD updates ->
metrics / live segment export / periodic checkpoint. By default the run named in
$RUNS_DIR/LATEST is resumed from its newest checkpoint (params, optimizer and the
self-play actors, so in-flight games continue); a LATEST run that never reached a
checkpoint is restarted in place. --set overrides apply on top of the run's creation-time
config, so removing one reverts it on the next start.

Environment: TRAINER_WATCHDOG_S (default 1800; 0 disables) hard-exits a process whose
status has not advanced for that long, e.g. stuck in a device call; TRAINER_RETRY_BACKOFF_S
(default 30) is the first delay of the exponential backoff applied after a failure.
"""

from __future__ import annotations

import argparse
import dataclasses
import faulthandler
import importlib
import math
import os
import signal
import sys
import time
from typing import Any, Callable

# Unified CPU/GPU memory on the Jetson: never let XLA grab most of RAM up front.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# Record while-loop/conditional bodies (the MCTS loops) into CUDA graphs: measured ~35% less
# per-simulation launch overhead on the Orin. Skipped if the user already chose a value.
COMMAND_BUFFER_FLAGS = ("--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,"
                        "WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1")
if "xla_gpu_enable_command_buffer" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + COMMAND_BUFFER_FLAGS).strip()

import flax.serialization  # noqa: E402
import flax.struct  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from pacman_az import export  # noqa: E402
from agentes.gumbel import replay, selfplay  # noqa: E402
from agentes.gumbel.config import (  # noqa: E402
    ARCHITECTURE_FIELDS, FIELD_TYPES, VALUE_SCALE_FIELDS, Config, apply_overrides, from_dict,
    load_run_config, parse_set_args)
from agentes.gumbel.network import ValueSupport, init_params, make_network, param_count  # noqa: E402
from agentes.gumbel.search import mask_logits  # noqa: E402

DEFAULT_ENV_MODULE = "pacman_az.env"
# 2023-11-14. An earlier wall clock means the RTC lost the time (this board boots at 1970 after
# a power cut) and NTP has not synced yet: never name a run or stamp started_at from it.
MIN_WALL_CLOCK = 1.7e9


# ---------------------------------------------------------------------------
# Learner
# ---------------------------------------------------------------------------
@flax.struct.dataclass
class TrainState:
    params: Any
    opt_state: Any


def make_schedule(cfg: Config) -> Callable[[jax.Array], jax.Array]:
    warmup = max(1, cfg.lr_warmup_steps)

    def schedule(count):
        return cfg.lr * jnp.minimum(1.0, (count + 1.0) / warmup)

    return schedule


def make_optimizer(cfg: Config):
    schedule = make_schedule(cfg)
    decay_mask = lambda params: jax.tree_util.tree_map(lambda x: x.ndim > 1, params)  # noqa: E731
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.adamw(schedule, weight_decay=cfg.weight_decay, mask=decay_mask),
    )
    return tx, schedule


def optimizer_count(opt_state: Any) -> jax.Array:
    """Number of optimizer updates applied so far."""
    is_adam = lambda x: isinstance(x, optax.ScaleByAdamState)  # noqa: E731
    for leaf in jax.tree_util.tree_leaves(opt_state, is_leaf=is_adam):
        if is_adam(leaf):
            return leaf.count
    return jnp.int32(0)


def make_learner(env: Any, apply_fn, support: ValueSupport, cfg: Config, optimizer, schedule):
    """Returns train(ts, buffer, key) -> (ts, metrics) running K fused SGD updates.

    metrics are means over the applied updates plus "skipped_updates", the number of updates
    dropped because their loss or gradient was not finite.
    """

    def loss_fn(params, batch: replay.ReplayItem):
        obs = jax.vmap(env.observe)(batch.state)
        policy_logits, value_logits = apply_fn(params, obs)
        legal = batch.legal
        log_p = jax.nn.log_softmax(mask_logits(policy_logits, legal), axis=-1)
        log_p = jnp.where(legal, log_p, 0.0)
        target = jnp.where(legal, batch.policy, 0.0)
        policy_loss = -jnp.mean(jnp.sum(target * log_p, axis=-1))
        value_probs = support.encode(batch.value)
        value_loss = -jnp.mean(jnp.sum(value_probs * jax.nn.log_softmax(value_logits, axis=-1), axis=-1))
        loss = cfg.policy_loss_weight * policy_loss + cfg.value_loss_weight * value_loss
        prior_entropy = -jnp.mean(jnp.sum(jnp.exp(log_p) * log_p, axis=-1))
        safe_t = jnp.where(target > 0, target, 1.0)
        target_entropy = -jnp.mean(jnp.sum(target * jnp.log(safe_t), axis=-1))
        aux = {"policy_loss": policy_loss, "value_loss": value_loss,
               "policy_entropy": prior_entropy, "target_entropy": target_entropy}
        return loss, aux

    def sgd_step(ts: TrainState, key, buffer):
        batch = replay.sample(buffer, key, cfg.batch)
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(ts.params, batch)
        grad_norm = optax.tree.norm(grads)
        lr = schedule(optimizer_count(ts.opt_state))
        updates, opt_state = optimizer.update(grads, ts.opt_state, ts.params)
        new_ts = TrainState(params=optax.apply_updates(ts.params, updates), opt_state=opt_state)
        # One NaN/inf update would poison params and the Adam moments for good (clipping turns an
        # inf norm into NaN updates): keep the previous state instead. Same opt_state tree, so
        # existing checkpoints still load.
        ok = jnp.isfinite(loss) & jnp.isfinite(grad_norm)
        ts = jax.tree_util.tree_map(lambda new, old: jnp.where(ok, new, old), new_ts, ts)
        aux.update(loss=loss, grad_norm=grad_norm, lr=lr)
        aux = {k: jnp.where(ok, v, jnp.nan) for k, v in aux.items()}
        aux["skipped"] = (~ok).astype(jnp.float32)
        return ts, aux

    def train(ts: TrainState, buffer: replay.ReplayBuffer, key):
        keys = jax.random.split(key, cfg.updates_per_iteration)
        ts, metrics = jax.lax.scan(lambda t, k: sgd_step(t, k, buffer), ts, keys)
        skipped = metrics.pop("skipped")
        out = {k: jnp.nanmean(v) for k, v in metrics.items()}  # NaN only if every update was skipped
        out["skipped_updates"] = jnp.sum(skipped)
        return ts, out

    return train


# ---------------------------------------------------------------------------
# Components shared by the trainer, the benchmark and the tests
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class Components:
    cfg: Config
    env: Any
    net: Any
    support: ValueSupport
    optimizer: Any
    schedule: Callable
    selfplay: Callable   # jit: (params, actor, key) -> (actor, SegmentOutput); donates actor
    add: Callable        # jit: (buffer, items) -> buffer; donates buffer
    train: Callable      # jit: (train_state, buffer, key) -> (train_state, metrics); donates train_state

    def init_params(self, key):
        return init_params(self.net, key, tuple(self.env.OBS_SHAPE))

    def init_train_state(self, params) -> TrainState:
        return TrainState(params=params, opt_state=self.optimizer.init(params))

    def init_actor(self, key) -> selfplay.ActorState:
        return selfplay.init_actor(self.env, key, self.cfg.num_envs)

    def init_buffer(self) -> replay.ReplayBuffer:
        example = replay.ReplayItem(
            state=jax.eval_shape(self.env.reset, jax.random.PRNGKey(0)),
            legal=jnp.zeros((self.env.NUM_ACTIONS,), jnp.bool_),
            policy=jnp.zeros((self.env.NUM_ACTIONS,), jnp.float32),
            value=jnp.float32(0.0),
        )
        return replay.init_buffer(example, self.cfg.replay_capacity)


def build_components(cfg: Config, env: Any) -> Components:
    net = make_network(cfg, env.NUM_ACTIONS, getattr(env, "OBS_SPATIAL_CHANNELS", None))
    support = ValueSupport.from_config(cfg)
    optimizer, schedule = make_optimizer(cfg)
    sp = selfplay.make_selfplay_fn(env, net.apply, support, cfg)
    learner = make_learner(env, net.apply, support, cfg, optimizer, schedule)
    return Components(
        cfg=cfg, env=env, net=net, support=support, optimizer=optimizer, schedule=schedule,
        selfplay=jax.jit(sp, donate_argnums=1),
        add=replay.make_add_fn(),
        train=jax.jit(learner, donate_argnums=0),
    )


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def _checkpoint_tree(ts: TrainState, iteration: int, env_steps: int, best_score: float | None, rng,
                     actor: Any = None, actor_reset_iteration: int = 0) -> dict:
    tree = {
        "params": ts.params,
        "opt_state": ts.opt_state,
        "iteration": np.int64(iteration),
        "env_steps": np.int64(env_steps),
        "best_score": np.float64(-1.0 if best_score is None else best_score),
        "rng": np.asarray(jax.device_get(rng), np.uint32),
    }
    if actor is not None:  # optional: older checkpoints lack it (see restore_actor)
        tree["actor"] = actor
        tree["actor_reset_iteration"] = np.int64(actor_reset_iteration)
    return tree


def checkpoint_bytes(ts: TrainState, iteration: int, env_steps: int, best_score: float | None, rng,
                     actor: Any = None, actor_reset_iteration: int = 0) -> bytes:
    tree = _checkpoint_tree(ts, iteration, env_steps, best_score, rng, actor, actor_reset_iteration)
    return flax.serialization.to_bytes(jax.device_get(tree))


def restore_checkpoint(template: TrainState, data: bytes) -> tuple[TrainState, int, int, float | None, jax.Array]:
    """Learner state of a checkpoint. Extra entries (the self-play actors) are ignored."""
    target = jax.device_get(_checkpoint_tree(template, 0, 0, None, jax.random.PRNGKey(0)))
    restored = flax.serialization.from_bytes(target, data)
    params = jax.tree_util.tree_map(jnp.asarray, restored["params"])
    opt_state = jax.tree_util.tree_map(jnp.asarray, restored["opt_state"])
    best = float(restored["best_score"])
    return (TrainState(params=params, opt_state=opt_state), int(restored["iteration"]),
            int(restored["env_steps"]), None if best < 0 else best,
            jnp.asarray(restored["rng"], jnp.uint32))


def restore_actor(actor_template: Any, data: bytes,
                  upgrade_env_state: Callable[[dict], dict] | None = None) -> tuple[Any, int | None] | None:
    """(self-play actors, actor_reset_iteration) saved in a checkpoint, or None when it has none
    (checkpoint older than actor checkpointing) or they do not match `actor_template` leaf for
    leaf in shape and dtype (e.g. num_envs or the env state layout changed).

    `actor_template` may hold arrays or ShapeDtypeStructs (jax.eval_shape output).
    `upgrade_env_state` (the env's optional ``upgrade_state_dict``) first brings a saved env
    state from an older env version up to date, e.g. by filling a field added since.
    """
    try:
        raw = flax.serialization.msgpack_restore(data)
        saved = raw.get("actor") if isinstance(raw, dict) else None
        if not isinstance(saved, dict):
            return None
        if upgrade_env_state is not None and isinstance(saved.get("env_state"), dict):
            saved = {**saved, "env_state": upgrade_env_state(saved["env_state"])}
        restored = flax.serialization.from_state_dict(actor_template, saved)
    except Exception:  # noqa: BLE001 - any mismatch just means "start fresh actors"
        return None
    want, treedef = jax.tree_util.tree_flatten(actor_template)
    if jax.tree_util.tree_structure(restored) != treedef:
        return None
    got = jax.tree_util.tree_leaves(restored)
    for g, w in zip(got, want):
        if not (isinstance(g, np.ndarray) and g.shape == tuple(w.shape) and g.dtype == np.dtype(w.dtype)):
            return None
    reset_it = raw.get("actor_reset_iteration")
    return (jax.tree_util.tree_map(jnp.asarray, restored),
            int(reset_it) if isinstance(reset_it, (int, np.integer, np.ndarray)) else None)


def all_finite(tree: Any) -> bool:
    """True if every non-integer leaf of `tree` (host or device) is finite."""
    for x in jax.tree_util.tree_leaves(jax.device_get(tree)):
        a = np.asarray(x)
        if a.dtype.kind not in "biu" and not np.isfinite(a.astype(np.float64)).all():
            return False
    return True


def _has_typed_keys(tree: Any) -> bool:
    return any(jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)
               for x in jax.tree_util.tree_leaves(tree) if hasattr(x, "dtype"))


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
def configure_compilation_cache(runs_dir: str) -> str:
    path = os.environ.get("JAX_COMPILATION_CACHE_DIR") or os.path.join(runs_dir, ".jax_cache")
    os.makedirs(path, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    return path


def release_host_memory() -> None:
    """Return freed heap pages to the OS after XLA compilation (glibc keeps them otherwise).

    On the Jetson CPU and GPU share RAM, so the ~0.5 GB of compiler scratch matters.
    """
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def maze_layout(env: Any) -> list[str] | None:
    layout = getattr(env, "LAYOUT", None)
    if layout is None:
        try:
            from pacman_az import maze  # numpy-only module owned by the env role
            layout = getattr(maze, "LAYOUT", None)
        except ImportError:
            layout = None
    return [str(row) for row in layout] if layout is not None else None


def device_description() -> str:
    d = jax.devices()[0]
    return f"{d.platform}:{d.id} ({d.device_kind})"


def _fmt(x: float | None, spec: str = ".3f") -> str:
    return "-" if x is None else format(x, spec)


class Trainer:
    def __init__(self, runs_dir: str, env: Any, *, overrides: dict | None = None,
                 set_args: list[str] | None = None, new_run: bool = False, seed: int | None = None,
                 max_iterations: int = 0, use_compilation_cache: bool = True,
                 log: Callable[[str], None] | None = None, watchdog_s: float = 0.0,
                 retry_backoff_s: float = 0.0, retry_backoff_max_s: float = 1800.0,
                 clock_wait_s: float = 300.0, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time):
        self.runs_dir = os.path.abspath(runs_dir)
        self.env = env
        self.set_args = list(set_args or [])  # raw `--set key=value` items, parsed in setup()
        self.overrides = dict(overrides or {})
        if seed is not None:
            self.overrides["seed"] = seed
        self.new_run = new_run
        self.max_iterations = int(max_iterations)
        self.use_compilation_cache = use_compilation_cache
        self.log = log or (lambda msg: print(msg, flush=True))
        self.watchdog_s = float(watchdog_s)
        self.retry_backoff_s = float(retry_backoff_s)
        self.retry_backoff_max_s = float(retry_backoff_max_s)
        self.clock_wait_s = float(clock_wait_s)
        self._sleep = sleep
        self._clock = clock  # wall clock, only for run names / started_at
        self.stop_requested = False
        self.stop_reason = ""
        self.iteration = 0
        self.env_steps = 0
        self.best_score: float | None = None
        self.last_ckpt_iteration = 0
        self.wall_offset = 0.0
        self.iterations_run = 0
        self.session_start = time.monotonic()  # durations never use the (steppable) wall clock
        self.run_dir: str | None = None
        self.base_config: Config | None = None
        self.saved_config: Config | None = None
        self.actor: Any = None
        self.actor_reset_iteration = 0  # iteration at which every actor last started a new game
        self.censor_iterations = 0
        self.train_after = 0
        self.retry_note = ""

    # -- setup --------------------------------------------------------------
    def _wall_clock(self) -> float:
        """time.time(), after a bounded wait for a plausible clock (see MIN_WALL_CLOCK)."""
        now = self._clock()
        if now >= MIN_WALL_CLOCK or self.clock_wait_s <= 0:
            return now
        self.log(f"system clock reads {time.strftime('%Y-%m-%d %H:%M', time.localtime(now))}: "
                 f"waiting up to {self.clock_wait_s:.0f}s for NTP before naming the run")
        waited = 0.0
        while waited < self.clock_wait_s and not self.stop_requested:
            self._sleep(1.0)
            waited += 1.0
            now = self._clock()
            if now >= MIN_WALL_CLOCK:
                break
        return now

    def _select_run(self) -> tuple[str, Config, bool, float]:
        """(run name, config, resuming, started_at).

        Resuming LATEST: config = the run's creation-time base config + the CURRENT overrides,
        so an override removed from TRAIN_ARGS reverts. Architecture fields are pinned by the
        checkpoint; an override that changes one is an error. A LATEST run without any
        checkpoint (it died early) is restarted in place under the same name.
        """
        self.saved_config = None
        latest = export.read_latest(self.runs_dir)
        if not self.new_run and latest:
            run_dir = os.path.join(self.runs_dir, latest)
            cfg_path = os.path.join(run_dir, "config.json")
            has_ckpt = export.latest_checkpoint(run_dir) is not None
            saved = load_run_config(cfg_path) if has_ckpt else None
            meta = export.read_json(cfg_path)
            meta = meta if isinstance(meta, dict) else {}
            if saved is not None:
                base_doc = meta.get("base_config")
                # Runs created before base_config was recorded: their effective config is the base.
                base = from_dict(base_doc) if isinstance(base_doc, dict) else saved
                base = dataclasses.replace(base, **{k: getattr(saved, k) for k in ARCHITECTURE_FIELDS})
                cfg = apply_overrides(base, self.overrides)
                changed = [k for k in ARCHITECTURE_FIELDS if getattr(cfg, k) != getattr(saved, k)]
                if changed:
                    raise ValueError(f"cannot resume run {latest} with changed architecture {changed}; "
                                     "use --new-run")
                self.base_config, self.saved_config = base, saved
                started = meta.get("started_at")
                return latest, cfg, True, float(started) if isinstance(started, (int, float)) else self._clock()
            if os.path.isdir(run_dir) and not has_ckpt:
                started = meta.get("started_at")
                if not (isinstance(started, (int, float)) and started >= MIN_WALL_CLOCK):
                    started = self._wall_clock()
                self.base_config = Config()
                return latest, apply_overrides(self.base_config, self.overrides), False, float(started)
        now = self._wall_clock()
        name = export.new_run_name(now)
        while os.path.exists(os.path.join(self.runs_dir, name)):
            self._sleep(1.0)
            now = self._clock()
            name = export.new_run_name(now)
        self.base_config = Config()
        return name, apply_overrides(self.base_config, self.overrides), False, now

    def _log_config_changes(self) -> None:
        if self.overrides:
            self.log("overrides: " + " ".join(f"{k}={v}" for k, v in sorted(self.overrides.items())))
        if self.saved_config is None:
            return
        diffs = []
        for k in FIELD_TYPES:
            old, new = getattr(self.saved_config, k), getattr(self.cfg, k)
            if old != new:
                note = " (shifts the learned value scale)" if k in VALUE_SCALE_FIELDS else ""
                diffs.append(f"{k}: {old!r} -> {new!r}{note}")
        if diffs:
            self.log("config changed since the last start: " + "; ".join(diffs))

    def setup(self) -> None:
        os.makedirs(self.runs_dir, exist_ok=True)
        # Parsed here, not in main(), so a malformed --set is reported in status.json too.
        self.overrides = {**parse_set_args(self.set_args), **self.overrides}
        self.set_args = []
        if self.use_compilation_cache:
            configure_compilation_cache(self.runs_dir)
        self.run_name, cfg, resuming, self.started_at = self._select_run()
        self.cfg = cfg.validate()
        self.run_dir = os.path.join(self.runs_dir, self.run_name)
        restarted = not resuming and os.path.isdir(self.run_dir)
        export.ensure_run_dirs(self.run_dir)
        export.write_latest(self.runs_dir, self.run_name)
        failures = export.read_failures(self.run_dir)
        if failures["count"]:
            self.retry_note = f" — reintento tras fallo #{failures['count']}: {failures['last_error'][:200]}"
        self.status("starting", "Inicializando" + self.retry_note)

        c = self.c = build_components(self.cfg, self.env)
        key = jax.random.PRNGKey(self.cfg.seed)
        k_params, self.rng = jax.random.split(key)
        self.ts = c.init_train_state(c.init_params(k_params))
        ckpt_data = None
        if resuming:
            it, path = export.latest_checkpoint(self.run_dir)
            with open(path, "rb") as f:
                ckpt_data = f.read()
            (self.ts, self.iteration, self.env_steps, self.best_score,
             self.rng) = restore_checkpoint(self.ts, ckpt_data)
            self.last_ckpt_iteration = self.iteration
            if failures["count"]:
                # Retrying after a failure: do not replay exactly the same random stream.
                self.rng = jax.random.fold_in(self.rng, failures["count"])
            last = export.truncate_metrics(self.run_dir, self.iteration)
            export.remove_newer(os.path.join(self.run_dir, "live"), export.SEGMENT_RE, self.iteration)
            if last and isinstance(last.get("wall_time"), (int, float)):
                self.wall_offset = float(last["wall_time"])
            self.log(f"resuming run {self.run_name} from iteration {self.iteration} "
                     f"({self.env_steps:,} env steps, {os.path.basename(path)})")
        elif restarted:
            # LATEST died before its first checkpoint: start it over under the same name (instead
            # of minting a new run on every restart) and drop what the aborted attempt exported.
            export.truncate_metrics(self.run_dir, 0)
            export.remove_newer(os.path.join(self.run_dir, "live"), export.SEGMENT_RE, 0)
            self.log(f"restarting run {self.run_name} from scratch (it had no checkpoint yet)")
        else:
            self.log(f"new run {self.run_name}")
        self._log_config_changes()

        export.write_config(
            self.run_dir, self.cfg.to_dict(), started_at=self.started_at,
            device=device_description(), maze=maze_layout(self.env),
            extra={"run_name": self.run_name, "obs_shape": list(self.env.OBS_SHAPE),
                   "num_actions": int(self.env.NUM_ACTIONS), "num_params": param_count(self.ts.params),
                   "env_module": getattr(self.env, "__name__", str(self.env)),
                   "max_steps": getattr(self.env, "MAX_STEPS", None),
                   "updates_per_iteration": self.cfg.updates_per_iteration,
                   # What a resume rebuilds the config from (with the overrides of that start).
                   "base_config": self.base_config.to_dict(),
                   "overrides": dict(self.overrides)},
        )

        actor_key = jax.random.fold_in(self.rng, self.iteration)
        restored = None
        if ckpt_data is not None:
            restored = restore_actor(jax.eval_shape(c.init_actor, actor_key), ckpt_data,
                                     getattr(self.env, "upgrade_state_dict", None))
            del ckpt_data
        if restored is not None:
            self.actor, reset_it = restored
            self.actor_reset_iteration = self.iteration if reset_it is None else reset_it
            self.log(f"restored {self.cfg.num_envs} self-play actors: games continue where they stopped")
        else:
            if resuming:
                self.log("checkpoint has no matching self-play actors (older format or num_envs changed): "
                         f"all {self.cfg.num_envs} envs start new games")
            self.actor = c.init_actor(actor_key)
            self.actor_reset_iteration = self.iteration
        max_steps = getattr(self.env, "MAX_STEPS", None)
        self.censor_iterations = int(math.ceil(max_steps / self.cfg.unroll)) if max_steps else 0
        self.buffer = c.init_buffer()
        self.buffer_size = 0
        self.train_after = self.cfg.min_replay
        if resuming:  # the replay buffer is not checkpointed: refill part of it before training
            self.train_after = min(self.cfg.replay_capacity, max(
                self.cfg.min_replay, int(math.ceil(self.cfg.resume_replay_fraction * self.cfg.replay_capacity))))
        per_item = replay.buffer_nbytes(self.buffer) / self.cfg.replay_capacity
        self.log(f"device {device_description()} | params {param_count(self.ts.params):,} | "
                 f"obs {tuple(self.env.OBS_SHAPE)} | replay buffer {self.cfg.replay_capacity:,} x "
                 f"{per_item:,.0f} B = {replay.buffer_nbytes(self.buffer) / 2**20:.1f} MiB | "
                 f"K={self.cfg.updates_per_iteration} updates/iter | training from "
                 f"{self.train_after:,} buffered steps")
        self._compile()
        self.session_start = time.monotonic()

    def _compile(self) -> None:
        self.status("compiling", "Compilando (XLA)" + self.retry_note)
        t0 = time.monotonic()
        key = jax.random.PRNGKey(0)
        lowered = self.c.selfplay.lower(self.ts.params, self.actor, key)
        self.selfplay_fn = lowered.compile()
        _, seg_shape = lowered.out_info
        self.add_fn = self.c.add.lower(self.buffer, seg_shape.items).compile()
        self.train_fn = self.c.train.lower(self.ts, self.buffer, key).compile()
        release_host_memory()
        self.log(f"compiled self-play/replay/train in {time.monotonic() - t0:.1f}s")

    # -- helpers ------------------------------------------------------------
    def status(self, phase: str, message: str = "") -> None:
        export.write_status(self.run_dir, phase, self.iteration, self.env_steps, message)
        self._arm_watchdog(phase)

    def _arm_watchdog(self, phase: str) -> None:
        """Re-arms a hard exit for when the next status update does not come in time.

        A call blocked forever in the runtime (e.g. a wedged GPU in device_get) never returns
        to Python, so neither the signal handler nor Docker (which ignores "unhealthy") can
        recover it. faulthandler's timer runs in C without the GIL: it dumps every thread's
        traceback to stderr and exits, and the restart policy resumes from the last checkpoint.
        """
        if self.watchdog_s <= 0:
            return
        try:
            if phase in ("stopped", "error"):
                faulthandler.cancel_dump_traceback_later()
            else:
                scale = 2.0 if phase in ("starting", "compiling") else 1.0
                faulthandler.dump_traceback_later(self.watchdog_s * scale, exit=True,
                                                  file=getattr(sys, "__stderr__", None) or sys.stderr)
        except (ValueError, OSError, AttributeError, RuntimeError) as e:
            self.log(f"watchdog disabled: {type(e).__name__}: {e}")
            self.watchdog_s = 0.0

    def _disarm_watchdog(self) -> None:
        if self.watchdog_s > 0:
            faulthandler.cancel_dump_traceback_later()

    def request_stop(self, reason: str = "signal") -> None:
        self.stop_requested = True
        self.stop_reason = reason

    def checkpoint(self) -> None:
        self.status("checkpointing", f"Guardando checkpoint (iteración {self.iteration})")
        actor = self.actor if self.actor is not None and not _has_typed_keys(self.actor) else None
        tree = jax.device_get(_checkpoint_tree(self.ts, self.iteration, self.env_steps, self.best_score,
                                               self.rng, actor, self.actor_reset_iteration))
        # Never rotate the good checkpoints out (keep_ckpts spans minutes) for a poisoned one.
        if not (all_finite(tree["params"]) and all_finite(tree["opt_state"])):
            raise FloatingPointError(f"refusing to checkpoint non-finite parameters at iteration "
                                     f"{self.iteration}; the last good checkpoint is "
                                     f"{self.last_ckpt_iteration}")
        path = export.save_checkpoint(self.run_dir, self.iteration, flax.serialization.to_bytes(tree),
                                      self.cfg.keep_ckpts)
        if self.cfg.archive_every > 0 and self.iteration % self.cfg.archive_every == 0:
            export.archive_checkpoint(self.run_dir, path, self.cfg.keep_archived)
        self.last_ckpt_iteration = self.iteration
        export.clear_failures(self.run_dir)  # real progress: reset the crash-loop backoff

    # -- main loop ----------------------------------------------------------
    def run(self) -> None:
        while not self.stop_requested:
            if self.max_iterations and self.iterations_run >= self.max_iterations:
                break
            self.run_iteration()
        self.finish()

    def run_iteration(self) -> bool:
        cfg = self.cfg
        it = self.iteration + 1
        t0 = time.monotonic()
        self.status("selfplay", f"Autojuego (iteración {it})")
        rng, k_selfplay, k_train = jax.random.split(self.rng, 3)
        self.actor, seg = self.selfplay_fn(self.ts.params, self.actor, k_selfplay)
        stats, root_value_mean = jax.device_get((seg.stats, seg.root_value_mean))
        t1 = time.monotonic()
        if self.stop_requested:
            # The actors already moved on (the old ones were donated): complete the iteration
            # (~1-2 s) so the checkpointed actors, metrics and env_steps stay consistent.
            self.log(f"stop requested: finishing iteration {it}")

        self.rng = rng
        self.buffer = self.add_fn(self.buffer, seg.items)
        self.buffer_size = min(cfg.replay_capacity, self.buffer_size + cfg.steps_per_iteration)
        self.env_steps += cfg.steps_per_iteration
        self.iteration = it

        train_metrics = None
        skipped = None
        if self.buffer_size >= self.train_after:
            self.status("training", f"Entrenando (iteración {it})")
            self.ts, metrics = self.train_fn(self.ts, self.buffer, k_train)
            train_metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
            skipped = int(round(train_metrics.pop("skipped_updates")))
            if skipped >= cfg.updates_per_iteration:
                raise FloatingPointError(
                    f"all {skipped} SGD updates of iteration {it} had a non-finite loss or gradient; "
                    f"restarting from checkpoint {self.last_ckpt_iteration}")
            if skipped:
                self.log(f"warning: skipped {skipped}/{cfg.updates_per_iteration} SGD updates with a "
                         "non-finite loss or gradient")
        t2 = time.monotonic()

        ep = export.episode_summary({k: getattr(stats, k) for k in
                                     ("count", "score_sum", "score_max", "length_sum", "level_sum", "ghosts_sum")})
        if ep["ep_score_max"] is not None:
            self.best_score = max(self.best_score or 0.0, ep["ep_score_max"])

        frames = jax.device_get(seg.frames)
        segment = export.build_segment(frames, iteration=it, env_steps=self.env_steps)
        export.write_segment(self.run_dir, it, segment, keep=cfg.keep_segments)

        now = time.monotonic()
        selfplay_s, train_s = t1 - t0, t2 - t1
        tm = train_metrics or {}
        record = {
            "iteration": it,
            "env_steps": self.env_steps,
            "wall_time": self.wall_offset + (now - self.session_start),
            "timestamp": time.time(),
            "iter_seconds": now - t0,
            "selfplay_seconds": selfplay_s,
            "train_seconds": train_s,
            "selfplay_sps": cfg.steps_per_iteration / max(selfplay_s, 1e-9),
            "loss": export.clean_float(tm.get("loss")),
            "policy_loss": export.clean_float(tm.get("policy_loss")),
            "value_loss": export.clean_float(tm.get("value_loss")),
            "policy_entropy": export.clean_float(tm.get("policy_entropy")),
            "target_entropy": export.clean_float(tm.get("target_entropy")),
            "grad_norm": export.clean_float(tm.get("grad_norm")),
            "lr": export.clean_float(tm.get("lr")),
            "buffer_size": self.buffer_size,
            "root_value_mean": export.clean_float(root_value_mean),
            **ep,
            "best_score": self.best_score,
            "skipped_updates": skipped,
            "ep_censored": (it - self.actor_reset_iteration) < self.censor_iterations,
        }
        export.append_metrics(self.run_dir, record)
        self.iterations_run += 1
        self.log(self._log_line(record))

        if cfg.checkpoint_every > 0 and it % cfg.checkpoint_every == 0:
            self.checkpoint()
        return True

    def _log_line(self, r: dict) -> str:
        parts = [f"it {r['iteration']}", f"steps {r['env_steps']:,}",
                 f"sp {r['selfplay_seconds']:.2f}s {r['selfplay_sps']:,.0f}/s"]
        if r["skipped_updates"] is None:  # no training this iteration
            parts.append(f"filling buffer {r['buffer_size']:,}/{self.train_after:,}")
        elif r["loss"] is None:
            parts.append(f"tr {r['train_seconds']:.2f}s loss non-finite")
        else:
            parts.append(f"tr {r['train_seconds']:.2f}s loss {r['loss']:.3f} "
                         f"(pi {_fmt(r['policy_loss'])} v {_fmt(r['value_loss'])}) "
                         f"ent {_fmt(r['policy_entropy'], '.2f')}/{_fmt(r['target_entropy'], '.2f')} "
                         f"|g| {_fmt(r['grad_norm'], '.2f')}")
            if r["skipped_updates"]:
                parts.append(f"skipped {r['skipped_updates']} updates")
        if r["episodes"]:
            parts.append(f"ep {r['episodes']} score {r['ep_score_mean']:.0f}/{r['ep_score_max']:.0f} "
                         f"len {r['ep_len_mean']:.0f} lvl {r['ep_level_mean']:.2f}"
                         + (" (censored)" if r["ep_censored"] else ""))
        parts.append(f"best {_fmt(r['best_score'], '.0f')} v {_fmt(r['root_value_mean'], '.2f')}")
        return " | ".join(parts)

    def finish(self) -> None:
        if self.iteration > self.last_ckpt_iteration:
            self.checkpoint()
        why = "señal de parada" if self.stop_requested else "límite de iteraciones"
        if self.last_ckpt_iteration > 0:
            msg = f"Detenido ({why}); checkpoint en iteración {self.last_ckpt_iteration}"
        else:
            msg = f"Detenido ({why}) antes del primer checkpoint"
        self.status("stopped", msg)
        self.log(f"stopped ({self.stop_reason or 'max iterations'}) at iteration {self.iteration}; "
                 f"checkpoint {self.last_ckpt_iteration}")

    def _status_target(self) -> str | None:
        """Where to report: this run, or (failure before the run was chosen) the LATEST run."""
        if self.run_dir:
            return self.run_dir
        latest = export.read_latest(self.runs_dir)
        candidate = os.path.join(self.runs_dir, latest) if latest else None
        return candidate if candidate and os.path.isdir(candidate) else None

    def _report_failure(self, e: BaseException) -> None:
        """Records the failure (status "error" + failures.json), then backs off exponentially
        (30 s, 60 s, ... up to 30 min) before the process exits: Docker restarts a container
        that lived over 10 s after only 100 ms, so a deterministic failure would loop at full
        speed and overwrite the error status within seconds."""
        target = self._status_target()
        if target is None:
            return
        error = f"{type(e).__name__}: {e}"
        try:
            prev = export.read_json(os.path.join(target, "status.json"))
            prev = prev if isinstance(prev, dict) else {}
            it = self.iteration if self.run_dir else int(prev.get("iteration", 0) or 0)
            steps = self.env_steps if self.run_dir else int(prev.get("env_steps", 0) or 0)
            n = export.record_failure(target, error)
            delay = 0.0
            if not self.stop_requested and self.retry_backoff_s > 0:
                delay = min(self.retry_backoff_s * 2.0 ** min(n - 1, 20), self.retry_backoff_max_s)
            note = f" — reintento en {delay:.0f} s (fallo #{n})" if delay > 0 else f" (fallo #{n})"
            export.write_status(target, "error", it, steps, error[:1000] + note)
        except (OSError, ValueError, TypeError):
            return
        if delay > 0:
            self.log(f"failure #{n}: {error[:300]}; exiting in {delay:.0f}s")
            remaining = delay
            while remaining > 0 and not self.stop_requested:
                step = min(1.0, remaining)
                self._sleep(step)
                remaining -= step

    def train(self) -> None:
        """setup() + run(); the status always reflects how the process ended."""
        try:
            self.setup()
            self.run()
        except (KeyboardInterrupt, SystemExit):
            self._disarm_watchdog()
            if self.run_dir:
                try:
                    export.write_status(self.run_dir, "stopped", self.iteration, self.env_steps,
                                        "Detenido (interrumpido); último checkpoint en iteración "
                                        f"{self.last_ckpt_iteration}")
                except (OSError, ValueError):
                    pass
            raise
        except BaseException as e:  # noqa: BLE001 - status must reflect any failure
            self._disarm_watchdog()
            self._report_failure(e)
            raise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m agentes.gumbel.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="config override (repeatable), e.g. --set num_envs=128")
    p.add_argument("--runs-dir", default=os.environ.get("RUNS_DIR", "./runs"))
    p.add_argument("--new-run", action="store_true", help="start a new run instead of resuming LATEST")
    p.add_argument("--max-iterations", type=int, default=0,
                   help="stop after this many iterations in this process (0 = forever)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--env-module", default=DEFAULT_ENV_MODULE,
                   help="module implementing the env API (default pacman_az.env)")
    p.add_argument("--no-compilation-cache", action="store_true")
    return p.parse_args(argv)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def main(argv=None, env_module: Any = None) -> int:
    args = parse_args(argv)
    env = env_module if env_module is not None else importlib.import_module(args.env_module)
    trainer = Trainer(args.runs_dir, env, set_args=args.set, new_run=args.new_run,
                      seed=args.seed, max_iterations=args.max_iterations,
                      use_compilation_cache=not args.no_compilation_cache,
                      watchdog_s=_env_float("TRAINER_WATCHDOG_S", 1800.0),
                      retry_backoff_s=_env_float("TRAINER_RETRY_BACKOFF_S", 30.0))

    def handle(signum, _frame):
        if trainer.stop_requested:
            raise KeyboardInterrupt(f"second signal {signum}")
        trainer.request_stop(signal.Signals(signum).name)
        try:
            print(f"{signal.Signals(signum).name} received: finishing iteration and checkpointing",
                  flush=True)
        except OSError:  # stdout may already be gone
            pass

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            previous[sig] = signal.signal(sig, handle)
        except ValueError:  # not in the main thread (e.g. some test runners)
            pass
    try:
        trainer.train()
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
    return 0


if __name__ == "__main__":
    sys.exit(main())
