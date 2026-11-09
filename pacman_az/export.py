"""Runtime file protocol: everything the trainer writes under $RUNS_DIR for the dashboard.

All JSON/NPZ/checkpoint writes are atomic (`<name>.tmp` + os.replace); metrics.jsonl is
append + flush + fsync. Only numpy/stdlib here (no jax) so it is cheap to import anywhere.
"""

from __future__ import annotations

import glob
import io
import json
import math
import os
import re
import time
from typing import Any, Mapping

import numpy as np

# "stopped": clean shutdown (signal / iteration limit) after the final checkpoint.
PHASES = ("starting", "compiling", "selfplay", "training", "checkpointing", "stopped", "error")

METRIC_KEYS = (
    "iteration", "env_steps", "wall_time", "timestamp", "iter_seconds", "selfplay_seconds",
    "train_seconds", "selfplay_sps", "loss", "policy_loss", "value_loss", "policy_entropy",
    "target_entropy", "grad_norm", "lr", "buffer_size", "root_value_mean", "episodes",
    "ep_score_mean", "ep_score_max", "ep_len_mean", "ep_level_mean", "ep_ghosts_mean",
    "best_score",
    # Appended later (older rows lack them; readers must treat them as optional):
    "skipped_updates",  # SGD updates skipped for a non-finite loss/gradient (null: no training)
    "ep_censored",      # true while every actor restarted recently, so only short episodes
                        # can have finished (ep_* biased low: fresh run / resume without actors)
)

# name -> (dtype, trailing shape after [G, T]); None = any trailing shape.
SEGMENT_FIELDS: dict[str, tuple[Any, tuple[int, ...] | None]] = {
    "pellets": (np.uint8, None),            # [G, T, 31, 28]
    "pacman": (np.int16, (2,)),
    "pacman_dir": (np.int8, ()),
    "ghosts": (np.int16, (4, 2)),
    "ghost_dir": (np.int8, (4,)),
    "ghost_state": (np.int8, (4,)),
    "frightened_timer": (np.int16, ()),
    "score": (np.int32, ()),
    "lives": (np.int8, ()),
    "level": (np.int16, ()),
    "step": (np.int32, ()),
    "action": (np.int8, ()),
    "policy": (np.float16, (4,)),
    "prior": (np.float16, (4,)),
    "value": (np.float32, ()),
    "reward": (np.float32, ()),
    "done": (np.bool_, ()),
    "legal": (np.bool_, (4,)),
    "truncated": (np.bool_, ()),            # done at t was a safety cut, not a game over (env info.truncated)
    "stalled": (np.bool_, ()),              # ... and that cut was STALL_STEPS without eating (env info.stalled)
}
# Added after the first protocol version: build_segment omits them when the frames lack them,
# and readers must treat them as optional (older segments do not have them).
OPTIONAL_SEGMENT_FIELDS = frozenset({"truncated", "stalled"})
RENDER_FIELD_NAMES = (
    "pellets", "pacman", "pacman_dir", "ghosts", "ghost_dir", "ghost_state",
    "frightened_timer", "score", "lives", "level", "step",
)

SEGMENT_RE = re.compile(r"^seg_(\d{8})\.npz$")
CKPT_RE = re.compile(r"^ckpt_(\d{8})\.msgpack$")


# ---------------------------------------------------------------------------
# Atomic primitives
# ---------------------------------------------------------------------------
def atomic_write_bytes(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: str, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)}")


def atomic_write_json(path: str, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default))


def read_json(path: str) -> Any | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def clean_float(x: Any) -> float | None:
    """float or None (for None/NaN/inf), JSON-safe."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------------------
# Run directory layout
# ---------------------------------------------------------------------------
def new_run_name(now: float | None = None) -> str:
    return time.strftime("az-%Y%m%d-%H%M%S", time.localtime(now))


def read_latest(runs_dir: str) -> str | None:
    try:
        with open(os.path.join(runs_dir, "LATEST"), "r", encoding="utf-8") as f:
            name = f.read().strip()
    except OSError:
        return None
    return name or None


def write_latest(runs_dir: str, run_name: str) -> None:
    atomic_write_text(os.path.join(runs_dir, "LATEST"), run_name + "\n")


def ensure_run_dirs(run_dir: str) -> None:
    for sub in ("", "live", "ckpt"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)


def write_config(run_dir: str, config: Mapping[str, Any], *, started_at: float, device: str,
                 maze: list[str] | None, extra: Mapping[str, Any] | None = None) -> None:
    doc = dict(config)
    doc.update(extra or {})
    doc.update(started_at=float(started_at), device=str(device), maze=list(maze) if maze else None)
    atomic_write_json(os.path.join(run_dir, "config.json"), doc)


def write_status(run_dir: str, phase: str, iteration: int, env_steps: int, message: str = "") -> None:
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}")
    atomic_write_json(os.path.join(run_dir, "status.json"), {
        "phase": phase,
        "iteration": int(iteration),
        "env_steps": int(env_steps),
        "message": str(message),
        "updated_at": time.time(),
    })


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics_path(run_dir: str) -> str:
    return os.path.join(run_dir, "metrics.jsonl")


def append_metrics(run_dir: str, record: Mapping[str, Any]) -> None:
    missing = [k for k in METRIC_KEYS if k not in record]
    extra = [k for k in record if k not in METRIC_KEYS]
    if missing or extra:
        raise KeyError(f"metrics record mismatch: missing={missing} extra={extra}")
    row = {k: record[k] for k in METRIC_KEYS}
    line = json.dumps(row, default=_json_default, allow_nan=False)
    with open(metrics_path(run_dir), "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        # Durable before the checkpoint that covers it: a row lost to a power cut after a
        # checkpoint would never be regenerated (resume continues after that checkpoint).
        os.fsync(f.fileno())


def read_metrics(run_dir: str) -> list[dict]:
    rows = []
    try:
        with open(metrics_path(run_dir), "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue  # partial/corrupt line
    except OSError:
        pass
    return rows


# Rows always start with the iteration (METRIC_KEYS[0]), so it can be read without parsing.
_METRIC_ROW_RE = re.compile(rb'^\{"iteration":\s*(-?\d+)\s*[,}]')


def _kept_metric_line(line: bytes, max_iteration: int) -> bool:
    """A complete row (newline-terminated, closed object) at or before `max_iteration`."""
    m = _METRIC_ROW_RE.match(line)
    return (m is not None and int(m.group(1)) <= max_iteration and line.endswith(b"\n")
            and line.rstrip().endswith(b"}"))


def truncate_metrics(run_dir: str, max_iteration: int) -> dict | None:
    """Drops rows newer than the resumed checkpoint (they will be regenerated) and partial or
    corrupt lines. Streams the file (O(1) memory however long the run); rewrites it atomically
    only if something was dropped. Returns the last kept row, or None.
    """
    path = metrics_path(run_dir)
    last: bytes | None = None
    dirty = False
    try:
        with open(path, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                if _kept_metric_line(line, max_iteration):
                    last = line
                else:
                    dirty = True
    except OSError:
        return None
    if dirty:
        tmp = path + ".tmp"
        with open(path, "rb") as src, open(tmp, "wb") as dst:
            for line in src:
                if line.strip() and _kept_metric_line(line, max_iteration):
                    dst.write(line)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, path)
    if last is None:
        return None
    try:
        row = json.loads(last)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


# ---------------------------------------------------------------------------
# Live segments
# ---------------------------------------------------------------------------
def segment_path(run_dir: str, iteration: int) -> str:
    return os.path.join(run_dir, "live", f"seg_{iteration:08d}.npz")


def build_segment(frames: Mapping[str, np.ndarray], *, iteration: int, env_steps: int,
                  timestamp: float | None = None) -> dict[str, np.ndarray]:
    """Casts/validates host frames ([G, T, ...] each) to the exact protocol dtypes/shapes."""
    out: dict[str, np.ndarray] = {}
    lead: tuple[int, int] | None = None
    for name, (dtype, trailing) in SEGMENT_FIELDS.items():
        if name not in frames:
            if name in OPTIONAL_SEGMENT_FIELDS:
                continue
            raise KeyError(f"segment field {name!r} missing (render_fields must provide it)")
        arr = np.asarray(frames[name])
        if arr.ndim < 2:
            raise ValueError(f"segment field {name!r} must be [G, T, ...], got {arr.shape}")
        if lead is None:
            lead = arr.shape[:2]
        if arr.shape[:2] != lead:
            raise ValueError(f"segment field {name!r} has leading shape {arr.shape[:2]}, expected {lead}")
        if trailing is not None and arr.shape[2:] != trailing:
            raise ValueError(f"segment field {name!r} has shape {arr.shape}, expected [G, T, *{trailing}]")
        if name == "pellets" and arr.ndim != 4:
            raise ValueError(f"pellets must be [G, T, H, W], got {arr.shape}")
        out[name] = arr.astype(dtype)
    out["iteration"] = np.int64(iteration)
    out["env_steps"] = np.int64(env_steps)
    out["timestamp"] = np.float64(time.time() if timestamp is None else timestamp)
    return out


def write_segment(run_dir: str, iteration: int, segment: Mapping[str, np.ndarray], keep: int = 12) -> str:
    path = segment_path(run_dir, iteration)
    buf = io.BytesIO()
    np.savez_compressed(buf, **segment)
    atomic_write_bytes(path, buf.getvalue())
    prune_numbered(os.path.join(run_dir, "live"), SEGMENT_RE, keep)
    return path


def remove_newer(directory: str, pattern: re.Pattern, max_iteration: int) -> None:
    for it, path in list_numbered(directory, pattern):
        if it > max_iteration:
            _remove_quietly(path)


# ---------------------------------------------------------------------------
# Checkpoints (payload bytes come from flax.serialization in train.py)
# ---------------------------------------------------------------------------
def checkpoint_dir(run_dir: str) -> str:
    return os.path.join(run_dir, "ckpt")


def save_checkpoint(run_dir: str, iteration: int, payload: bytes, keep: int) -> str:
    ckdir = checkpoint_dir(run_dir)
    os.makedirs(ckdir, exist_ok=True)
    name = f"ckpt_{iteration:08d}.msgpack"
    atomic_write_bytes(os.path.join(ckdir, name), payload)
    atomic_write_json(os.path.join(ckdir, "latest.json"), {"iteration": int(iteration), "file": name})
    prune_numbered(ckdir, CKPT_RE, keep)
    return os.path.join(ckdir, name)


def archive_checkpoint(run_dir: str, path: str, keep: int) -> str:
    """Keeps a long-lived copy of checkpoint `path` in ckpt/archive/ (hard link when possible),
    pruned separately to `keep` files. The regular rotation (keep_ckpts) spans only minutes;
    the archive gives something to roll back to if a run degrades unnoticed."""
    archive = os.path.join(checkpoint_dir(run_dir), "archive")
    os.makedirs(archive, exist_ok=True)
    dst = os.path.join(archive, os.path.basename(path))
    _remove_quietly(dst)
    try:
        os.link(path, dst)
    except OSError:
        with open(path, "rb") as f:
            atomic_write_bytes(dst, f.read())
    prune_numbered(archive, CKPT_RE, keep)
    return dst


def latest_checkpoint(run_dir: str) -> tuple[int, str] | None:
    """(iteration, path) of the newest usable checkpoint, preferring latest.json."""
    ckdir = checkpoint_dir(run_dir)
    meta = read_json(os.path.join(ckdir, "latest.json"))
    if isinstance(meta, dict) and isinstance(meta.get("file"), str):
        path = os.path.join(ckdir, os.path.basename(meta["file"]))
        if os.path.exists(path):
            return int(meta.get("iteration", 0)), path
    found = list_numbered(ckdir, CKPT_RE)
    return found[-1] if found else None


# ---------------------------------------------------------------------------
# Consecutive-failure record (trainer-internal; drives the crash-loop backoff)
# ---------------------------------------------------------------------------
def failures_path(run_dir: str) -> str:
    return os.path.join(run_dir, "failures.json")


def read_failures(run_dir: str) -> dict:
    """{"count": n, "last_error": str, "at": time}; count 0 when there is no record."""
    doc = read_json(failures_path(run_dir))
    if not isinstance(doc, dict) or not isinstance(doc.get("count"), int) or doc["count"] < 0:
        return {"count": 0, "last_error": "", "at": None}
    return {"count": doc["count"], "last_error": str(doc.get("last_error", "")), "at": doc.get("at")}


def record_failure(run_dir: str, error: str) -> int:
    """Increments the consecutive-failure count; returns the new count."""
    n = read_failures(run_dir)["count"] + 1
    atomic_write_json(failures_path(run_dir), {"count": n, "last_error": str(error)[:1000],
                                               "at": time.time()})
    return n


def clear_failures(run_dir: str) -> None:
    _remove_quietly(failures_path(run_dir))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def list_numbered(directory: str, pattern: re.Pattern) -> list[tuple[int, str]]:
    out = []
    for path in glob.glob(os.path.join(directory, "*")):
        m = pattern.match(os.path.basename(path))
        if m:
            out.append((int(m.group(1)), path))
    return sorted(out)


def prune_numbered(directory: str, pattern: re.Pattern, keep: int) -> None:
    files = list_numbered(directory, pattern)
    for _, path in files[:max(0, len(files) - max(1, keep))]:
        _remove_quietly(path)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def episode_summary(stats: Mapping[str, Any]) -> dict[str, Any]:
    """Host EpisodeStats -> the ep_* metric fields (None when no episode finished)."""
    n = int(stats["count"])
    if n == 0:
        return {"episodes": 0, "ep_score_mean": None, "ep_score_max": None, "ep_len_mean": None,
                "ep_level_mean": None, "ep_ghosts_mean": None}
    return {
        "episodes": n,
        "ep_score_mean": clean_float(float(stats["score_sum"]) / n),
        "ep_score_max": clean_float(stats["score_max"]),
        "ep_len_mean": clean_float(float(stats["length_sum"]) / n),
        "ep_level_mean": clean_float(float(stats["level_sum"]) / n),
        "ep_ghosts_mean": clean_float(float(stats["ghosts_sum"]) / n),
    }

