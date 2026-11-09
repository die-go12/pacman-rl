"""Data layer of the dashboard: run-directory reader, metrics store and playback queue.

Pure Python + numpy (no pygame, no jax). Everything is defensive: any file may be missing,
partially written, corrupt or replaced at any moment (run switches, trainer restarts), and
nothing in here raises on bad input. See SPEC "Runtime file protocol" for the formats.

Threading model: `RunWatcher.poll()` does all file I/O and returns an immutable `Update`;
the app calls it from a background thread and applies updates on the render thread, which
owns `MetricsStore` and `Playback` (neither is thread-safe nor needs to be).
"""

from __future__ import annotations

import importlib.util
import json
from array import array
import math
import os
import re
import zipfile
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Maze layout
# ---------------------------------------------------------------------------
# Verbatim copy of the SPEC layout, used only if neither pacman_az.maze nor the run's
# config.json "maze" is available (keeps the splash/fake trainer working standalone).
FALLBACK_LAYOUT: tuple[str, ...] = (
    "############################",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#o####.#####.##.#####.####o#",
    "#.####.#####.##.#####.####.#",
    "#..........................#",
    "#.####.##.########.##.####.#",
    "#.####.##.########.##.####.#",
    "#......##....##....##......#",
    "######.##### ## #####.######",
    "     #.##### ## #####.#     ",
    "     #.##          ##.#     ",
    "     #.## ###--### ##.#     ",
    "######.## #      # ##.######",
    "      .   #      #   .      ",
    "######.## #      # ##.######",
    "     #.## ######## ##.#     ",
    "     #.##          ##.#     ",
    "     #.## ######## ##.#     ",
    "######.## ######## ##.######",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#o..##.......  .......##..o#",
    "###.##.##.########.##.##.###",
    "###.##.##.########.##.##.###",
    "#......##....##....##......#",
    "#.##########.##.##########.#",
    "#.##########.##.##########.#",
    "#..........................#",
    "############################",
)

DIRS = ((-1, 0), (0, -1), (1, 0), (0, 1))  # 0 up, 1 left, 2 down, 3 right
REVERSE = (2, 3, 0, 1)
# Episode step limit of runs whose config.json has no "max_steps" (it was 3000 then); used
# to tell truncation from game over in segments without the env's truncated flag.
MAX_STEPS = 3000


@dataclass(frozen=True, eq=False)
class MazeInfo:
    """Static maze description shared by the renderer and the fake trainer."""

    layout: tuple[str, ...]
    wall: np.ndarray  # bool[H, W]
    door: np.ndarray  # bool[H, W]
    pellets: np.ndarray  # uint8[H, W] initial pellets (0 none, 1 pellet, 2 power)
    tunnel_rows: tuple[int, ...]
    pacman_start: tuple[int, int]
    ghost_starts: tuple[tuple[int, int], ...]
    house_exit: tuple[int, int]
    ghost_return: tuple[tuple[int, int], ...]
    scatter_targets: tuple[tuple[int, int], ...]

    @property
    def H(self) -> int:  # noqa: N802 - conventional maze dimension names
        return self.wall.shape[0]

    @property
    def W(self) -> int:  # noqa: N802
        return self.wall.shape[1]

    def neighbor(self, r: int, c: int, d: int) -> Optional[tuple[int, int]]:
        """Tile in direction d (horizontal wrap on tunnel rows) or None if off-grid."""
        dr, dc = DIRS[d]
        nr, nc = r + dr, c + dc
        if dr == 0 and r in self.tunnel_rows:
            nc %= self.W
        if 0 <= nr < self.H and 0 <= nc < self.W:
            return nr, nc
        return None

    def passable(self, r: int, c: int) -> bool:
        return not (self.wall[r, c] or self.door[r, c])


def _valid_layout(rows: Any) -> Optional[tuple[str, ...]]:
    if not isinstance(rows, (list, tuple)) or len(rows) < 5:
        return None
    if not all(isinstance(r, str) for r in rows):
        return None
    width = max(len(r) for r in rows)
    if width < 5:
        return None
    return tuple(r.ljust(width)[:width] for r in rows)


def _load_maze_module() -> Any:
    """Import pacman_az/maze.py without executing pacman_az/__init__ (which could pull jax)."""
    try:
        spec = importlib.util.find_spec("pacman_az")
        locations = list(spec.submodule_search_locations or []) if spec else []
        for loc in locations:
            path = os.path.join(loc, "maze.py")
            if os.path.isfile(path):
                mspec = importlib.util.spec_from_file_location("_dashboard_pacman_maze", path)
                module = importlib.util.module_from_spec(mspec)
                mspec.loader.exec_module(module)  # type: ignore[union-attr]
                return module
    except Exception:  # noqa: BLE001 - any failure just means "use the fallback"
        pass
    return None


_MAZE_MODULE: Any = None
_MAZE_MODULE_LOADED = False
_MAZE_CACHE: dict[tuple[str, ...], MazeInfo] = {}


def _maze_module() -> Any:
    global _MAZE_MODULE, _MAZE_MODULE_LOADED
    if not _MAZE_MODULE_LOADED:
        _MAZE_MODULE = _load_maze_module()
        _MAZE_MODULE_LOADED = True
    return _MAZE_MODULE


def load_maze(config: Optional[dict] = None) -> MazeInfo:
    """Layout from pacman_az.maze, else config.json "maze", else the built-in copy."""
    mod = _maze_module()
    mod_layout = _valid_layout(getattr(mod, "LAYOUT", None)) if mod is not None else None
    layout = mod_layout
    if layout is None and isinstance(config, dict):
        layout = _valid_layout(config.get("maze"))
    if layout is None:
        layout = FALLBACK_LAYOUT
    cached = _MAZE_CACHE.get(layout)
    if cached is None:
        # Take named positions from pacman_az.maze only when it describes this very layout.
        cached = _MAZE_CACHE[layout] = _build_maze(layout, mod if mod_layout == layout else None)
    return cached


def _build_maze(layout: tuple[str, ...], mod: Any) -> MazeInfo:
    chars = np.array([list(r) for r in layout])
    h, w = chars.shape
    wall = chars == "#"
    pellets = np.zeros((h, w), np.uint8)
    pellets[chars == "."] = 1
    pellets[chars == "o"] = 2

    def get(name: str, default: Any) -> Any:
        value = getattr(mod, name, None) if mod is not None else None
        return default if value is None else value

    def pt(p: Any) -> tuple[int, int]:
        return int(p[0]), int(p[1])

    # Tunnel rows (row 14 in the SPEC layout): open at both screen edges and the opening leads
    # into a pellet corridor before hitting a wall (the empty side boxes do not).
    def opens_into_corridor(row: str) -> bool:
        for line in (row, row[::-1]):
            stripped = line.lstrip(" ")
            if len(stripped) == len(line) or not stripped or stripped[0] not in ".o":
                return False
        return True

    detected = tuple(r for r in range(h) if opens_into_corridor(layout[r]))
    tunnel_row = get("TUNNEL_ROW", None)
    return MazeInfo(
        layout=layout,
        wall=wall,
        door=chars == "-",
        pellets=pellets,
        tunnel_rows=(int(tunnel_row),) if tunnel_row is not None else detected,
        pacman_start=pt(get("PACMAN_START", (23, 13))),
        ghost_starts=tuple(pt(p) for p in get("GHOST_STARTS", [(11, 13), (14, 13), (14, 11), (14, 15)])),
        house_exit=pt(get("GHOST_HOUSE_EXIT", (11, 13))),
        ghost_return=tuple(pt(p) for p in get("GHOST_HOUSE_RETURN", [(14, 13), (14, 13), (14, 11), (14, 15)])),
        scatter_targets=tuple(pt(p) for p in get("SCATTER_TARGETS", [(-3, 25), (-3, 2), (31, 27), (31, 0)])),
    )


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------
def to_float(value: Any) -> Optional[float]:
    """Finite float or None (None, NaN, inf, strings, lists -> None; bools -> 0/1)."""
    if value is None or isinstance(value, (str, bytes, list, dict, tuple)):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def read_json_file(path: str) -> Optional[dict]:
    try:
        with open(path, "rb") as f:
            raw = f.read(4 << 20)
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _file_signature(path: str) -> Optional[tuple[int, int, int]]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def _parse_line(line: bytes) -> Optional[dict]:
    line = line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


class JsonlTail:
    """Incremental reader of an append-only JSONL file.

    Only complete lines are parsed; a partially written last line stays buffered until its
    newline arrives. A replaced (new inode) or truncated file restarts from the beginning.
    """

    def __init__(self, path: str, max_chunk: int = 4 << 20):
        self.path = path
        self.max_chunk = max_chunk
        self._offset = 0
        self._partial = b""
        self._ident: Optional[tuple[int, int]] = None

    def poll(self) -> tuple[list[dict], bool]:
        """Returns (new records, restarted). `restarted` means previous records are stale."""
        try:
            st = os.stat(self.path)
        except OSError:
            return [], False
        ident = (st.st_dev, st.st_ino)
        restarted = False
        if self._ident is not None and (ident != self._ident or st.st_size < self._offset):
            self._offset, self._partial, restarted = 0, b"", True
        self._ident = ident
        if st.st_size <= self._offset:
            return [], restarted
        try:
            with open(self.path, "rb") as f:
                f.seek(self._offset)
                chunk = f.read(self.max_chunk)
        except OSError:
            return [], restarted
        self._offset += len(chunk)
        lines = (self._partial + chunk).split(b"\n")
        self._partial = lines.pop()
        if len(self._partial) > (1 << 20):  # a "line" this long is garbage; drop it
            self._partial = b""
        records = [rec for rec in map(_parse_line, lines) if rec is not None]
        return records, restarted


class MetricsStore:
    """Column store of metrics.jsonl records (numeric values; null/missing -> NaN)."""

    def __init__(self) -> None:
        self.version = 0
        self.clear()

    def clear(self) -> None:
        self.n = 0
        self._cols: dict[str, array] = {}  # compact float64 columns (8 bytes/value)
        self._arrays: dict[str, np.ndarray] = {}
        self.last_record: dict = {}
        self.version += 1

    def __len__(self) -> int:
        return self.n

    def extend(self, records: Iterable[dict]) -> int:
        added = 0
        nan = math.nan
        for rec in records:
            if not isinstance(rec, dict):
                continue
            for key, value in rec.items():
                col = self._cols.get(key)
                if col is None:
                    col = self._cols[key] = array("d", [nan]) * self.n
                f = to_float(value)
                col.append(nan if f is None else f)
            self.n += 1
            for col in self._cols.values():
                if len(col) < self.n:
                    col.append(nan)
            self.last_record = rec
            added += 1
        if added:
            self.version += 1
            self._arrays.clear()
        return added

    def column(self, key: str) -> np.ndarray:
        arr = self._arrays.get(key)
        if arr is None:
            col = self._cols.get(key)
            arr = np.array(col, np.float64) if col is not None else np.full(self.n, np.nan)
            self._arrays[key] = arr
        return arr

    def last(self, key: str) -> Optional[float]:
        """Most recent finite value of `key` (skips nulls)."""
        col = self._cols.get(key)
        if not col:
            return None
        for value in reversed(col):
            if value == value:  # not NaN
                return value
        return None

    def max(self, key: str) -> Optional[float]:
        arr = self.column(key)
        if arr.size == 0 or not np.isfinite(arr).any():
            return None
        return float(np.nanmax(arr))


# ---------------------------------------------------------------------------
# Live segments
# ---------------------------------------------------------------------------
SEGMENT_RE = re.compile(r"^seg_(\d{8})\.npz$")

# name -> (numpy dtype used in memory, trailing shape after [G, T]); SPEC protocol fields.
_SEG_FIELDS: dict[str, tuple[Any, tuple[int, ...]]] = {
    "pacman": (np.int32, (2,)),
    "pacman_dir": (np.int8, ()),
    "ghosts": (np.int32, (4, 2)),
    "ghost_dir": (np.int8, (4,)),
    "ghost_state": (np.int8, (4,)),
    "frightened_timer": (np.int32, ()),
    "score": (np.int64, ()),
    "lives": (np.int32, ()),
    "level": (np.int32, ()),
    "step": (np.int64, ()),
    "action": (np.int8, ()),
    "policy": (np.float32, (4,)),
    "prior": (np.float32, (4,)),
    "value": (np.float32, ()),
    "reward": (np.float32, ()),
    "done": (np.bool_, ()),
    "legal": (np.bool_, (4,)),
    "truncated": (np.bool_, ()),  # env info.truncated (newer trainers); else inferred from step
    "stalled": (np.bool_, ()),  # env info.stalled (newer trainers); else False: only step-limit cuts
}
_REQUIRED_FIELDS = ("pellets", "pacman")


class SegmentError(Exception):
    """A live segment file could not be read or does not follow the protocol."""


@dataclass(eq=False)
class Segment:
    """One live export: G games x T consecutive frames (frame t = state before action t)."""

    name: str
    iteration: int
    env_steps: int
    timestamp: float
    pellets: np.ndarray  # uint8[G, T, H, W]
    pacman: np.ndarray  # int32[G, T, 2]
    pacman_dir: np.ndarray
    ghosts: np.ndarray  # int32[G, T, 4, 2]
    ghost_dir: np.ndarray
    ghost_state: np.ndarray
    frightened_timer: np.ndarray
    score: np.ndarray
    lives: np.ndarray
    level: np.ndarray
    step: np.ndarray
    action: np.ndarray
    policy: np.ndarray  # float32[G, T, 4]
    prior: np.ndarray
    value: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    legal: np.ndarray
    truncated: np.ndarray  # bool[G, T]: done at t was a safety cut, not a game over
    stalled: np.ndarray  # bool[G, T]: ... and that cut was steps without eating, not the step limit
    present: frozenset = frozenset()  # optional fields actually stored in the file

    @property
    def G(self) -> int:  # noqa: N802
        return self.pellets.shape[0]

    @property
    def T(self) -> int:  # noqa: N802
        return self.pellets.shape[1]

    @property
    def has_truncated(self) -> bool:
        return "truncated" in self.present

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], name: str = "") -> "Segment":
        for key in _REQUIRED_FIELDS:
            if key not in arrays:
                raise SegmentError(f"{name}: missing field {key!r}")
        pellets = np.asarray(arrays["pellets"])
        if pellets.ndim != 4 or pellets.shape[0] < 1 or pellets.shape[1] < 1:
            raise SegmentError(f"{name}: bad pellets shape {pellets.shape}")
        g, t = pellets.shape[:2]
        out: dict[str, Any] = {"pellets": pellets.astype(np.uint8, copy=False)}
        for key, (dtype, trailing) in _SEG_FIELDS.items():
            arr = arrays.get(key)
            if arr is not None:
                arr = np.asarray(arr)
                if arr.shape != (g, t) + trailing:
                    raise SegmentError(f"{name}: field {key!r} has shape {arr.shape}")
                if arr.dtype.kind == "f":
                    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                out[key] = arr.astype(dtype, copy=False)
            else:  # tolerate optional fields being absent
                out[key] = np.zeros((g, t) + trailing, dtype)
        if "lives" not in arrays:
            out["lives"][:] = 3
        if "level" not in arrays:
            out["level"][:] = 1
        if "legal" not in arrays:
            out["legal"][:] = True
        return cls(
            name=name,
            iteration=_scalar_int(arrays.get("iteration"), -1),
            env_steps=_scalar_int(arrays.get("env_steps"), -1),
            timestamp=_scalar_float(arrays.get("timestamp"), math.nan),
            present=frozenset(key for key in _SEG_FIELDS if key in arrays),
            **out,
        )


def _scalar_int(value: Any, default: int) -> int:
    f = _scalar_float(value, math.nan)
    return int(f) if math.isfinite(f) else default


def _scalar_float(value: Any, default: float) -> float:
    if value is None:
        return default
    try:
        arr = np.asarray(value).reshape(-1)
        f = float(arr[0]) if arr.size else default
    except (TypeError, ValueError, IndexError):
        return default
    return f if math.isfinite(f) else default


def load_segment(path: str) -> Segment:
    name = os.path.basename(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile, zlib.error, RuntimeError) as exc:
        raise SegmentError(f"{name}: {exc}") from exc
    seg = Segment.from_arrays(arrays, name)
    if seg.iteration < 0:
        m = SEGMENT_RE.match(name)
        if m:
            seg.iteration = int(m.group(1))
    return seg


# ---------------------------------------------------------------------------
# Run watcher
# ---------------------------------------------------------------------------
@dataclass
class Update:
    """Everything a single poll discovered (applied by the render thread)."""

    run: Optional[str] = None
    run_dir: Optional[str] = None
    run_changed: bool = False
    config: Optional[dict] = None
    status: Optional[dict] = None
    metrics: list = field(default_factory=list)
    metrics_reset: bool = False
    segments: list = field(default_factory=list)
    segments_reset: bool = False  # the trainer rewound (resume from an older checkpoint)
    bad_segments: int = 0

    def is_empty(self) -> bool:
        return not (self.run_changed or self.config is not None or self.status is not None
                    or self.metrics or self.metrics_reset or self.segments or self.segments_reset
                    or self.bad_segments)


class RunWatcher:
    """Follows $RUNS_DIR/LATEST and reports new data of the current run on each poll()."""

    def __init__(self, runs_dir: str, *, initial_segments: int = 1, max_segments_per_poll: int = 4,
                 max_segment_attempts: int = 3):
        self.runs_dir = runs_dir
        self.initial_segments = max(1, initial_segments)
        self.max_segments_per_poll = max(1, max_segments_per_poll)
        self.max_segment_attempts = max(1, max_segment_attempts)
        self.run: Optional[str] = None
        self.run_dir: Optional[str] = None
        self._reset_run_state()

    def _reset_run_state(self) -> None:
        self._config_sig: Optional[tuple] = None
        self._status_sig: Optional[tuple] = None
        self._tail = JsonlTail(os.path.join(self.run_dir, "metrics.jsonl")) if self.run_dir else None
        self._last_seg: Optional[str] = None  # newest segment name consumed (loaded or skipped)
        self._seg_scanned = False
        self._attempts: dict[str, int] = {}

    # -- run discovery -----------------------------------------------------------------
    def _read_latest(self) -> Optional[str]:
        try:
            with open(os.path.join(self.runs_dir, "LATEST"), "rb") as f:
                text = f.read(4096).decode("utf-8", errors="replace").strip()
        except OSError:
            text = ""
        name = os.path.basename(text.rstrip("/")) if text else ""
        if name and name not in (".", "..") and os.path.isdir(os.path.join(self.runs_dir, name)):
            return name
        return self._newest_run_dir() if not name else name

    def _newest_run_dir(self) -> Optional[str]:
        best, best_mtime = None, -1.0
        try:
            entries = list(os.scandir(self.runs_dir))
        except OSError:
            return None
        for entry in entries:
            if entry.name.startswith(".") or not entry.is_dir(follow_symlinks=False):
                continue
            for marker in ("status.json", "metrics.jsonl", "config.json"):
                try:
                    mtime = os.stat(os.path.join(entry.path, marker)).st_mtime
                except OSError:
                    continue
                if mtime > best_mtime:
                    best, best_mtime = entry.name, mtime
                break
        return best

    # -- poll ------------------------------------------------------------------------------
    def poll(self) -> Update:
        name = self._read_latest()
        upd = Update()
        if name != self.run:
            self.run = name
            self.run_dir = os.path.join(self.runs_dir, name) if name else None
            self._reset_run_state()
            upd.run_changed = True
        upd.run, upd.run_dir = self.run, self.run_dir
        if not self.run_dir or not os.path.isdir(self.run_dir):
            return upd

        upd.config = self._reload_json("config.json", "_config_sig")
        upd.status = self._reload_json("status.json", "_status_sig")
        if self._tail is not None:
            upd.metrics, upd.metrics_reset = self._tail.poll()
        self._poll_segments(upd)
        return upd

    def _reload_json(self, filename: str, sig_attr: str) -> Optional[dict]:
        path = os.path.join(self.run_dir, filename)  # type: ignore[arg-type]
        sig = _file_signature(path)
        if sig is None or sig == getattr(self, sig_attr):
            return None
        obj = read_json_file(path)
        if obj is not None:  # unreadable -> retry on the next poll
            setattr(self, sig_attr, sig)
        return obj

    def _poll_segments(self, upd: Update) -> None:
        live = os.path.join(self.run_dir, "live")  # type: ignore[arg-type]
        try:
            names = sorted(e.name for e in os.scandir(live) if SEGMENT_RE.match(e.name))
        except OSError:
            return
        if names and self._last_seg is not None and names[-1] < self._last_seg:
            # Everything on disk is older than what we played: the trainer resumed from an
            # earlier checkpoint (and pruned newer segments). Start over from the new data.
            self._last_seg, self._seg_scanned, self._attempts = None, False, {}
            upd.segments_reset = True
        if self._last_seg is not None:
            names = [n for n in names if n > self._last_seg]
        if not self._seg_scanned:
            # Start ~1 segment behind the trainer instead of replaying the whole backlog.
            names = names[-self.initial_segments:]
            self._seg_scanned = True
        if len(names) > self.max_segments_per_poll:
            names = names[-self.max_segments_per_poll:]
        for seg_name in names:
            try:
                upd.segments.append(load_segment(os.path.join(live, seg_name)))
            except FileNotFoundError:
                pass  # pruned by the trainer in the meantime
            except SegmentError:
                tries = self._attempts.get(seg_name, 0) + 1
                self._attempts[seg_name] = tries
                if tries < self.max_segment_attempts:
                    break  # maybe still being written by a non-atomic writer: retry later
                upd.bad_segments += 1
            self._last_seg = seg_name
        if len(self._attempts) > 64:
            self._attempts.clear()


# ---------------------------------------------------------------------------
# Transition analysis (death / level clear / game over / ghost eaten)
# ---------------------------------------------------------------------------
@dataclass
class Frame:
    seg: Segment
    t: int


@dataclass
class Transition:
    """The step from `frm` to `to` (to is None when the next frame is not contiguous)."""

    frm: Frame
    to: Optional[Frame]


@dataclass
class TransitionEvents:
    died: bool = False
    game_over: bool = False
    truncated: bool = False
    stalled: bool = False  # the cut was the steps-without-eating rule, not the step limit
    level_up: bool = False
    ghosts_eaten: list = field(default_factory=list)  # [(ghost index, points)]

    @property
    def any(self) -> bool:
        return self.died or self.game_over or self.truncated or self.level_up or bool(self.ghosts_eaten)


def classify_transition(tr: Transition, g: int, max_steps: int = MAX_STEPS) -> TransitionEvents:
    seg, t = tr.frm.seg, tr.frm.t
    ev = TransitionEvents()
    if g >= seg.G:
        return ev
    if bool(seg.done[g, t]):
        if seg.has_truncated:
            ev.truncated = bool(seg.truncated[g, t])
        else:  # older segments: the env truncates when the step counter reaches max_steps
            ev.truncated = int(seg.step[g, t]) + 1 >= max_steps
        ev.stalled = ev.truncated and bool(seg.stalled[g, t])  # absent before the rule: False
        ev.game_over = not ev.truncated
        ev.died = ev.game_over
        return ev
    if tr.to is None or g >= tr.to.seg.G:
        return ev
    nseg, nt = tr.to.seg, tr.to.t
    ev.died = int(nseg.lives[g, nt]) < int(seg.lives[g, t])
    ev.level_up = int(nseg.level[g, nt]) > int(seg.level[g, t])
    if ev.died or ev.level_up:
        return ev
    eaten = [i for i in range(4) if seg.ghost_state[g, t, i] == 2 and nseg.ghost_state[g, nt, i] == 0]
    if eaten:
        pr, pc = (int(v) for v in nseg.pacman[g, nt])
        pellet_points = 0
        if 0 <= pr < seg.pellets.shape[2] and 0 <= pc < seg.pellets.shape[3]:
            pellet_points = {1: 10, 2: 50}.get(int(seg.pellets[g, t, pr, pc]), 0)
        ghost_points = max(0.0, float(seg.reward[g, t]) - pellet_points)
        if ghost_points <= 0:
            ghost_points = 200.0 * len(eaten)
        # Points double per ghost within a step (200, 400, ...): split in that ratio.
        weights = [2 ** k for k in range(len(eaten))]
        unit = ghost_points / sum(weights)
        ev.ghosts_eaten = [(i, int(round(unit * w))) for i, w in zip(eaten, weights)]
    return ev


# ---------------------------------------------------------------------------
# Adaptive playback queue
# ---------------------------------------------------------------------------
@dataclass
class Cursor:
    """Playback position: frames at offsets -1, 0, +1, +2 (None if unavailable or not
    contiguous with frame 0) and the fraction `frac` of the way from frame 0 to +1."""

    prev: Optional[Frame]
    cur: Frame
    nxt: Optional[Frame]
    nxt2: Optional[Frame]
    frac: float


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def segments_continue(last: Segment, seg: Segment) -> bool:
    """Whether `seg` frame 0 is the state right after `last`'s final frame, for every game.

    Consecutive iteration numbers are not enough: a trainer restart that does not rewind
    (graceful stop, crash right after a checkpoint) keeps counting iterations but starts
    fresh games. The env step counter only goes back to 0 through a reset after `done`, so
    each game must either advance by one step or restart after a finished episode."""
    if last.iteration < 0 or seg.iteration != last.iteration + 1 or seg.G != last.G:
        return False
    if "step" not in last.present or "step" not in seg.present:
        return True  # cannot tell (minimal protocol): trust the iteration numbers
    prev = last.step[:, -1].astype(np.int64)
    nxt = seg.step[:, 0].astype(np.int64)
    return bool(np.all((nxt == prev + 1) | (last.done[:, -1] & (nxt == 0))))


class Playback:
    """Frame queue played at an adaptive rate so latency stays ~`target_segments` behind.

    The arrival rate of frames (T frames per segment / time between segments, from segment
    timestamps) sets the base speed; a gentle proportional term on the backlog error keeps
    the queue near its target, and the speed is low-pass filtered (time constant `tau`) so
    motion stays smooth when iterations are bursty. A backlog above `max_backlog_segments`
    is cut (jump ahead) so latency can never run away.
    """

    def __init__(self, *, default_rate: float = 8.0, min_rate: float = 0.75, max_rate: float = 24.0,
                 target_segments: float = 1.0, max_backlog_segments: float = 3.0, gain: float = 0.5,
                 tau: float = 2.0, max_dt: float = 0.25, max_queue: int = 8):
        self.default_rate = default_rate
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.target_segments = target_segments
        self.max_backlog_segments = max_backlog_segments
        self.gain = gain
        self.tau = tau
        self.max_dt = max_dt
        self.max_queue = max_queue
        self.clear()

    def clear(self) -> None:
        self._segs: list[Segment] = []
        self._cont: list[bool] = []  # _cont[i]: segment i directly continues segment i-1
        self._pos = 0.0
        self.rate = self.default_rate
        self.in_rate: Optional[float] = None
        self._last_seg: Optional[Segment] = None
        self._last_push_now: Optional[float] = None
        self._last_now: Optional[float] = None
        self._hold_until = 0.0
        self.cuts = 0
        self.generation = 0  # bumps on discontinuous jumps (views drop interpolation state)

    # -- queue -------------------------------------------------------------------------
    @property
    def empty(self) -> bool:
        return not self._segs

    def _total(self) -> int:
        return sum(s.T for s in self._segs)

    @property
    def backlog(self) -> float:
        """Frames still ahead of the playhead."""
        return max(0.0, self._total() - 1 - self._pos) if self._segs else 0.0

    @property
    def segment_frames(self) -> int:
        return self._segs[-1].T if self._segs else 32

    @property
    def holding(self) -> bool:
        return self._last_now is not None and self._last_now < self._hold_until

    def push(self, seg: Segment, now: float) -> bool:
        last = self._last_seg
        if last is not None and seg.iteration >= 0 and last.iteration >= 0 and seg.iteration <= last.iteration:
            return False  # stale or duplicate
        contiguous = last is not None and segments_continue(last, seg)
        if contiguous:  # a restart's downtime is not an arrival interval
            dt = math.nan
            if math.isfinite(seg.timestamp) and math.isfinite(last.timestamp):
                dt = seg.timestamp - last.timestamp
            if not (0.05 < dt < 3600.0) and self._last_push_now is not None:
                dt = now - self._last_push_now
            if 0.05 < dt < 3600.0:
                sample = _clamp(seg.T / dt, 0.1, 500.0)
                self.in_rate = sample if self.in_rate is None else 0.65 * self.in_rate + 0.35 * sample
        cont = bool(self._segs) and contiguous
        self._segs.append(seg)
        self._cont.append(cont)
        if len(self._segs) == 1:
            self._pos = 0.0
        self._last_seg = seg
        self._last_push_now = now
        while len(self._segs) > self.max_queue:
            self._drop_front()
        return True

    def _drop_front(self) -> None:
        first = self._segs.pop(0)
        self._cont.pop(0)
        self._pos = max(0.0, self._pos - first.T)
        if self._cont:
            self._cont[0] = False

    def _locate(self, idx: int) -> Optional[tuple[int, int]]:
        if idx < 0:
            return None
        for i, s in enumerate(self._segs):
            if idx < s.T:
                return i, idx
            idx -= s.T
        return None

    def _frame(self, idx: int) -> Optional[Frame]:
        loc = self._locate(idx)
        return Frame(self._segs[loc[0]], loc[1]) if loc else None

    def _contiguous(self, idx: int) -> bool:
        """Whether frame idx+1 directly follows frame idx."""
        a, b = self._locate(idx), self._locate(idx + 1)
        if a is None or b is None:
            return False
        return a[0] == b[0] or self._cont[b[0]]

    def cursor(self) -> Optional[Cursor]:
        if not self._segs:
            return None
        i = int(self._pos)
        cur = self._frame(i)
        if cur is None:
            return None
        prev = self._frame(i - 1) if self._contiguous(i - 1) else None
        nxt = self._frame(i + 1) if self._contiguous(i) else None
        nxt2 = self._frame(i + 2) if nxt is not None and self._contiguous(i + 1) else None
        return Cursor(prev, cur, nxt, nxt2, self._pos - i if nxt is not None else 0.0)

    # -- clock -----------------------------------------------------------------------------
    def update(self, now: float, hold_fn: Optional[Callable[[Transition], float]] = None) -> list[Transition]:
        """Advances the playhead; returns the transitions completed since the last call."""
        if self._last_now is None:
            self._last_now = now
        dt = _clamp(now - self._last_now, 0.0, self.max_dt)
        self._last_now = now
        if not self._segs:
            return []
        t_ref = self.segment_frames
        target = max(1.0, self.target_segments * t_ref)
        ahead = self.backlog
        base = self.in_rate if self.in_rate is not None else self.default_rate
        factor = _clamp(1.0 + self.gain * (ahead - target) / target, 0.4, 3.0)
        desired = _clamp(base * factor, self.min_rate, self.max_rate)
        self.rate += (desired - self.rate) * min(1.0, dt / self.tau)

        if ahead > self.max_backlog_segments * t_ref:
            last_idx = self._total() - 1
            self._pos = float(max(0, last_idx - int(round(target))))
            self._hold_until = 0.0
            self.cuts += 1
            self.generation += 1
            self._trim()
            return []
        if now < self._hold_until:
            return []

        last_idx = self._total() - 1
        old = self._pos
        new = min(old + self.rate * dt, float(last_idx))
        events: list[Transition] = []
        boundary = int(old) + 1
        while boundary <= int(new):
            frm = self._frame(boundary - 1)
            if frm is None:
                break
            to = self._frame(boundary) if self._contiguous(boundary - 1) else None
            tr = Transition(frm, to)
            events.append(tr)
            if hold_fn is not None:
                hold = hold_fn(tr)
                if hold > 0:
                    new = float(boundary)
                    self._hold_until = now + hold
                    break
            boundary += 1
        self._pos = max(old, new)
        self._trim()
        return events

    def _trim(self) -> None:
        # Keep the previous frame reachable (ghost smoothing looks one frame back).
        while len(self._segs) > 1 and int(self._pos) - 1 >= self._segs[0].T:
            self._drop_front()
