"""Pure-JAX tile-based Pac-Man environment (single env; batch with ``jax.vmap``).

All functions are pure, jit/vmap compatible, use fixed shapes and keep the PRNG
key inside :class:`EnvState`, so the game is deterministic given its state.

API
---
``reset(key) -> EnvState``
``step(state, action) -> (EnvState, StepInfo)``    (terminated states are frozen)
``legal_actions(state) -> bool[4]``
``observe(state) -> f32[OBS_SHAPE]``
``render_fields(state) -> dict``                    (per-frame export fields)
``render_ascii(state) -> str``                      (host-side debug helper)

Step order: Pac-Man move -> eat pellet/power -> collision check -> (unless Pac-Man
died or ate the last pellet) ghost release timers, scatter/chase schedule, ghost moves
-> collision check -> frightened timer tick -> death / level-clear / truncation handling.
A game is cut (``truncated``, never on the game-over step) after ``STALL_STEPS`` steps
without eating a pellet or power pellet, or at ``MAX_STEPS``. Levels never run out: from
level 8 on every level plays the same (ghost speed tops out at level 5, fright time at 8).
Eating the last pellet ends the step at once (ghosts freeze, as in the arcade): it is a
level clear with no death, even if a normal ghost shares or would enter Pac-Man's tile;
frightened ghosts on that tile are still eaten.
The frightened timer is set to the full duration when a power pellet is eaten and
ticks once at the end of every ghost phase (including that step), so ghosts are
frightened for exactly ``frightened_duration(level)`` ghost phases.
Ghost speeds use an exact integer accumulator in 1/20 tile units.

Observation channels (``OBS_SHAPE = (31, 28, 35)``, float32 in [0, 1]):

Spatial planes
  0      walls
  1      ghost-house door
  2      pellets
  3      power pellets
  4      Pac-Man
  5-8    Blinky, Pinky, Inky, Clyde position while active (normal OR frightened;
         identity is kept while frightened because it matters once fright ends)
  9      frightened ghosts
  10-13  active-ghost heading planes (up, left, down, right) at each ghost's tile
         Planes 9-13 hold, per tile, the share of the active ghosts there that are
         frightened / head that way, weighting ghost i by 2^-i. A lone ghost (or a stack
         that agrees) gives exactly 0 or 1. A mixed stack gets a fraction that, with
         planes 5-8, still says which ghost is frightened and where each one heads
         (e.g. Blinky normal + Pinky frightened -> 1/3, the reverse -> 2/3, both -> 1).
Constant (broadcast) planes
  14     frightened timer / 40
  15     flashing flag (0 < frightened timer < 10)
  16     chase mode (1) vs scatter (0)
  17     scatter/chase schedule progress (mode_step / 620, saturates)
  18     lives / 3
  19     level: (min(level, 8) - 1) / 7
  20     reserved, always 0. It held step / MAX_STEPS; kept so the input shape (and
         checkpoints) stay the same. Both cuts (step limit, steps without eating) are
         only safety resets that training bootstraps through, so the agent does not see
         either counter and cannot plan around them.
  21     pellets_left / 244
  22-25  Pac-Man direction one-hot (up, left, down, right)
  26-29  ghost release timers / 70 (0 for active ghosts)
  30-33  ghost speed accumulators / 20 (next-move phase)
  34     ghost-eating combo / 4
"""

from __future__ import annotations

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np

from pacman_az import maze

H, W = maze.H, maze.W
NUM_ACTIONS = 4  # 0 up, 1 left, 2 down, 3 right
NUM_GHOSTS = 4
# Safety cuts, not part of the task (see the module docstring). STALL_STEPS catches a policy
# that stops eating (e.g. circling away from the ghosts). MAX_STEPS is only a last resort for a
# game that keeps eating forever: ~level 200 at the pace of the first run (~470 steps a level).
# It was 3000 (cut ~15-20 % of the games around level 6), then 20 000 (cut ~10 % around
# level 43, still clearing a level every ~470 steps).
STALL_STEPS = 1_000
MAX_STEPS = 100_000
START_LIVES = 3
TOTAL_PELLETS = maze.TOTAL_PELLETS  # 244

UP, LEFT, DOWN, RIGHT = 0, 1, 2, 3
GHOST_HOUSE, GHOST_NORMAL, GHOST_FRIGHTENED = 0, 1, 2  # ghost_state codes

# Ghost speeds in units of 1/SPEED_DEN tiles per step (integer accumulator, exact).
SPEED_DEN = 20
SPEED_NORMAL_BASE = 15  # 0.75 at level 1, +0.05 per level
SPEED_NORMAL_MAX = 19  # 0.95
SPEED_FRIGHTENED = 10  # 0.5
SPEED_TUNNEL = 10  # 0.5

FRIGHT_BASE, FRIGHT_PER_LEVEL, FRIGHT_MIN = 40, 5, 8
FLASH_THRESHOLD = 10
RELEASE_DELAYS = (0, 5, 30, 60)  # Blinky starts active; others wait in the house
RELEASE_JITTER = 10  # inclusive upper bound of the random extra delay drawn at reset
EATEN_RELEASE_DELAY = 15
GHOST_POINTS = 200
COMBO_CAP = 3
# Scatter/chase schedule: phase ends (cumulative steps). Even phase index = scatter.
MODE_BOUNDS = (50, 200, 250, 400, 435, 585, 620)  # then chase forever
MODE_END = MODE_BOUNDS[-1]

OBS_CHANNELS = (
    "walls", "door", "pellets", "power", "pacman",
    "blinky", "pinky", "inky", "clyde", "frightened",
    "ghost_head_up", "ghost_head_left", "ghost_head_down", "ghost_head_right",
    "frightened_timer", "flashing", "chase_mode", "mode_progress", "lives", "level",
    "reserved", "pellets_left",
    "pacman_dir_up", "pacman_dir_left", "pacman_dir_down", "pacman_dir_right",
    "release_blinky", "release_pinky", "release_inky", "release_clyde",
    "acc_blinky", "acc_pinky", "acc_inky", "acc_clyde",
    "combo",
)
OBS_SHAPE = (H, W, len(OBS_CHANNELS))
# Channels [0, OBS_SPATIAL_CHANNELS) vary over the grid; the rest are constant broadcast
# planes. The network reads those once per sample (obs[:, 0, 0, OBS_SPATIAL_CHANNELS:]).
OBS_SPATIAL_CHANNELS = 14

RENDER_FIELDS = (
    "pellets", "pacman", "pacman_dir", "ghosts", "ghost_dir", "ghost_state",
    "frightened_timer", "score", "lives", "level", "step",
)

# ---------------------------------------------------------------- constant tables
# Kept as numpy; jnp converts them to (small) device constants at trace time.
_NEIGHBOR = maze.NEIGHBOR_FLAT  # int32[H*W, 4], -1 where blocked
_FLAT_IDX = np.arange(H * W, dtype=np.int32).reshape(H, W)
_ROWS = np.broadcast_to(np.arange(H, dtype=np.int32)[:, None], (H, W)).copy()
_COLS = np.broadcast_to(np.arange(W, dtype=np.int32)[None, :], (H, W)).copy()
_WALL_F = maze.WALL.astype(np.float32)
_DOOR_F = maze.DOOR.astype(np.float32)
_ACTS = np.arange(4, dtype=np.int32)
_GHOST_STARTS = np.array(maze.GHOST_STARTS, dtype=np.int32)  # [4, 2]
_GHOST_RETURN = np.array(maze.GHOST_HOUSE_RETURN, dtype=np.int32)  # [4, 2]
_GHOST_EXIT = np.array(maze.GHOST_HOUSE_EXIT, dtype=np.int32)  # [2]
_SCATTER = np.array(maze.SCATTER_TARGETS, dtype=np.int32)  # [4, 2]
_START_ACTIVE = np.array([True, False, False, False])
_RELEASE_DELAYS = np.array(RELEASE_DELAYS, dtype=np.int32)
_MODE_BOUNDS = np.array(MODE_BOUNDS, dtype=np.int32)
_INITIAL_PELLETS = maze.INITIAL_PELLETS  # uint8[H, W]
_RELEASE_NORM = float(max(RELEASE_DELAYS) + RELEASE_JITTER)
_GHOST_WEIGHTS = np.array([1.0, 0.5, 0.25, 0.125], dtype=np.float32)  # 2^-i: unique subset sums
_BIG = np.int32(1 << 30)


@flax.struct.dataclass
class EnvState:
    key: jax.Array  # uint32[2] raw PRNG key data (advanced every step)
    pellets: jax.Array  # uint8[H, W] 0 none, 1 pellet, 2 power
    pellets_left: jax.Array  # int32
    pacman: jax.Array  # int32[2] (row, col)
    pacman_dir: jax.Array  # int32, last direction actually moved
    ghosts: jax.Array  # int32[4, 2] (row, col)
    ghost_dir: jax.Array  # int32[4]
    ghost_state: jax.Array  # int32[4] 0 house, 1 normal, 2 frightened
    ghost_release: jax.Array  # int32[4] steps until release (house ghosts)
    ghost_acc: jax.Array  # int32[4] speed accumulator in 1/SPEED_DEN tiles
    frightened_timer: jax.Array  # int32 steps of fright left
    combo: jax.Array  # int32 ghosts eaten since the last power pellet
    mode_step: jax.Array  # int32 scatter/chase schedule clock (paused while frightened)
    score: jax.Array  # int32
    lives: jax.Array  # int32
    level: jax.Array  # int32, starts at 1
    step: jax.Array  # int32 steps taken in this episode
    since_pellet: jax.Array  # int32 steps since Pac-Man last ate a pellet (or power pellet)
    terminated: jax.Array  # bool
    truncated: jax.Array  # bool


@flax.struct.dataclass
class StepInfo:
    reward: jax.Array  # f32 score delta of this transition
    died: jax.Array  # bool
    terminated: jax.Array  # bool
    truncated: jax.Array  # bool (cut at MAX_STEPS or after STALL_STEPS without eating)
    stalled: jax.Array  # bool: the cut was STALL_STEPS without eating (truncated is set too)
    level_cleared: jax.Array  # bool
    pellets_eaten: jax.Array  # int32 0/1
    ghosts_eaten: jax.Array  # int32


# ---------------------------------------------------------------- helpers
def _i32(x):
    return jnp.asarray(x, dtype=jnp.int32)


def _key_data(key) -> jax.Array:
    """Accept a typed or raw PRNG key and return raw uint32 key data."""
    key = jnp.asarray(key) if not isinstance(key, jax.Array) else key
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(key)
    return key.astype(jnp.uint32)


def frightened_duration(level) -> jax.Array:
    return jnp.maximum(FRIGHT_BASE - FRIGHT_PER_LEVEL * (_i32(level) - 1), FRIGHT_MIN)


def _is_chase(mode_step) -> jax.Array:
    phase = jnp.sum((mode_step >= _MODE_BOUNDS).astype(jnp.int32))
    return (phase % 2) == 1


def _dir_vec(d) -> jax.Array:
    """(drow, dcol) for direction(s) d, arithmetic (no table gather)."""
    dr = jnp.where(d == UP, -1, jnp.where(d == DOWN, 1, 0))
    dc = jnp.where(d == LEFT, -1, jnp.where(d == RIGHT, 1, 0))
    return jnp.stack([dr, dc], axis=-1).astype(jnp.int32)


def _reverse(d) -> jax.Array:
    return (d + 2) % 4


def _flat_to_rc(f) -> jax.Array:
    return jnp.stack([f // W, f % W], axis=-1)


def _reset_actors(s: EnvState, key) -> EnvState:
    """Put Pac-Man and the ghosts back at their starts; fright off; schedule restarts."""
    jitter = jax.random.randint(key, (NUM_GHOSTS,), 0, RELEASE_JITTER + 1, dtype=jnp.int32)
    release = jnp.where(_START_ACTIVE, 0, _RELEASE_DELAYS + jitter).astype(jnp.int32)
    return s.replace(
        pacman=jnp.array(maze.PACMAN_START, dtype=jnp.int32),
        pacman_dir=_i32(LEFT),
        ghosts=jnp.asarray(_GHOST_STARTS),
        ghost_dir=jnp.full((NUM_GHOSTS,), LEFT, dtype=jnp.int32),
        ghost_state=jnp.where(_START_ACTIVE, GHOST_NORMAL, GHOST_HOUSE).astype(jnp.int32),
        ghost_release=release,
        ghost_acc=jnp.zeros((NUM_GHOSTS,), jnp.int32),
        frightened_timer=_i32(0),
        combo=_i32(0),
        mode_step=_i32(0),
    )


# ---------------------------------------------------------------- public API
def reset(key) -> EnvState:
    k = jax.random.wrap_key_data(_key_data(key))
    k_next, k_actors = jax.random.split(k)
    s = EnvState(
        key=jax.random.key_data(k_next),
        pellets=jnp.asarray(_INITIAL_PELLETS),
        pellets_left=_i32(TOTAL_PELLETS),
        pacman=jnp.zeros((2,), jnp.int32),
        pacman_dir=_i32(LEFT),
        ghosts=jnp.zeros((NUM_GHOSTS, 2), jnp.int32),
        ghost_dir=jnp.zeros((NUM_GHOSTS,), jnp.int32),
        ghost_state=jnp.zeros((NUM_GHOSTS,), jnp.int32),
        ghost_release=jnp.zeros((NUM_GHOSTS,), jnp.int32),
        ghost_acc=jnp.zeros((NUM_GHOSTS,), jnp.int32),
        frightened_timer=_i32(0),
        combo=_i32(0),
        mode_step=_i32(0),
        score=_i32(0),
        lives=_i32(START_LIVES),
        level=_i32(1),
        step=_i32(0),
        since_pellet=_i32(0),
        terminated=jnp.asarray(False),
        truncated=jnp.asarray(False),
    )
    return _reset_actors(s, k_actors)


def upgrade_state_dict(state: dict) -> dict:
    """Serialized EnvState (flax state dict, any batch shape) from an older version -> current
    fields. Checkpoints store the self-play games in progress; since_pellet came later and
    starts at 0, as if Pac-Man had just eaten."""
    if "since_pellet" not in state and "step" in state:
        state = {**state, "since_pellet": np.zeros_like(np.asarray(state["step"]))}
    return state


def legal_actions(state: EnvState) -> jax.Array:
    idx = state.pacman[0] * W + state.pacman[1]
    return jnp.asarray(_NEIGHBOR)[idx] >= 0


def _collide(s: EnvState):
    """Resolve Pac-Man/ghost contacts on the same tile. Returns (state, reward, n_eaten, died)."""
    same = (s.ghosts[:, 0] == s.pacman[0]) & (s.ghosts[:, 1] == s.pacman[1])
    eat = same & (s.ghost_state == GHOST_FRIGHTENED)
    kill = same & (s.ghost_state == GHOST_NORMAL)
    eat_i = eat.astype(jnp.int32)
    rank = jnp.cumsum(eat_i) - eat_i  # order of eating within this check
    points = GHOST_POINTS * jnp.left_shift(1, jnp.minimum(s.combo + rank, COMBO_CAP))
    reward = jnp.sum(jnp.where(eat, points, 0))
    n_eaten = jnp.sum(eat_i)
    s = s.replace(
        ghosts=jnp.where(eat[:, None], _GHOST_RETURN, s.ghosts),
        ghost_state=jnp.where(eat, GHOST_HOUSE, s.ghost_state),
        ghost_dir=jnp.where(eat, LEFT, s.ghost_dir),
        ghost_release=jnp.where(eat, EATEN_RELEASE_DELAY, s.ghost_release),
        ghost_acc=jnp.where(eat, 0, s.ghost_acc),
        combo=s.combo + n_eaten,
    )
    return s, reward, n_eaten, jnp.any(kill)


def _ghost_targets(s: EnvState, chase) -> jax.Array:
    pac = s.pacman
    ahead = _dir_vec(s.pacman_dir)
    blinky = pac
    pinky = pac + 4 * ahead
    inky = 2 * (pac + 2 * ahead) - s.ghosts[0]
    clyde_d2 = jnp.sum((s.ghosts[3] - pac) ** 2)
    clyde = jnp.where(clyde_d2 > 64, pac, _SCATTER[3])
    chase_t = jnp.stack([blinky, pinky, inky, clyde])
    return jnp.where(chase, chase_t, _SCATTER)


def _ghost_phase(s: EnvState, key) -> EnvState:
    # Release timers.
    in_house = s.ghost_state == GHOST_HOUSE
    release = jnp.where(in_house, jnp.maximum(s.ghost_release - 1, 0), s.ghost_release)
    out = in_house & (release == 0)
    gstate = jnp.where(out, GHOST_NORMAL, s.ghost_state)
    ghosts = jnp.where(out[:, None], _GHOST_EXIT, s.ghosts)
    gdir = jnp.where(out, LEFT, s.ghost_dir)
    acc = jnp.where(out, 0, s.ghost_acc)

    # Scatter/chase schedule (paused while frightened); normal ghosts reverse on a switch.
    m0 = s.mode_step
    m1 = jnp.where(s.frightened_timer > 0, m0, jnp.minimum(m0 + 1, MODE_END))
    chase = _is_chase(m1)
    switched = _is_chase(m0) != chase
    gdir = jnp.where(switched & (gstate == GHOST_NORMAL), _reverse(gdir), gdir)
    s = s.replace(ghosts=ghosts, ghost_dir=gdir, ghost_state=gstate,
                  ghost_release=release, ghost_acc=acc, mode_step=m1)

    # Speed accumulators.
    active = gstate != GHOST_HOUSE
    frightened = gstate == GHOST_FRIGHTENED
    in_tunnel = (ghosts[:, 0] == maze.TUNNEL_ROW) & ((ghosts[:, 1] <= 5) | (ghosts[:, 1] >= 22))
    speed = jnp.where(frightened, SPEED_FRIGHTENED,
                      jnp.minimum(SPEED_NORMAL_BASE + s.level - 1, SPEED_NORMAL_MAX))
    speed = jnp.where(in_tunnel, jnp.minimum(speed, SPEED_TUNNEL), speed)
    acc = jnp.where(active, acc + speed, 0)
    move = acc >= SPEED_DEN
    acc = jnp.where(move, acc - SPEED_DEN, acc)

    # Direction choice: no walls/door, no reversing unless it is the only option.
    nbr = jnp.asarray(_NEIGHBOR)[ghosts[:, 0] * W + ghosts[:, 1]]  # [4, 4]
    ok = nbr >= 0
    allowed = ok & (_ACTS[None, :] != _reverse(gdir)[:, None])
    allowed = jnp.where(jnp.any(allowed, axis=1, keepdims=True), allowed, ok)
    target = _ghost_targets(s, chase)  # [4, 2]
    nxt = _flat_to_rc(nbr)  # [4, 4, 2]
    dist = jnp.sum((nxt - target[:, None, :]) ** 2, axis=-1)
    best = jnp.argmin(jnp.where(allowed, dist, _BIG), axis=1)  # ties -> up, left, down, right
    noise = jax.random.uniform(key, (NUM_GHOSTS, 4))
    rand = jnp.argmax(jnp.where(allowed, noise, -1.0), axis=1)
    choice = jnp.where(frightened, rand, best).astype(jnp.int32)
    new_flat = jnp.sum(jnp.where(_ACTS[None, :] == choice[:, None], nbr, 0), axis=1)
    ghosts = jnp.where(move[:, None], _flat_to_rc(new_flat), ghosts)
    gdir = jnp.where(move, choice, gdir)
    return s.replace(ghosts=ghosts, ghost_dir=gdir, ghost_acc=acc)


def _step_live(s: EnvState, action):
    key = jax.random.wrap_key_data(s.key)
    key, k_ghost, k_reset = jax.random.split(key, 3)
    s = s.replace(key=jax.random.key_data(key))
    a = jnp.clip(jnp.asarray(action, jnp.int32), 0, NUM_ACTIONS - 1)

    # 1) Pac-Man moves one tile if the chosen direction is open.
    pidx = s.pacman[0] * W + s.pacman[1]
    nbr = jnp.asarray(_NEIGHBOR)[pidx]  # [4]
    target = jnp.sum(jnp.where(_ACTS == a, nbr, 0))
    moved = target >= 0
    pidx = jnp.where(moved, target, pidx)
    s = s.replace(pacman=_flat_to_rc(pidx), pacman_dir=jnp.where(moved, a, s.pacman_dir))

    # 2) Eat (one-hot mask instead of scatter: cheap and vmap/GPU friendly).
    here = _FLAT_IDX == pidx
    tile = jnp.max(jnp.where(here, s.pellets, 0))
    ate_power = tile == 2
    pellets_eaten = (tile > 0).astype(jnp.int32)
    reward = jnp.where(tile == 1, 10, 0) + jnp.where(ate_power, 50, 0)
    scare = ate_power & (s.ghost_state != GHOST_HOUSE)
    s = s.replace(
        pellets=jnp.where(here, jnp.uint8(0), s.pellets),
        pellets_left=s.pellets_left - pellets_eaten,
        ghost_state=jnp.where(scare, GHOST_FRIGHTENED, s.ghost_state),
        ghost_dir=jnp.where(scare, _reverse(s.ghost_dir), s.ghost_dir),
        frightened_timer=jnp.where(ate_power, frightened_duration(s.level), s.frightened_timer),
        combo=jnp.where(ate_power, 0, s.combo),
    )

    # Eating the last pellet clears the level at once (the ghosts freeze, as in the arcade).
    cleared = s.pellets_left <= 0

    # 3) Collision after Pac-Man's move (walking into / crossing a ghost). Frightened ghosts
    # on the last pellet's tile are still eaten, but a normal one there cannot kill.
    s1, r1, n1, died1 = _collide(s)
    died1 = died1 & ~cleared

    # 4) Ghost phase + second collision check, then the frightened timer ticks.
    s2 = _ghost_phase(s1, k_ghost)
    s2, r2, n2, died2 = _collide(s2)
    timer = jnp.maximum(s2.frightened_timer - 1, 0)
    expired = (s2.frightened_timer > 0) & (timer == 0)
    s2 = s2.replace(
        frightened_timer=timer,
        ghost_state=jnp.where(expired & (s2.ghost_state == GHOST_FRIGHTENED),
                              GHOST_NORMAL, s2.ghost_state),
    )
    # A death in check 1 or a level clear ends the step: discard the ghost phase.
    skip = died1 | cleared
    s = jax.tree.map(lambda a1, a2: jnp.where(skip, a1, a2), s1, s2)
    died = died1 | (died2 & ~skip)
    reward = reward + r1 + jnp.where(skip, 0, r2)
    ghosts_eaten = n1 + jnp.where(skip, 0, n2)

    # 5) Death / level clear / truncation (a cleared step never has a death).
    lives = s.lives - died.astype(jnp.int32)
    game_over = died & (lives <= 0)
    s = s.replace(
        lives=lives,
        level=s.level + cleared.astype(jnp.int32),
        pellets=jnp.where(cleared, jnp.asarray(_INITIAL_PELLETS), s.pellets),
        pellets_left=jnp.where(cleared, TOTAL_PELLETS, s.pellets_left),
    )
    reset_actors = (died & ~game_over) | cleared
    s = jax.tree.map(lambda a1, a2: jnp.where(reset_actors, a1, a2), _reset_actors(s, k_reset), s)
    step_count = s.step + 1
    since_pellet = jnp.where(pellets_eaten > 0, 0, s.since_pellet + 1)
    stalled = (since_pellet >= STALL_STEPS) & ~game_over
    truncated = ((step_count >= MAX_STEPS) & ~game_over) | stalled
    terminated = game_over | truncated
    s = s.replace(score=s.score + reward, step=step_count, since_pellet=since_pellet,
                  terminated=terminated, truncated=truncated)
    info = StepInfo(
        reward=reward.astype(jnp.float32),
        died=died,
        terminated=terminated,
        truncated=truncated,
        stalled=stalled,
        level_cleared=cleared,
        pellets_eaten=pellets_eaten,
        ghosts_eaten=ghosts_eaten.astype(jnp.int32),
    )
    return s, info


def step(state: EnvState, action) -> tuple[EnvState, StepInfo]:
    """Advance one step. A terminated state is returned unchanged with reward 0."""
    new, info = _step_live(state, action)
    done = state.terminated
    new = jax.tree.map(lambda old, nw: jnp.where(done, old, nw), state, new)
    info = StepInfo(
        reward=jnp.where(done, 0.0, info.reward).astype(jnp.float32),
        died=info.died & ~done,
        terminated=info.terminated | done,
        truncated=jnp.where(done, state.truncated, info.truncated),
        stalled=jnp.where(done, state.truncated & (state.since_pellet >= STALL_STEPS), info.stalled),
        level_cleared=info.level_cleared & ~done,
        pellets_eaten=jnp.where(done, 0, info.pellets_eaten),
        ghosts_eaten=jnp.where(done, 0, info.ghosts_eaten),
    )
    return new, info


def observe(state: EnvState) -> jax.Array:
    """Float32 observation of shape OBS_SHAPE with values in [0, 1] (see module docstring)."""
    s = state
    f32 = jnp.float32
    pac = (_ROWS == s.pacman[0]) & (_COLS == s.pacman[1])
    at = (_ROWS[..., None] == s.ghosts[:, 0]) & (_COLS[..., None] == s.ghosts[:, 1])  # [H, W, 4]
    active = at & (s.ghost_state != GHOST_HOUSE)
    # Planes 9-13: identity-weighted share of the active ghosts on each tile (see docstring).
    # Sums of distinct powers of two are exact in f32, so a uniform tile gives exactly 1.
    wt = jnp.where(active, _GHOST_WEIGHTS, 0.0)  # [H, W, 4]
    total = jnp.sum(wt, axis=-1, keepdims=True)
    total = jnp.where(total > 0, total, 1.0)
    fright = jnp.sum(jnp.where(s.ghost_state == GHOST_FRIGHTENED, wt, 0.0), axis=-1, keepdims=True)
    heads = s.ghost_dir[:, None] == _ACTS[None, :]  # [4 ghosts, 4 dirs]
    heading = jnp.sum(jnp.where(heads, wt[..., :, None], 0.0), axis=2)  # [H, W, 4 dirs]
    spatial = jnp.concatenate([
        jnp.stack([jnp.asarray(_WALL_F), jnp.asarray(_DOOR_F),
                   (s.pellets == 1).astype(f32), (s.pellets == 2).astype(f32),
                   pac.astype(f32)], axis=-1),
        active.astype(f32),
        fright / total,
        heading / total,
    ], axis=-1)

    timer = s.frightened_timer
    scalars = jnp.concatenate([
        jnp.stack([
            timer / FRIGHT_BASE,
            ((timer > 0) & (timer < FLASH_THRESHOLD)).astype(f32),
            _is_chase(s.mode_step).astype(f32),
            jnp.minimum(s.mode_step, MODE_END) / MODE_END,
            s.lives / START_LIVES,
            (jnp.minimum(s.level, 8) - 1) / 7.0,
            0.0,  # reserved (was s.step / MAX_STEPS)
            s.pellets_left / TOTAL_PELLETS,
        ]).astype(f32),
        (s.pacman_dir == _ACTS).astype(f32),
        (jnp.where(s.ghost_state == GHOST_HOUSE, s.ghost_release, 0) / _RELEASE_NORM).astype(f32),
        (s.ghost_acc / SPEED_DEN).astype(f32),
        (jnp.minimum(s.combo, 4) / 4.0)[None].astype(f32),
    ])
    scalars = jnp.clip(scalars, 0.0, 1.0)
    planes = jnp.broadcast_to(scalars, (H, W, scalars.shape[0]))
    return jnp.concatenate([spatial, planes], axis=-1)


def render_fields(state: EnvState) -> dict:
    """Per-frame fields of the live segment protocol (dtype casting is done by the exporter)."""
    return {
        "pellets": state.pellets,
        "pacman": state.pacman,
        "pacman_dir": state.pacman_dir,
        "ghosts": state.ghosts,
        "ghost_dir": state.ghost_dir,
        "ghost_state": state.ghost_state,
        "frightened_timer": state.frightened_timer,
        "score": state.score,
        "lives": state.lives,
        "level": state.level,
        "step": state.step,
    }


def render_ascii(state: EnvState) -> str:
    """Debug rendering of a single (unbatched) state. Host-side, uses numpy."""
    pellets = np.asarray(state.pellets)
    grid = [list(row) for row in maze.LAYOUT]
    for r in range(H):
        for c in range(W):
            if grid[r][c] in ".o":
                grid[r][c] = " "
            if pellets[r, c] == 1:
                grid[r][c] = "."
            elif pellets[r, c] == 2:
                grid[r][c] = "o"
    ghosts = np.asarray(state.ghosts)
    gstate = np.asarray(state.ghost_state)
    for i, letter in enumerate("BPIC"):
        r, c = ghosts[i]
        if 0 <= r < H and 0 <= c < W:
            grid[r][c] = letter.lower() if gstate[i] == GHOST_FRIGHTENED else letter
    pr, pc = np.asarray(state.pacman)
    grid[pr][pc] = "^<v>"[int(state.pacman_dir)]
    mode = "chase" if bool(_is_chase(state.mode_step)) else "scatter"
    header = (f"score={int(state.score)} lives={int(state.lives)} level={int(state.level)} "
              f"step={int(state.step)} since_pellet={int(state.since_pellet)} "
              f"pellets_left={int(state.pellets_left)} mode={mode} "
              f"fright={int(state.frightened_timer)} combo={int(state.combo)} "
              f"ghost_state={gstate.tolist()} release={np.asarray(state.ghost_release).tolist()}"
              f"{' TERMINATED' if bool(state.terminated) else ''}"
              f"{' (truncated)' if bool(state.truncated) else ''}")
    return header + "\n" + "\n".join("".join(row) for row in grid)
