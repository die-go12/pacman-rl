"""Arcade-style rendering of one live game: maze, pellets, Pac-Man, ghosts, overlays, effects.

Static layers (neon double-line walls, pellets) are cached and patched incrementally; sprites
are pre-rendered supersampled for anti-aliasing, so a frame is mostly blits. Positions are
interpolated between frames (with tunnel wrap-around and ghost "half-speed" smoothing) and
nothing is interpolated across resets, deaths or discontinuities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pygame

from .charts import (INK, INK2, MUTED, PANEL, SERIES, WARNING, YELLOW, FontBook, blit_anchored, fmt_float,
                     fmt_int)
from .data import DIRS, Cursor, Frame, MazeInfo, Segment, Transition, TransitionEvents

Color = tuple[int, int, int]

WALL_CORE: Color = (72, 104, 255)
WALL_GLOW: Color = (26, 46, 210)
FLASH_CORE: Color = (255, 255, 255)
FLASH_GLOW: Color = (150, 160, 230)
DOOR: Color = (255, 184, 222)
PELLET: Color = (255, 190, 170)
PACMAN: Color = (255, 226, 0)
GHOST_COLORS: tuple[Color, ...] = ((255, 32, 32), (255, 184, 255), (0, 235, 255), (255, 184, 82))
FRIGHT_BODY: Color = (36, 52, 255)
FRIGHT_FACE: Color = (255, 190, 170)
FLASH_BODY: Color = (238, 238, 255)
FLASH_FACE: Color = (255, 30, 30)
PUPIL: Color = (30, 40, 230)
POLICY: Color = (110, 255, 170)  # MCTS policy arrows
PRIOR: Color = (230, 230, 240)  # network prior ticks
WARNING_INK: Color = WARNING
VALUE_POS: Color = SERIES[0]
VALUE_NEG: Color = (230, 103, 103)

DIR_GLYPHS = ("↑", "←", "↓", "→")
_NEIGH8 = ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1))  # N E S W NE SE SW NW
_SS = 4  # sprite supersampling factor


# ---------------------------------------------------------------------------
# Walls: per-tile analytic distance field to the arcade outline -> neon lines
# ---------------------------------------------------------------------------
def _seg_dist(X, Y, x0, y0, x1, y1):
    """Distance to an axis-aligned segment."""
    if y0 == y1:
        dx = np.maximum(np.maximum(x0 - X, X - x1), 0.0)
        return np.hypot(dx, Y - y0)
    dy = np.maximum(np.maximum(y0 - Y, Y - y1), 0.0)
    return np.hypot(X - x0, dy)


def _arc_dist(X, Y, cx, cy, r, sx, sy):
    """Distance to the quarter circle of radius r around (cx, cy) in quadrant (sx, sy)."""
    inside = ((X - cx) * sx >= 0) & ((Y - cy) * sy >= 0)
    d_arc = np.abs(np.hypot(X - cx, Y - cy) - r)
    d_end = np.minimum(np.hypot(X - (cx + sx * r), Y - cy), np.hypot(X - cx, Y - (cy + sy * r)))
    return np.where(inside, d_arc, d_end)


def _outline_distance(key: tuple[bool, ...], T: float, X, Y) -> Optional[np.ndarray]:
    n, e, s, w, ne, se, sw, nw = key
    d0, rc = T * 0.30, T * 0.20
    lo, hi = d0 + rc, T - d0 - rc
    dists = []
    if not n:
        dists.append(_seg_dist(X, Y, lo if not w else 0.0, d0, hi if not e else T, d0))
    if not s:
        dists.append(_seg_dist(X, Y, lo if not w else 0.0, T - d0, hi if not e else T, T - d0))
    if not w:
        dists.append(_seg_dist(X, Y, d0, lo if not n else 0.0, d0, hi if not s else T))
    if not e:
        dists.append(_seg_dist(X, Y, T - d0, lo if not n else 0.0, T - d0, hi if not s else T))
    # convex corners (both sides open): rounded arc joining the two side lines
    for open_a, open_b, cx, cy, sx, sy in ((not n, not e, hi, lo, 1, -1), (not s, not e, hi, hi, 1, 1),
                                           (not s, not w, lo, hi, -1, 1), (not n, not w, lo, lo, -1, -1)):
        if open_a and open_b:
            dists.append(_arc_dist(X, Y, cx, cy, rc, sx, sy))
    # concave corners (both sides wall, diagonal open): small arc around the tile corner
    for wall_a, wall_b, diag_open, cx, cy, sx, sy in ((n, e, not ne, T, 0.0, -1, 1), (s, e, not se, T, T, -1, -1),
                                                      (s, w, not sw, 0.0, T, 1, -1), (n, w, not nw, 0.0, 0.0, 1, 1)):
        if wall_a and wall_b and diag_open:
            dists.append(_arc_dist(X, Y, cx, cy, d0, sx, sy))
    if not dists:
        return None
    return np.minimum.reduce(dists) if len(dists) > 1 else dists[0]


def render_walls(maze: MazeInfo, T: int, core: Color = WALL_CORE, glow: Color = WALL_GLOW) -> pygame.Surface:
    """Neon outline of the maze at tile size T: double lines on 1-tile walls/border, rounded
    corners, ghost-house door. Size (W*T, H*T), opaque black background."""
    H, W = maze.H, maze.W
    wall = maze.wall
    side_rows = {r + dr for r in maze.tunnel_rows for dr in (-1, 1)}

    def is_wall(r: int, c: int) -> bool:
        if c < 0 or c >= W:
            return r in side_rows  # tunnel walls run off-screen like in the arcade
        if r < 0 or r >= H:
            return False
        return bool(wall[r, c])

    hw = max(0.55, T * 0.055)  # line half-width
    sigma = max(0.7, T * 0.10)  # glow falloff
    m = int(math.ceil(hw + 3.2 * sigma))
    size = T + 2 * m
    coords = np.arange(size, dtype=np.float32) - m + 0.5
    X, Y = np.meshgrid(coords, coords)  # [y, x]
    core_c = np.array(core, np.float32)
    glow_c = np.array(glow, np.float32)
    cache: dict[tuple[bool, ...], Optional[pygame.Surface]] = {}
    out = pygame.Surface((W * T, H * T))
    out.fill((0, 0, 0))
    for r in range(H):
        for c in range(W):
            if not wall[r, c]:
                continue
            key = tuple(is_wall(r + dr, c + dc) for dr, dc in _NEIGH8)
            if key not in cache:
                dist = _outline_distance(key, float(T), X, Y)
                if dist is None:
                    cache[key] = None
                else:
                    k = np.clip(hw + 0.5 - dist, 0.0, 1.0)[..., None]
                    g = (0.55 * np.exp(-np.maximum(dist - hw, 0.0) / sigma))[..., None]
                    rgb = np.clip(core_c * k + glow_c * g * (1.0 - k), 0, 255).astype(np.uint8)
                    cache[key] = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)))
            img = cache[key]
            if img is not None:
                out.blit(img, (c * T - m, r * T - m), special_flags=pygame.BLEND_RGB_MAX)
    # Ghost-house door: pink bar bridging the gap between the wall end caps.
    door_cells = np.argwhere(maze.door)
    if door_cells.size:
        bar_h = max(2, int(round(T * 0.18)))
        for row in np.unique(door_cells[:, 0]):
            cols = door_cells[door_cells[:, 0] == row][:, 1]
            x0 = int(cols.min() * T - T * 0.30)
            x1 = int((cols.max() + 1) * T + T * 0.30)
            pygame.draw.rect(out, DOOR, (x0, int(row * T + T / 2 - bar_h / 2), x1 - x0, bar_h))
    return out


# ---------------------------------------------------------------------------
# Sprites (supersampled, cached per tile size)
# ---------------------------------------------------------------------------
def _ss_canvas(size: int, transparent_rgb: Color) -> pygame.Surface:
    surf = pygame.Surface((size * _SS, size * _SS), pygame.SRCALPHA)
    surf.fill((*transparent_rgb, 0))  # same RGB as the sprite edge avoids dark fringes
    return surf


def _down(surf: pygame.Surface, size: int) -> pygame.Surface:
    return pygame.transform.smoothscale(surf, (size, size))


def _orient(right: pygame.Surface, d: int) -> pygame.Surface:
    if d == 0:
        return pygame.transform.rotate(right, 90)
    if d == 1:
        return pygame.transform.flip(right, True, False)
    if d == 2:
        return pygame.transform.rotate(right, -90)
    return right


class Sprites:
    """All animated sprites for one tile size."""

    MOUTH_STEPS = 9
    DEATH_STEPS = 14

    def __init__(self, T: int):
        self.T = T
        self.pac_d = T * 1.32
        self.ghost_d = T * 1.38
        self.size = int(math.ceil(max(self.pac_d, self.ghost_d))) + 2
        n = self.MOUTH_STEPS
        rights = [self._pacman(50.0 * k / (n - 1)) for k in range(n)]
        self.pacman = [[_orient(img, d) for img in rights] for d in range(4)]  # [dir][mouth]
        self.death = [_orient(self._pacman(45.0 + 135.0 * k / (self.DEATH_STEPS - 1)), 0) for k in range(self.DEATH_STEPS)]
        self.ghosts = [[self._ghost_body(col, f) for f in (0, 1)] for col in GHOST_COLORS]  # [ghost][frame]
        self.eyes = [self._eyes(d) for d in range(4)]
        self.fright = [[self._frightened(f, flash) for f in (0, 1)] for flash in (False, True)]  # [flash][frame]
        self.pellet = self._disc(max(1.2, T * 0.12), PELLET)
        self.power = self._disc(max(2.0, T * 0.38), PELLET)
        self.power_glow = self._glow(T * 0.75, PELLET)

    # Pac-Man facing right with the mouth half-opened by `mouth_deg` degrees.
    def _pacman(self, mouth_deg: float) -> pygame.Surface:
        size = self.size
        big = _ss_canvas(size, PACMAN)
        c = size * _SS / 2
        r = self.pac_d * _SS / 2
        if mouth_deg < 0.5:
            pygame.draw.circle(big, PACMAN, (c, c), r)
        elif mouth_deg < 179.5:
            a0 = math.radians(mouth_deg)
            pts = [(c - r * 0.12, c)]
            steps = 64
            for k in range(steps + 1):
                a = a0 + (2 * math.pi - 2 * a0) * k / steps
                pts.append((c + r * math.cos(a), c - r * math.sin(a)))
            pygame.draw.polygon(big, PACMAN, pts)
        return _down(big, size)

    def _ghost_shape(self, big: pygame.Surface, color: Color, frame: int) -> tuple[float, float, float]:
        size = self.size
        c = size * _SS / 2
        d = self.ghost_d * _SS
        r = d / 2
        top = c - d / 2
        cy = top + r
        bottom = top + d * 0.98
        skirt = d * 0.17
        pygame.draw.circle(big, color, (c, cy), r)
        pygame.draw.rect(big, color, pygame.Rect(int(c - r), int(cy), int(2 * r) + 1, int(bottom - skirt - cy) + 1))
        bumps = 4
        pts = [(c + r, bottom - skirt), (c - r, bottom - skirt)]
        for k in range(bumps * 2 + 1):
            x = c - r + 2 * r * k / (bumps * 2)
            y = bottom if (k + frame) % 2 == 0 else bottom - skirt
            pts.append((x, y))
        pygame.draw.polygon(big, color, pts)
        return c, cy, d

    def _ghost_body(self, color: Color, frame: int) -> pygame.Surface:
        big = _ss_canvas(self.size, color)
        self._ghost_shape(big, color, frame)
        return _down(big, self.size)

    def _eyes(self, direction: int) -> pygame.Surface:
        size = self.size
        big = _ss_canvas(size, (255, 255, 255))
        c = size * _SS / 2
        d = self.ghost_d * _SS
        cy = c - d / 2 + d * 0.42
        dx, dy = DIRS[direction][1], DIRS[direction][0]
        ew, eh = d * 0.26, d * 0.32
        for side in (-1, 1):
            ex = c + side * d * 0.2 + dx * d * 0.05
            ey = cy + dy * d * 0.05
            pygame.draw.ellipse(big, (255, 255, 255), pygame.Rect(int(ex - ew / 2), int(ey - eh / 2), int(ew), int(eh)))
            pygame.draw.circle(big, PUPIL, (ex + dx * d * 0.07, ey + dy * d * 0.08), d * 0.075)
        return _down(big, size)

    def _frightened(self, frame: int, flash: bool) -> pygame.Surface:
        body = FLASH_BODY if flash else FRIGHT_BODY
        face = FLASH_FACE if flash else FRIGHT_FACE
        big = _ss_canvas(self.size, body)
        c, cy, d = self._ghost_shape(big, body, frame)
        es = d * 0.13
        for side in (-1, 1):
            pygame.draw.rect(big, face, pygame.Rect(int(c + side * d * 0.17 - es / 2), int(cy - es / 2), int(es), int(es)))
        my = cy + d * 0.3
        pts = []
        for k in range(9):
            x = c - d * 0.32 + d * 0.64 * k / 8
            pts.append((x, my + (d * 0.05 if k % 2 else -d * 0.05)))
        pygame.draw.lines(big, face, False, pts, max(2, int(d * 0.045)))
        return _down(big, self.size)

    @staticmethod
    def _disc(radius: float, color: Color) -> pygame.Surface:
        size = int(math.ceil(radius * 2)) + 2
        big = _ss_canvas(size, color)
        pygame.draw.circle(big, color, (size * _SS / 2, size * _SS / 2), radius * _SS)
        return _down(big, size)

    @staticmethod
    def _glow(radius: float, color: Color) -> pygame.Surface:
        size = int(math.ceil(radius * 2)) + 2
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
        d = np.hypot(xx - size / 2, yy - size / 2) / max(radius, 1e-3)
        alpha = (np.clip(1.0 - d, 0, 1) ** 2 * 120).astype(np.uint8)
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        surf.fill((*color, 0))
        pygame.surfarray.pixels_alpha(surf)[:] = alpha.T
        return surf


_SPRITE_CACHE: dict[int, Sprites] = {}
_WALL_CACHE: dict[tuple, pygame.Surface] = {}


def get_sprites(T: int) -> Sprites:
    sp = _SPRITE_CACHE.get(T)
    if sp is None:
        sp = _SPRITE_CACHE[T] = Sprites(T)
    return sp


def get_walls(maze: MazeInfo, T: int, flash: bool = False) -> pygame.Surface:
    key = (id(maze), T, flash)
    surf = _WALL_CACHE.get(key)
    if surf is None:
        surf = render_walls(maze, T, FLASH_CORE if flash else WALL_CORE, FLASH_GLOW if flash else WALL_GLOW)
        if pygame.display.get_init() and pygame.display.get_surface() is not None:
            surf = surf.convert()
        _WALL_CACHE[key] = surf
    return surf


# ---------------------------------------------------------------------------
# Interpolation helpers
# ---------------------------------------------------------------------------
def _step_kind(a: tuple[int, int], b: tuple[int, int], width: int) -> str:
    dr, dc = b[0] - a[0], b[1] - a[1]
    if dr == 0 and dc == 0:
        return "stay"
    if abs(dr) + abs(dc) == 1:
        return "move"
    if dr == 0 and abs(dc) == width - 1:
        return "wrap"
    return "jump"


def _lerp(a: tuple[int, int], b: tuple[int, int], f: float, width: int) -> tuple[float, float]:
    kind = _step_kind(a, b, width)
    if kind == "move":
        return a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
    if kind == "wrap":  # 0 -> W-1 means moving left through the tunnel
        return float(a[0]), a[1] + (-1.0 if b[1] > a[1] else 1.0) * f
    if kind == "jump":
        return (float(b[0]), float(b[1])) if f >= 0.5 else (float(a[0]), float(a[1]))
    return float(a[0]), float(a[1])


def _move_dir(a: tuple[int, int], b: tuple[int, int], width: int) -> Optional[int]:
    kind = _step_kind(a, b, width)
    if kind == "move":
        return DIRS.index((b[0] - a[0], b[1] - a[1]))
    if kind == "wrap":
        return 1 if b[1] > a[1] else 3
    return None


def _pos(seg: Segment, g: int, t: int) -> tuple[int, int]:
    p = seg.pacman[g, t]
    return int(p[0]), int(p[1])


def _gpos(seg: Segment, g: int, t: int, i: int) -> tuple[int, int]:
    p = seg.ghosts[g, t, i]
    return int(p[0]), int(p[1])


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------
@dataclass
class _Popup:
    surf: pygame.Surface
    row: float
    col: float
    t0: float
    dur: float


@dataclass
class _DeathFx:
    row: float
    col: float
    t0: float
    dur: float


@dataclass
class _Freeze:
    frame: Frame
    kind: str  # death | gameover | level | truncated
    t0: float
    dur: float
    pac: tuple[float, float]


# ---------------------------------------------------------------------------
# Game view
# ---------------------------------------------------------------------------
class GameView:
    """Renders game `index` of the live segments inside `rect` (big or mini variant)."""

    def __init__(self, fonts: FontBook, scale: float, index: int, mini: bool):
        self.fonts = fonts
        self.scale = scale
        self.index = index
        self.mini = mini
        self.maze: Optional[MazeInfo] = None
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.T = 0
        self._layer: Optional[pygame.Surface] = None
        self._grid: Optional[np.ndarray] = None
        self._overlay: Optional[pygame.Surface] = None
        self.reset()

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.scale)))

    # -- geometry ----------------------------------------------------------------------
    @staticmethod
    def chrome(scale: float, mini: bool) -> dict:
        """Pixel sizes of the non-maze parts of the view (shared with the app's layout)."""
        p = lambda v: max(1, int(round(v * scale)))  # noqa: E731
        if mini:
            return {"pad": p(10), "top": p(40), "bottom": 0, "meter": 0, "meter_gap": 0}
        return {"pad": p(16), "top": p(70), "bottom": p(118), "meter": p(80), "meter_gap": p(8)}

    @classmethod
    def tile_for(cls, width: int, height: int, scale: float, mini: bool, rows: int = 31, cols: int = 28) -> int:
        ch = cls.chrome(scale, mini)
        avail_h = height - 2 * ch["pad"] - ch["top"] - ch["bottom"]
        avail_w = width - 2 * ch["pad"] - ch["meter"] - ch["meter_gap"]
        return max(3, min(avail_h // rows, avail_w // cols))

    @classmethod
    def width_for_tile(cls, T: int, scale: float, mini: bool, cols: int = 28) -> int:
        ch = cls.chrome(scale, mini)
        return T * cols + 2 * ch["pad"] + ch["meter"] + ch["meter_gap"]

    def set_maze(self, maze: MazeInfo) -> None:
        if maze is not self.maze:
            self.maze = maze
            self._layer = None
            self._grid = None
            self._relayout()

    def set_rect(self, rect: pygame.Rect) -> None:
        if rect != self.rect:
            self.rect = pygame.Rect(rect)
            self._relayout()

    def _relayout(self) -> None:
        if self.maze is None or self.rect.width <= 0:
            return
        ch = self.chrome(self.scale, self.mini)
        H, W = self.maze.H, self.maze.W
        self.T = self.tile_for(self.rect.width, self.rect.height, self.scale, self.mini, H, W)
        mw, mh = self.T * W, self.T * H
        content_w = mw + ch["meter"] + ch["meter_gap"]
        x0 = self.rect.left + (self.rect.width - content_w) // 2
        y0 = self.rect.top + ch["pad"] + ch["top"]
        y0 += max(0, (self.rect.height - 2 * ch["pad"] - ch["top"] - ch["bottom"] - mh) // 2)
        self.maze_rect = pygame.Rect(x0, y0, mw, mh)
        self.top_rect = pygame.Rect(x0, y0 - ch["top"], content_w, ch["top"])
        self.bottom_rect = pygame.Rect(x0, self.maze_rect.bottom, content_w, ch["bottom"])
        self.meter_rect = pygame.Rect(self.maze_rect.right + ch["meter_gap"], y0 + self.px(36), ch["meter"],
                                      mh - self.px(84)) if not self.mini else pygame.Rect(0, 0, 0, 0)
        self.sprites = get_sprites(self.T)
        self._layer = None
        self._grid = None
        self._overlay = None

    def reset(self) -> None:
        self._popups: list[_Popup] = []
        self._deaths: list[_DeathFx] = []
        self._freeze: Optional[_Freeze] = None
        self._flash_until = 0.0
        self._banner: Optional[tuple[list[str], float, float, Color]] = None
        self._chomp = 0.0
        self._last_pac: Optional[tuple[float, float]] = None
        self._pac_dir = 1
        self._spread: dict[int, tuple[int, int]] = {}
        self._value_range = 5.0
        self._values: list[float] = []
        self._value_key: Optional[tuple[int, int]] = None

    # -- static layer --------------------------------------------------------------------
    def _ensure_layer(self, grid: np.ndarray) -> None:
        T = self.T
        walls = get_walls(self.maze, T)
        if self._layer is None or self._grid is None or self._grid.shape != grid.shape:
            self._layer = walls.copy()
            self._grid = np.zeros_like(grid)
            changed = np.argwhere(grid == 1)
        else:
            diff = np.argwhere(grid != self._grid)
            if diff.shape[0] > 60:
                self._layer.blit(walls, (0, 0))
                changed = np.argwhere(grid == 1)
            else:
                changed = diff
                for r, c in diff:
                    rect = pygame.Rect(int(c) * T, int(r) * T, T, T)
                    self._layer.blit(walls, rect, rect)
        pel = self.sprites.pellet
        off = (T - pel.get_width()) / 2
        for r, c in changed:
            if grid[r, c] == 1:
                self._layer.blit(pel, (int(c) * T + off, int(r) * T + off))
        self._grid = grid.copy()

    def _tile_center(self, row: float, col: float) -> tuple[float, float]:
        T = self.T
        return self.maze_rect.left + (col + 0.5) * T, self.maze_rect.top + (row + 0.5) * T

    def _blit_entity(self, surf: pygame.Surface, img: pygame.Surface, row: float, col: float, dy: float = 0.0) -> None:
        """Blits a sprite centered on a (fractional) tile, wrapping through the tunnel edges."""
        cx, cy = self._tile_center(row, col)
        w, h = img.get_size()
        W = self.maze.W
        clip = surf.get_clip()
        surf.set_clip(self.maze_rect.clip(clip))  # sprites never leak outside the maze
        surf.blit(img, (round(cx - w / 2), round(cy - h / 2 + dy)))
        if col < 0.6:
            surf.blit(img, (round(cx + W * self.T - w / 2), round(cy - h / 2 + dy)))
        elif col > W - 1.6:
            surf.blit(img, (round(cx - W * self.T - w / 2), round(cy - h / 2 + dy)))
        surf.set_clip(clip)

    # -- events --------------------------------------------------------------------------
    def on_transition(self, tr: Transition, ev: TransitionEvents, now: float, hold: float) -> None:
        g = self.index
        seg, t = tr.frm.seg, tr.frm.t
        if g >= seg.G or not ev.any or self.maze is None:
            return
        pac = _pos(seg, g, t)
        if ev.game_over or ev.truncated:
            score = int(seg.score[g, t] + seg.reward[g, t])
            if ev.stalled:
                lines = ["SIN COMER", f"{fmt_int(score)} puntos"]
            elif ev.truncated:
                lines = ["LÍMITE DE PASOS", f"{fmt_int(score)} puntos"]
            else:
                lines = ["FIN DE LA PARTIDA", f"{fmt_int(score)} puntos"]
            if self.mini:
                lines = ["FIN" if ev.game_over else ("SIN COMER" if ev.stalled else "LÍMITE"), fmt_int(score)]
            dur = hold if hold > 0 else 1.6
            self._banner = (lines, now, dur, YELLOW if ev.truncated else (255, 90, 90))
        elif ev.level_up and tr.to is not None:
            lvl = int(tr.to.seg.level[g, tr.to.t])
            dur = hold if hold > 0 else 1.4
            self._banner = ([f"¡NIVEL {lvl}!"] if not self.mini else [f"NIVEL {lvl}"], now, dur, YELLOW)
            self._flash_until = now + dur
        if hold > 0 and (ev.died or ev.level_up or ev.truncated):
            kind = "level" if ev.level_up else ("truncated" if ev.truncated else ("gameover" if ev.game_over else "death"))
            self._freeze = _Freeze(tr.frm, kind, now, hold, (float(pac[0]), float(pac[1])))
        elif ev.died:
            self._deaths.append(_DeathFx(float(pac[0]), float(pac[1]), now, 0.9))
        for i, pts in ev.ghosts_eaten:
            gr, gc = _gpos(seg, g, t, i)
            size = self.px(20) if self.mini else max(self.px(26), int(self.T * 0.8))
            text = self.fonts.text(f"+{pts}" if self.mini else str(pts), size, (0, 235, 255), "bold")
            self._popups.append(_Popup(text, (gr + pac[0]) / 2, (gc + pac[1]) / 2, now, 1.1))

    # -- drawing ---------------------------------------------------------------------------
    def draw(self, surf: pygame.Surface, cursor: Optional[Cursor], now: float, info: dict,
             background: Optional[pygame.Surface] = None) -> pygame.Rect:
        """Redraws the whole view rect (`background` holds the card frame to restore)."""
        if self.maze is None or self.T <= 0:
            return self.rect
        g = self.index
        clip = surf.get_clip()
        surf.set_clip(self.rect)
        if background is not None:
            surf.blit(background, self.rect, self.rect)
        else:
            surf.fill(PANEL, self.rect)
        try:
            freeze = self._freeze if (self._freeze and now < self._freeze.t0 + self._freeze.dur) else None
            self._freeze = freeze
            if cursor is None:
                self._draw_idle(surf, now, info)
            elif g >= cursor.cur.seg.G:  # trainer exports fewer games than we have views
                self._draw_idle(surf, now, {"idle_message": "Juego no exportado",
                                            "idle_detail": ["Aumenta export_games en el entrenador."]})
            elif freeze is not None:
                self._draw_frozen(surf, freeze, now, info)
            else:
                self._draw_live(surf, cursor, now, info)
            self._draw_effects(surf, now)
        finally:
            surf.set_clip(clip)
        return self.rect

    def _draw_idle(self, surf: pygame.Surface, now: float, info: dict) -> None:
        self._ensure_layer(self.maze.pellets)
        surf.blit(self._layer, self.maze_rect)
        self._draw_power(surf, self.maze.pellets, now)
        for i, (gr, gc) in enumerate(self.maze.ghost_starts[:4]):  # cast waiting at the start tiles
            dy = math.sin(now * 5.0 + i * 1.7) * self.T * 0.18 if i else 0.0
            for img in self._ghost_sprite(i, 1, 0, 1 if i == 0 else 0, now):
                self._blit_entity(surf, img, float(gr), float(gc), dy)
        pr, pc = self.maze.pacman_start
        self._blit_entity(surf, self.sprites.pacman[1][Sprites.MOUTH_STEPS // 2], float(pr), float(pc))
        msg = info.get("idle_message") or "Esperando partidas…"
        if self.mini:
            title = f"Juego {self.index + 1}"
            surf.blit(self.fonts.text(title, self.px(22), INK2, "bold"), (self.top_rect.left, self.top_rect.top + self.px(8)))
        self._draw_center_box(surf, [msg] + list(info.get("idle_detail", []) if not self.mini else []), now,
                              spinner=bool(info.get("spinner")))

    def _draw_center_box(self, surf: pygame.Surface, lines: list[str], now: float, spinner: bool = False,
                         color: Color = INK, alpha: int = 200) -> None:
        if not lines:
            return
        size0 = self.px(24) if self.mini else max(self.px(30), int(self.T * 1.05))
        size1 = self.px(18) if self.mini else self.px(24)
        max_w = self.maze_rect.width - self.px(40)
        surfs = [self.fonts.fit(lines[0], size0, color, max_w, "bold")]
        surfs += [self.fonts.fit(text, size1, INK2, max_w) for text in lines[1:]]
        spin_r = self.px(16) if (spinner and not self.mini) else 0
        gap = self.px(8)
        h = sum(s.get_height() for s in surfs) + gap * (len(surfs) - 1) + (2 * spin_r + gap if spin_r else 0)
        w = max(s.get_width() for s in surfs)
        box = pygame.Rect(0, 0, w + self.px(48), h + self.px(36))
        box.center = self.maze_rect.center
        shade = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(shade, (4, 5, 12, alpha), shade.get_rect(), border_radius=self.px(14))
        pygame.draw.rect(shade, (60, 70, 120, 230), shade.get_rect(), width=max(1, self.px(2)), border_radius=self.px(14))
        surf.blit(shade, box)
        y = box.top + self.px(18)
        if spin_r:
            cx, cy = box.centerx, y + spin_r
            for k in range(10):
                a = now * 5.0 + k * (2 * math.pi / 10)
                shade_k = int(60 + 195 * (k / 9))
                pygame.draw.circle(surf, (shade_k, shade_k * 214 // 255, 10),
                                   (cx + spin_r * math.cos(a), cy + spin_r * math.sin(a)), max(2, self.px(3)))
            y += 2 * spin_r + gap
        for s in surfs:
            blit_anchored(surf, s, (box.centerx, y), "midtop")
            y += s.get_height() + gap

    def _draw_power(self, surf: pygame.Surface, grid: np.ndarray, now: float) -> None:
        cells = np.argwhere(grid == 2)
        if not cells.size:
            return
        pulse = 0.5 + 0.5 * math.sin(now * 2 * math.pi * 1.6)
        if pulse < 0.18:
            return  # blink off, arcade style
        sp = self.sprites
        for r, c in cells:
            cx, cy = self._tile_center(float(r), float(c))
            gw = sp.power_glow
            gw.set_alpha(int(110 + 145 * pulse))
            surf.blit(gw, (cx - gw.get_width() / 2, cy - gw.get_height() / 2))
            p = sp.power
            surf.blit(p, (cx - p.get_width() / 2, cy - p.get_height() / 2))

    def _ghost_sprite(self, i: int, state: int, fr_timer: int, direction: int, now: float) -> list[pygame.Surface]:
        sp = self.sprites
        frame = int(now * 7.0) % 2
        if state == 2:
            flash = 0 < fr_timer < 10 and int(now * 6.0) % 2 == 1
            return [sp.fright[1 if flash else 0][frame]]
        return [sp.ghosts[i % 4][frame], sp.eyes[direction % 4]]

    def _ghost_positions(self, cursor: Cursor, g: int) -> list[tuple[float, float, int, int]]:
        """(row, col, eye direction, state) per ghost with half-speed smoothing."""
        cur, nxt, prev, nxt2 = cursor.cur, cursor.nxt, cursor.prev, cursor.nxt2
        f = cursor.frac
        W = self.maze.W
        out = []
        cur_key = (id(cur.seg), cur.t)
        for i in range(4):
            a = _gpos(cur.seg, g, cur.t, i)
            st_a = int(cur.seg.ghost_state[g, cur.t, i])
            direction = int(cur.seg.ghost_dir[g, cur.t, i])
            pos = (float(a[0]), float(a[1]))
            state = st_a
            if nxt is not None:
                b = _gpos(nxt.seg, g, nxt.t, i)
                st_b = int(nxt.seg.ghost_state[g, nxt.t, i])
                kind = _step_kind(a, b, W)
                if f >= 0.5:
                    state = st_b
                if kind in ("move", "wrap"):
                    md = _move_dir(a, b, W)
                    direction = md if md is not None else direction
                    spread = prev is not None and self._spread.get(i) == (id(prev.seg), prev.t)
                    pos = _lerp(a, b, 0.5 + 0.5 * f if spread else f, W)
                elif kind == "stay" and st_a != 0 and nxt2 is not None:
                    c = _gpos(nxt2.seg, g, nxt2.t, i)
                    if _step_kind(b, c, W) in ("move", "wrap") and int(nxt2.seg.ghost_state[g, nxt2.t, i]) != 0:
                        pos = _lerp(b, c, 0.5 * f, W)
                        md = _move_dir(b, c, W)
                        direction = md if md is not None else direction
                        self._spread[i] = cur_key
                elif kind == "jump":
                    pos = _lerp(a, b, f, W)
            out.append((pos[0], pos[1], direction, state))
        return out

    def _draw_live(self, surf: pygame.Surface, cursor: Cursor, now: float, info: dict) -> None:
        g = self.index
        cur, nxt = cursor.cur, cursor.nxt
        f = cursor.frac
        W = self.maze.W
        show = nxt if (nxt is not None and f >= 0.5) else cur  # discrete state switches mid-step
        grid = show.seg.pellets[g, show.t]
        flashing = now < self._flash_until and int(now * 5) % 2 == 0
        self._ensure_layer(grid)
        surf.blit(get_walls(self.maze, self.T, True) if flashing else self._layer, self.maze_rect)
        self._draw_power(surf, grid, now)

        # Pac-Man
        a = _pos(cur.seg, g, cur.t)
        b = _pos(nxt.seg, g, nxt.t) if nxt is not None else a
        prow, pcol = _lerp(a, b, f, W)
        md = _move_dir(a, b, W)
        if md is not None:
            self._pac_dir = md
        elif _step_kind(a, b, W) != "stay":
            self._pac_dir = int(nxt.seg.pacman_dir[g, nxt.t]) if nxt is not None else int(cur.seg.pacman_dir[g, cur.t])
        elif self._last_pac is None:
            self._pac_dir = int(cur.seg.pacman_dir[g, cur.t]) % 4
        if self._last_pac is not None:
            moved = abs(prow - self._last_pac[0]) + abs(pcol - self._last_pac[1])
            if moved < 1.5:
                self._chomp += min(moved * math.pi, 0.55)
        self._last_pac = (prow, pcol)

        # Ghosts (drawn under Pac-Man, like the arcade)
        frt = int(show.seg.frightened_timer[g, show.t])
        for i, (gr, gc, gd, gs) in enumerate(self._ghost_positions(cursor, g)):
            dy = math.sin(now * 5.0 + i * 1.7) * self.T * 0.18 if gs == 0 else 0.0
            for img in self._ghost_sprite(i, gs, frt, gd, now):
                self._blit_entity(surf, img, gr, gc, dy)

        mouth = abs(math.sin(self._chomp))
        k = int(round(mouth * (Sprites.MOUTH_STEPS - 1)))
        self._blit_entity(surf, self.sprites.pacman[self._pac_dir % 4][k], prow, pcol)

        if not self.mini:
            self._draw_policy(surf, cur, g, prow, pcol)
        self._draw_hud(surf, show, cur, g, now, info)

    def _draw_frozen(self, surf: pygame.Surface, fz: _Freeze, now: float, info: dict) -> None:
        g = self.index
        seg, t = fz.frame.seg, fz.frame.t
        elapsed = now - fz.t0
        grid = seg.pellets[g, t]
        if fz.kind == "level":
            grid = np.zeros_like(grid)
            flashing = int(elapsed * 5) % 2 == 0 and elapsed > 0.35
            surf.blit(get_walls(self.maze, self.T, flashing), self.maze_rect)
        else:
            self._ensure_layer(grid)
            surf.blit(self._layer, self.maze_rect)
            self._draw_power(surf, grid, now)
        hide_ghosts = fz.kind == "level" or (fz.kind in ("death", "gameover") and elapsed > 0.3)
        if not hide_ghosts:
            frt = int(seg.frightened_timer[g, t])
            for i in range(4):
                gr, gc = _gpos(seg, g, t, i)
                gs = int(seg.ghost_state[g, t, i])
                for img in self._ghost_sprite(i, gs, frt, int(seg.ghost_dir[g, t, i]), now):
                    self._blit_entity(surf, img, float(gr), float(gc))
        prow, pcol = fz.pac
        if fz.kind in ("death", "gameover") and elapsed > 0.3:
            p = min(1.0, (elapsed - 0.3) / max(0.2, fz.dur * 0.6))
            k = min(Sprites.DEATH_STEPS - 1, int(p * Sprites.DEATH_STEPS))
            self._blit_entity(surf, self.sprites.death[k], prow, pcol)
        else:
            self._blit_entity(surf, self.sprites.pacman[self._pac_dir % 4][Sprites.MOUTH_STEPS // 2], prow, pcol)
        if fz.kind == "death" and not self.mini:
            self._draw_center_box(surf, ["¡ATRAPADO!", f"vidas restantes: {max(0, int(seg.lives[g, t]) - 1)}"], now,
                                  color=(255, 110, 110), alpha=150)
        self._draw_hud(surf, fz.frame, fz.frame, g, now, info)

    def _draw_effects(self, surf: pygame.Surface, now: float) -> None:
        if self.maze is None:
            return
        self._popups = [p for p in self._popups if now < p.t0 + p.dur]
        for p in self._popups:
            k = (now - p.t0) / p.dur
            img = p.surf.copy()
            img.set_alpha(int(255 * (1.0 - k * k)))
            cx, cy = self._tile_center(p.row - 0.9 * k, p.col)
            surf.blit(img, (cx - img.get_width() / 2, cy - img.get_height() / 2))
        self._deaths = [d for d in self._deaths if now < d.t0 + d.dur]
        for d in self._deaths:
            k = min(Sprites.DEATH_STEPS - 1, int((now - d.t0) / d.dur * Sprites.DEATH_STEPS))
            self._blit_entity(surf, self.sprites.death[k], d.row, d.col)
        if self._banner is not None:
            lines, t0, dur, color = self._banner
            if now >= t0 + dur:
                self._banner = None
            else:
                self._draw_center_box(surf, lines, now, color=color, alpha=185)

    # -- overlays -----------------------------------------------------------------------------
    def _draw_policy(self, surf: pygame.Surface, fr: Frame, g: int, prow: float, pcol: float) -> None:
        """MCTS policy arrows around Pac-Man (length ~ visit share) + network prior ticks."""
        seg, t = fr.seg, fr.t
        policy = seg.policy[g, t]
        prior = seg.prior[g, t]
        legal = seg.legal[g, t]
        if not np.isfinite(policy).all() or policy.sum() <= 0:
            return
        T = self.T
        span = int(T * 6)
        if self._overlay is None or self._overlay.get_width() != span:
            self._overlay = pygame.Surface((span, span), pygame.SRCALPHA)
        ov = self._overlay
        ov.fill((0, 0, 0, 0))
        c = span / 2
        chosen = int(seg.action[g, t])
        r0 = T * 0.78
        shaft = max(2.0, T * 0.2)
        head = max(4.0, T * 0.5)
        for a in range(4):
            if not legal[a]:
                continue
            p = float(policy[a])
            dy, dx = DIRS[a]
            px_, py_ = -dy, dx  # perpendicular
            if p >= 0.02:
                length = T * (0.35 + 2.0 * p)
                base = r0
                tip = r0 + length
                neck = tip - head
                hw = shaft / 2
                pts = [
                    (c + dx * base + px_ * hw, c + dy * base + py_ * hw),
                    (c + dx * neck + px_ * hw, c + dy * neck + py_ * hw),
                    (c + dx * neck + px_ * head * 0.62, c + dy * neck + py_ * head * 0.62),
                    (c + dx * tip, c + dy * tip),
                    (c + dx * neck - px_ * head * 0.62, c + dy * neck - py_ * head * 0.62),
                    (c + dx * neck - px_ * hw, c + dy * neck - py_ * hw),
                    (c + dx * base - px_ * hw, c + dy * base - py_ * hw),
                ]
                alpha = int(110 + 145 * min(1.0, p * 1.4))
                pygame.draw.polygon(ov, (*POLICY, alpha), pts)
                if a == chosen:
                    pygame.draw.polygon(ov, (255, 255, 255, 235), pts, max(1, int(T * 0.06)))
            q = float(prior[a]) if np.isfinite(prior[a]) else 0.0
            if q >= 0.02:
                d = r0 + T * (0.35 + 2.0 * q)
                tw = T * 0.3
                pygame.draw.line(ov, (*PRIOR, 220), (c + dx * d + px_ * tw, c + dy * d + py_ * tw),
                                 (c + dx * d - px_ * tw, c + dy * d - py_ * tw), max(2, int(T * 0.09)))
        cx, cy = self._tile_center(prow, pcol)
        clip = surf.get_clip()
        surf.set_clip(self.maze_rect.clip(clip))
        surf.blit(ov, (cx - c, cy - c))
        surf.set_clip(clip)

    def _lives_icons(self, surf: pygame.Surface, lives: int, right: int, cy: int, size: int) -> int:
        icon = self.sprites.pacman[1][Sprites.MOUTH_STEPS // 2]
        if icon.get_width() != size:
            icon = pygame.transform.smoothscale(icon, (size, size))
        x = right
        for _ in range(max(0, min(lives, 6))):
            x -= size
            surf.blit(icon, (x, cy - size // 2))
            x -= max(2, size // 5)
        return x

    def _mini_lives(self, surf: pygame.Surface, lives: int, right: int, cy: int, room: int) -> int:
        """Lives of a mini board within `room` px left of `right`: icons, smaller icons, one icon
        + "×N", else none. Returns the new right edge."""
        n = max(0, min(lives, 6))
        for size in (self.px(18), self.px(14)):
            if n * (size + max(2, size // 5)) <= room:
                return self._lives_icons(surf, lives, right, cy, size)
        size = self.px(14)
        count = self.fonts.text(f"×{n}", self.px(15), INK2, "bold")
        if n == 0 or size + self.px(2) + count.get_width() + max(2, size // 5) > room:
            return right
        blit_anchored(surf, count, (right, cy), "midright")
        return self._lives_icons(surf, 1, right - count.get_width() - self.px(2), cy, size)

    def _draw_hud(self, surf: pygame.Surface, show: Frame, cur: Frame, g: int, now: float, info: dict) -> None:
        seg, t = show.seg, show.t
        score = int(seg.score[g, t])
        lives = int(seg.lives[g, t])
        level = int(seg.level[g, t])
        fonts, px = self.fonts, self.px
        top = self.top_rect
        if self.mini:
            cy = top.top + px(20)
            label = fonts.text(f"Juego {self.index + 1}", px(22), INK2, "bold")
            blit_anchored(surf, label, (top.left, cy), "midleft")
            score_s = fonts.text(fmt_int(score), px(24), INK, "bold")
            lvl = fonts.text(f"Nv {level}", px(20), MUTED)
            x = top.left + label.get_width() + px(10)
            # The level always shows: the lives give way (a row of icons, else one icon + "×N").
            room = top.right - (x + lvl.get_width() + px(8)) - score_s.get_width() - px(8)
            right = self._mini_lives(surf, lives, top.right, cy, room)
            blit_anchored(surf, score_s, (right - px(8), cy), "midright")
            if x + lvl.get_width() + px(8) <= right - px(8) - score_s.get_width():  # = room used exactly
                blit_anchored(surf, lvl, (x, cy), "midleft")
            return

        # Top HUD: score | record | level + lives
        cy = top.top + top.height // 2 - px(4)
        lab = fonts.text("PUNTOS", px(20), MUTED, "bold")
        blit_anchored(surf, lab, (top.left, cy), "midleft")
        blit_anchored(surf, fonts.text(fmt_int(score), px(40), INK, "bold"), (top.left + lab.get_width() + px(12), cy), "midleft")
        best = info.get("best_score")
        mid = self.maze_rect.centerx
        if best is not None:
            lab2 = fonts.text("RÉCORD", px(20), MUTED, "bold")
            val2 = fonts.text(fmt_int(max(best, score)), px(30), YELLOW, "bold")
            total = lab2.get_width() + px(10) + val2.get_width()
            blit_anchored(surf, lab2, (mid - total / 2, cy), "midleft")
            blit_anchored(surf, val2, (mid - total / 2 + lab2.get_width() + px(10), cy), "midleft")
        x = self._lives_icons(surf, lives, top.right, cy, px(30))
        lvl = fonts.text(f"NIVEL {level}", px(26), INK, "bold")
        blit_anchored(surf, lvl, (x - px(18), cy), "midright")

        self._draw_value_meter(surf, cur, g)
        self._draw_decision(surf, cur, g, info)

    def _draw_value_meter(self, surf: pygame.Surface, fr: Frame, g: int) -> None:
        column = self.meter_rect
        if column.height < 20:
            return
        rect = pygame.Rect(0, 0, self.px(28), column.height)
        rect.midtop = column.midtop
        seg, t = fr.seg, fr.t
        value = float(seg.value[g, t])
        key = (id(seg), t)
        if key != self._value_key:
            self._value_key = key
            self._values.append(value)
            del self._values[:-240]
            peak = max(1.0, max(abs(v) for v in self._values))
            self._value_range += (peak * 1.1 - self._value_range) * 0.15
        vr = max(1.0, self._value_range)
        fonts, px = self.fonts, self.px
        blit_anchored(surf, fonts.text("VALOR", px(17), MUTED, "bold"), (rect.centerx, rect.top - px(10)), "midbottom")
        pygame.draw.rect(surf, (26, 30, 50), rect, border_radius=rect.width // 2)
        mid = rect.centery
        frac = max(-1.0, min(1.0, value / vr))
        h = int(abs(frac) * (rect.height / 2 - px(4)))
        if h > 0:
            inner = rect.inflate(-px(10), 0)
            bar = pygame.Rect(inner.left, mid - h if frac > 0 else mid, inner.width, h)
            pygame.draw.rect(surf, VALUE_POS if frac > 0 else VALUE_NEG, bar, border_radius=inner.width // 2)
        pygame.draw.line(surf, INK2, (rect.left - px(4), mid), (rect.right + px(3), mid), max(1, px(2)))
        sign = "+" if value > 0 else ""
        txt = fonts.fit(sign + fmt_float(value, 1), px(22), INK, column.width, "bold")
        blit_anchored(surf, txt, (rect.centerx, rect.bottom + px(10)), "midtop")

    def _draw_decision(self, surf: pygame.Surface, fr: Frame, g: int, info: dict) -> None:
        """Bottom HUD: per-direction prior vs MCTS bars, step counter, legend."""
        seg, t = fr.seg, fr.t
        fonts, px = self.fonts, self.px
        area = self.bottom_rect.inflate(0, -px(14))
        area.top += px(6)
        policy, prior, legal = seg.policy[g, t], seg.prior[g, t], seg.legal[g, t]
        chosen = int(seg.action[g, t])
        title = fonts.text("DECISIÓN  ·  red  vs  MCTS", px(18), MUTED, "bold")
        surf.blit(title, (area.left, area.top))
        cols_w = min(area.width * 0.62, px(640))
        col_w = cols_w / 4
        y0 = area.top + title.get_height() + px(10)
        bar_h = max(4, px(9))
        for a in range(4):
            x = area.left + a * col_w
            ok = bool(legal[a])
            glyph_col = YELLOW if a == chosen else (INK if ok else (70, 74, 90))
            glyph = fonts.text(DIR_GLYPHS[a], px(34), glyph_col, "bold")
            surf.blit(glyph, (x, y0 - px(2)))
            bx = x + glyph.get_width() + px(10)
            bw = col_w - glyph.get_width() - px(24)
            pq = float(prior[a]) if ok else 0.0
            pp = float(policy[a]) if ok else 0.0
            pygame.draw.rect(surf, (32, 36, 58), (bx, y0 + px(4), bw, bar_h), border_radius=bar_h // 2)
            if pq > 0.005:
                pygame.draw.rect(surf, PRIOR, (bx, y0 + px(4), max(bar_h, bw * min(1.0, pq)), bar_h), border_radius=bar_h // 2)
            yb = y0 + px(4) + bar_h + px(6)
            pygame.draw.rect(surf, (32, 36, 58), (bx, yb, bw, bar_h), border_radius=bar_h // 2)
            if pp > 0.005:
                pygame.draw.rect(surf, POLICY, (bx, yb, max(bar_h, bw * min(1.0, pp)), bar_h), border_radius=bar_h // 2)
            pct = fonts.text(f"{int(round(pp * 100))} %" if ok else "—", px(20), INK if ok else MUTED, "bold")
            surf.blit(pct, (bx, yb + bar_h + px(6)))
        # Right side: step counter + iteration + legend
        right = area.right
        step = int(seg.step[g, t])
        line1 = fonts.text(f"paso {fmt_int(step)} / {fmt_int(info.get('max_steps', 3000))}", px(22), INK2)
        blit_anchored(surf, line1, (right, area.top), "topright")
        it = seg.iteration
        line2 = fonts.text(f"iteración {fmt_int(it)}" if it >= 0 else "", px(20), MUTED)
        blit_anchored(surf, line2, (right, area.top + line1.get_height() + px(4)), "topright")
        ly = area.top + line1.get_height() + line2.get_height() + px(14)
        note = info.get("live_note")
        if note:
            blit_anchored(surf, fonts.text(note, px(18), WARNING_INK), (right, ly), "topright")
            return
        legend = fonts.text("flecha = MCTS   marca = red", px(18), MUTED)
        lx = right - legend.get_width()
        blit_anchored(surf, legend, (right, ly), "topright")
        pygame.draw.rect(surf, POLICY, (lx - px(34), ly + px(6), px(24), px(8)), border_radius=px(3))


def draw_pacman_icon(surf: pygame.Surface, center: tuple[float, float], T: int, mouth_phase: float, direction: int = 3) -> None:
    """Standalone animated Pac-Man (splash screen / header)."""
    sp = get_sprites(T)
    k = int(round(abs(math.sin(mouth_phase)) * (Sprites.MOUTH_STEPS - 1)))
    img = sp.pacman[direction % 4][k]
    surf.blit(img, (center[0] - img.get_width() / 2, center[1] - img.get_height() / 2))


def draw_ghost_icon(surf: pygame.Surface, center: tuple[float, float], T: int, index: int, direction: int, now: float) -> None:
    sp = get_sprites(T)
    for img in (sp.ghosts[index % 4][int(now * 7) % 2], sp.eyes[direction % 4]):
        surf.blit(img, (center[0] - img.get_width() / 2, center[1] - img.get_height() / 2))


def draw_pellet_icon(surf: pygame.Surface, center: tuple[float, float], T: int, power: bool = False) -> None:
    sp = get_sprites(T)
    img = sp.power if power else sp.pellet
    surf.blit(img, (center[0] - img.get_width() / 2, center[1] - img.get_height() / 2))


__all__ = ["GameView", "Sprites", "render_walls", "get_sprites", "get_walls", "draw_pacman_icon",
           "draw_ghost_icon", "draw_pellet_icon"]
