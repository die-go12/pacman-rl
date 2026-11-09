"""Static Pac-Man maze definition and precomputed numpy tables.

NumPy only: this module is imported by the dashboard, which must not depend on JAX.

Coordinates are (row, col) with row 0 at the top. Directions follow the action
encoding used everywhere in the project: 0 up, 1 left, 2 down, 3 right.
"""

from __future__ import annotations

import numpy as np

_RAW_LAYOUT = [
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
]

H = 31
W = 28

# Rows are padded to exactly W characters (trailing spaces are significant).
LAYOUT: list[str] = [row.ljust(W)[:W] for row in _RAW_LAYOUT]
assert len(LAYOUT) == H

_CHARS = np.array([list(row) for row in LAYOUT])  # <U1[H, W]

WALL: np.ndarray = _CHARS == "#"  # bool[H, W]
DOOR: np.ndarray = _CHARS == "-"  # bool[H, W] ghost-house door (impassable for everyone)
BLOCKED: np.ndarray = WALL | DOOR  # bool[H, W] tiles nobody may enter by moving

INITIAL_PELLETS: np.ndarray = np.zeros((H, W), dtype=np.uint8)  # 0 none, 1 pellet, 2 power
INITIAL_PELLETS[_CHARS == "."] = 1
INITIAL_PELLETS[_CHARS == "o"] = 2
NUM_PELLETS = int((INITIAL_PELLETS == 1).sum())  # 240
NUM_POWER = int((INITIAL_PELLETS == 2).sum())  # 4
TOTAL_PELLETS = NUM_PELLETS + NUM_POWER  # 244

TUNNEL_ROW = 14
# Ghosts move at reduced speed in the side tunnels (row 14, col <= 5 or col >= 22).
TUNNEL_SLOW: np.ndarray = np.zeros((H, W), dtype=bool)
TUNNEL_SLOW[TUNNEL_ROW, :6] = True
TUNNEL_SLOW[TUNNEL_ROW, 22:] = True

PACMAN_START = (23, 13)
GHOST_HOUSE_EXIT = (11, 13)
# Blinky, Pinky, Inky, Clyde. Blinky starts outside (at the exit), the rest inside the house.
GHOST_STARTS = [(11, 13), (14, 13), (14, 11), (14, 15)]
# Where an eaten ghost is put back inside the house (Blinky returns to the house centre).
GHOST_HOUSE_RETURN = [(14, 13), (14, 13), (14, 11), (14, 15)]
GHOST_NAMES = ["Blinky", "Pinky", "Inky", "Clyde"]
SCATTER_TARGETS = [(-3, 25), (-3, 2), (31, 27), (31, 0)]

# Ghost-house interior (rows 13..15, cols 11..16).
GHOST_HOUSE: np.ndarray = np.zeros((H, W), dtype=bool)
GHOST_HOUSE[13:16, 11:17] = True

DIRS = [(-1, 0), (0, -1), (1, 0), (0, 1)]  # 0 up, 1 left, 2 down, 3 right
REVERSE = [2, 3, 0, 1]
DIR_NAMES = ["up", "left", "down", "right"]


def _build_next_tile() -> np.ndarray:
    """NEXT_TILE[r, c, d] = (row, col) of the neighbour in direction d.

    Columns wrap horizontally on the tunnel row only. Any other out-of-bounds
    neighbour maps to the tile itself (only reachable from unreachable border tiles).
    """
    nt = np.zeros((H, W, 4, 2), dtype=np.int32)
    for r in range(H):
        for c in range(W):
            for d, (dr, dc) in enumerate(DIRS):
                nr, nc = r + dr, c + dc
                if r == TUNNEL_ROW and dr == 0:
                    nc %= W
                if 0 <= nr < H and 0 <= nc < W:
                    nt[r, c, d] = (nr, nc)
                else:
                    nt[r, c, d] = (r, c)
    return nt


NEXT_TILE: np.ndarray = _build_next_tile()  # int32[H, W, 4, 2]


def _build_neighbor_flat() -> np.ndarray:
    """NEIGHBOR_FLAT[r*W + c, d] = flat index of the passable neighbour in direction d, or -1.

    A neighbour is passable if it is neither wall nor door and differs from the tile itself.
    The same table serves Pac-Man and the ghosts (both treat wall and door as impassable).
    """
    nbr = np.full((H * W, 4), -1, dtype=np.int32)
    for r in range(H):
        for c in range(W):
            for d in range(4):
                nr, nc = NEXT_TILE[r, c, d]
                if (nr, nc) != (r, c) and not BLOCKED[nr, nc]:
                    nbr[r * W + c, d] = nr * W + nc
    return nbr


NEIGHBOR_FLAT: np.ndarray = _build_neighbor_flat()  # int32[H*W, 4]
PASSABLE: np.ndarray = (NEIGHBOR_FLAT >= 0).reshape(H, W, 4)  # bool[H, W, 4]
