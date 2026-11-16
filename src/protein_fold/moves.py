"""Valid local conformational move operators: Pivot, Corner Flip, Crankshaft, and Pull."""

import random
from typing import Dict, List, Optional, Set, Tuple

from .lattice import Coord, directions_for, manhattan

# 90/180-degree rotation transforms in 2D and 3D around the origin
_ROTS_2D = (
    lambda x, y, z: (-y, x, 0),
    lambda x, y, z: (y, -x, 0),
    lambda x, y, z: (-x, -y, 0),
)

_ROTS_3D = (
    lambda x, y, z: (-y, x, z),
    lambda x, y, z: (y, -x, z),
    lambda x, y, z: (-x, -y, z),
    lambda x, y, z: (x, -z, y),
    lambda x, y, z: (x, z, -y),
    lambda x, y, z: (x, -y, -z),
    lambda x, y, z: (-z, y, x),
    lambda x, y, z: (z, y, -x),
    lambda x, y, z: (-x, y, -z),
)


def try_pivot_move(
    coords: List[Coord],
    rng: random.Random,
    dim: int = 3,
    pinned: Optional[Dict[int, Coord]] = None,
) -> Optional[List[Coord]]:
    """Select hinge k and rotate tail coords[k+1:] (or head if pinned requires)."""
    n = len(coords)
    if n < 3:
        return None
    k = rng.randrange(1, n - 1)
    if pinned and any(idx > k for idx in pinned):
        return None
    px, py, pz = coords[k]
    rot = rng.choice(_ROTS_2D if dim == 2 else _ROTS_3D)
    occupied: Set[Coord] = set(coords[: k + 1])
    new_tail: List[Coord] = []
    for x, y, z in coords[k + 1 :]:
        rx, ry, rz = rot(x - px, y - py, z - pz)
        pt = (px + rx, py + ry, pz + rz)
        if pt in occupied:
            return None
        occupied.add(pt)
        new_tail.append(pt)
    return coords[: k + 1] + new_tail


def try_corner_flip(
    coords: List[Coord],
    rng: random.Random,
    dim: int = 3,
    pinned: Optional[Dict[int, Coord]] = None,
) -> Optional[List[Coord]]:
    """Flip a 90-degree corner i across its diagonal if the target cell is free."""
    n = len(coords)
    if n < 3:
        return None
    indices = list(range(1, n - 1))
    rng.shuffle(indices)
    occupied = set(coords)
    for i in indices:
        if pinned and i in pinned:
            continue
        ax, ay, az = coords[i - 1]
        bx, by, bz = coords[i]
        cx, cy, cz = coords[i + 1]
        if manhattan((ax, ay, az), (cx, cy, cz)) == 2:
            # Opposite corner in the plane spanned by (a, b, c)
            nx = ax + cx - bx
            ny = ay + cy - by
            nz = az + cz - bz
            if dim == 2 and nz != 0:
                continue
            cand = (nx, ny, nz)
            if cand != (bx, by, bz) and cand not in occupied:
                out = list(coords)
                out[i] = cand
                return out
    return None


