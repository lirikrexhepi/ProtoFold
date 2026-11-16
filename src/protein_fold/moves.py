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


def try_crankshaft_move(
    coords: List[Coord],
    rng: random.Random,
    dim: int = 3,
    pinned: Optional[Dict[int, Coord]] = None,
) -> Optional[List[Coord]]:
    """Rotate a 4-residue U-turn segment (i, i+1, i+2, i+3) around the (i, i+3) axis."""
    n = len(coords)
    if n < 4:
        return None
    occupied = set(coords)
    starts = list(range(0, n - 3))
    rng.shuffle(starts)
    for i in starts:
        if pinned and ((i + 1) in pinned or (i + 2) in pinned):
            continue
        p0, p1, p2, p3 = coords[i], coords[i + 1], coords[i + 2], coords[i + 3]
        if manhattan(p0, p3) != 1:
            continue
        # Step vector from p0 -> p1 matches p3 -> p2
        dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        if (p2[0] - p3[0], p2[1] - p3[1], p2[2] - p3[2]) != (dx, dy, dz):
            continue
        # Candidate opposite directions perpendicular to (p3 - p0)
        ux, uy, uz = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
        candidates: List[Coord] = []
        for d in directions_for(dim):
            # Must be orthogonal to u and not equal to current d=(dx,dy,dz)
            if d[0] * ux + d[1] * uy + d[2] * uz == 0 and d != (dx, dy, dz):
                candidates.append(d)
        rng.shuffle(candidates)
        for nd in candidates:
            q1 = (p0[0] + nd[0], p0[1] + nd[1], p0[2] + nd[2])
            q2 = (p3[0] + nd[0], p3[1] + nd[1], p3[2] + nd[2])
            if q1 not in occupied and q2 not in occupied:
                out = list(coords)
                out[i + 1] = q1
                out[i + 2] = q2
                return out
    return None


def try_pull_move(
    coords: List[Coord],
    rng: random.Random,
    dim: int = 3,
    pinned: Optional[Dict[int, Coord]] = None,
) -> Optional[List[Coord]]:
    """Lesh et al. Pull Move: shifts one residue diagonally and pulls neighbors along,
    allowing dense cores to rearrange without global pivots.
    """
    n = len(coords)
    if n < 4 or pinned:
        return None
    occupied = set(coords)
    dirs = directions_for(dim)
    indices = list(range(1, n - 1))
    rng.shuffle(indices)
    for i in indices:
        xi, yi, zi = coords[i]
        xp, yp, zp = coords[i + 1]
        # Find an empty cell L adjacent to i+1 and diagonally adjacent to i
        for d in dirs:
            lx, ly, lz = xp + d[0], yp + d[1], zp + d[2]
            if (lx, ly, lz) in occupied:
                continue
            if manhattan((lx, ly, lz), (xi, yi, zi)) != 2:
                continue
            # Cell C completing the square around (i, i+1, L)
            cx, cy, cz = xi + lx - xp, yi + ly - yp, zi + lz - zp
            if (cx, cy, cz) == coords[i - 1]:
                out = list(coords)
                out[i] = (lx, ly, lz)
                return out
            if (cx, cy, cz) in occupied:
                continue
            # Move i -> L, i-1 -> C, and pull earlier residues down the old chain until valid
            out = list(coords)
            out[i] = (lx, ly, lz)
            out[i - 1] = (cx, cy, cz)
            j = i - 2
            while j >= 0 and manhattan(out[j], out[j + 1]) != 1:
                out[j] = coords[j + 2]
                j -= 1
            if len(set(out)) == n:
                return out
    return None


def propose_valid_move(
    coords: List[Coord],
    rng: random.Random,
    dim: int = 3,
    pinned: Optional[Dict[int, Coord]] = None,
) -> Tuple[Optional[List[Coord]], str]:
    """Propose a valid local/global move, returning (new_coords_or_None, move_name)."""
    r = rng.random()
    if r < 0.42:
        return try_pivot_move(coords, rng, dim=dim, pinned=pinned), "pivot"
    if r < 0.68:
        return try_corner_flip(coords, rng, dim=dim, pinned=pinned), "corner"
    if r < 0.86:
        return try_crankshaft_move(coords, rng, dim=dim, pinned=pinned), "crankshaft"
    return try_pull_move(coords, rng, dim=dim, pinned=pinned), "pull"
