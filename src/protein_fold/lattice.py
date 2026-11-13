"""2D and 3D self-avoiding lattice structure representation and validation."""

from typing import Dict, Iterable, List, Optional, Set, Tuple

Coord = Tuple[int, int, int]

DIRS_2D: Tuple[Coord, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
DIRS_3D: Tuple[Coord, ...] = (
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
)


def directions_for(dim: int) -> Tuple[Coord, ...]:
    if dim == 2:
        return DIRS_2D
    if dim == 3:
        return DIRS_3D
    raise ValueError(f"dim must be 2 or 3, got {dim}")


def manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])


def straight_chain(length: int) -> List[Coord]:
    return [(i, 0, 0) for i in range(length)]


def is_valid_chain(
    coords: List[Coord],
    dim: int = 3,
    pinned: Optional[Dict[int, Coord]] = None,
) -> Tuple[bool, int]:
    """Verify bond connectivity and zero collisions (lattice 2D/3D ints or off-lattice 3D floats).

    Returns (is_valid, collision_count).
    """
    if not coords:
        return False, 0

    seen: Set[Coord] = set()
    collisions = 0
    for i, c in enumerate(coords):
        if dim == 2 and c[2] != 0:
            return False, collisions
        if c in seen:
            collisions += 1
        else:
            seen.add(c)
        if i > 0 and manhattan(coords[i - 1], c) != 1:
            return False, collisions
        if pinned and i in pinned and c != pinned[i]:
            return False, collisions
    return collisions == 0, collisions


def canonical_key(coords: List[Coord], dim: int = 3) -> Tuple[Coord, ...]:
    if len(coords) <= 1:
        return ((0, 0, 0),)
    ox, oy, oz = coords[0]
    return tuple((x - ox, y - oy, z - oz) for (x, y, z) in coords)
