"""Energy / fitness function E(S) = E_interaction + E_collision + E_structure."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .biology import PAIR_ENERGY, is_hydrophobic, pair_interaction
from .lattice import Coord, manhattan


@dataclass
class EnergyBreakdown:
    interaction: float
    collision: float
    structure: float
    total: float
    contacts: List[Tuple[int, int, float]]
    collisions: int


def evaluate_energy(
    seq: str,
    coords: List[Coord],
    mode: str = "mj",
    compact_weight: float = 0.08,
    collision_penalty: float = 100.0,
) -> EnergyBreakdown:
    """Compute full energy breakdown for a candidate conformation.

    Lower total energy = more stable/desirable structure.
    """
    n = len(coords)
    pos_to_idx: Dict[Coord, int] = {}
    collisions = 0
    for i, c in enumerate(coords):
        if c in pos_to_idx:
            collisions += 1
        else:
            pos_to_idx[c] = i

    interaction = 0.0
    contacts: List[Tuple[int, int, float]] = []

    # O(N * 6) neighbor lookup via spatial hash instead of O(N^2)
    for i, (x, y, z) in enumerate(coords):
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            j = pos_to_idx.get((x + dx, y + dy, z + dz))
            if j is not None and j > i + 1:
                w = pair_interaction(seq[i], seq[j], mode=mode)
                interaction += w
                if w != 0.0:
                    contacts.append((i, j, w))

    # Structural compactness (radius of gyration proxy)
    cx = sum(p[0] for p in coords) / n
    cy = sum(p[1] for p in coords) / n
    cz = sum(p[2] for p in coords) / n
    rg2 = sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2 for p in coords) / n
    structure = compact_weight * rg2

    collision_cost = collisions * collision_penalty
    total = interaction + collision_cost + structure
    return EnergyBreakdown(
        interaction=round(interaction, 4),
        collision=round(collision_cost, 4),
        structure=round(structure, 4),
        total=round(total, 4),
        contacts=contacts,
        collisions=collisions,
    )

