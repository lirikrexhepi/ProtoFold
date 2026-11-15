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


def fast_score(seq: str, coords: List[Coord], mode: str = "mj", compact_weight: float = 0.08) -> float:
    """Fast O(N) score for valid self-avoiding conformations during search."""
    n = len(coords)
    pos_to_idx: Dict[Coord, int] = {c: i for i, c in enumerate(coords)}
    interaction = 0.0
    for i, (x, y, z) in enumerate(coords):
        for nb in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)):
            j = pos_to_idx.get(nb)
            if j is not None and j > i + 1:
                interaction += pair_interaction(seq[i], seq[j], mode=mode)
    cx = sum(p[0] for p in coords) / n
    cy = sum(p[1] for p in coords) / n
    cz = sum(p[2] for p in coords) / n
    rg2 = sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2 for p in coords) / n
    return interaction + compact_weight * rg2


def optimistic_remaining_bound(
    seq: str,
    prefix_len: int,
    dim: int = 3,
    mode: str = "mj",
) -> float:
    """Admissible lower bound on future interaction energy from unplaced residues [prefix_len..N-1].

    Used by Branch & Bound to prune branches that cannot possibly beat the incumbent best.
    Each unplaced residue i can form at most (2*dim - 2) non-bonded topological contacts
    (2*dim - 1 for the terminal residue), and parity prevents odd/even violations,
    giving a safe, fast optimistic lower bound.
    """
    n = len(seq)
    if prefix_len >= n:
        return 0.0
    max_deg = 2 * dim - 1  # max neighbors in lattice minus at least 1 backbone link
    bound = 0.0
    for i in range(prefix_len, n):
        slots = max_deg if i == n - 1 else (max_deg - 1)
        if mode == "hp":
            if is_hydrophobic(seq[i]):
                # Can gain at most -1 per free contact slot, halved to avoid double-counting internal pairs
                bound += -0.5 * slots
        else:
            # Find strongest possible negative pair interaction for residue i with any j < i
            best_w = 0.0
            row = PAIR_ENERGY[seq[i]]
            for j in range(0, i - 1):
                if (i - j) % 2 == 1:  # lattice bipartite parity! Only opposite parity indices can touch
                    w = row[seq[j]]
                    if w < best_w:
                        best_w = w
            bound += best_w * slots
    return bound


def partial_interaction_energy(
    seq: str,
    coords: List[Coord],
    pos_to_idx: Dict[Coord, int],
    idx: int,
    mode: str = "mj",
) -> float:
    """Incremental interaction energy added by placing residue idx at coords[idx]."""
    x, y, z = coords[idx]
    added = 0.0
    for nb in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)):
        j = pos_to_idx.get(nb)
        if j is not None and j < idx - 1:
            added += pair_interaction(seq[idx], seq[j], mode=mode)
    return added
