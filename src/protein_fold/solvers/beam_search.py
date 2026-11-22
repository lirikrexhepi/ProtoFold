"""Beam Search with duplicate-state elimination and optional AI-trained value heuristic (2D Lattice & 3D Off-Lattice)."""

import math
import time
import tracemalloc
from typing import Dict, List, Optional, Set, Tuple

from ..ai_model import FoldValueMLP, extract_partial_features, get_trained_model
from ..energy import evaluate_energy, partial_interaction_energy
from ..lattice import Coord, canonical_key, center_coords, directions_for, straight_chain
from .base import PeakMemoryTracker, SolverResult


def solve_beam_search(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    beam_width: int = 48,
    use_ai: bool = True,
    ai_model: Optional[FoldValueMLP] = None,
    time_budget: float = 60.0,
    max_passes: int = 2,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:

    n = len(seq)
    t0 = time.perf_counter()
    mem = PeakMemoryTracker()
    mem.__enter__()

    model = (ai_model or get_trained_model()) if use_ai else None
    dirs = directions_for(dim)

    start_coords: List[Coord] = [(0, 0, 0)]
    beam: List[Tuple[float, float, List[Coord], Dict[Coord, int]]] = [
        (0.0, 0.0, start_coords, {(0, 0, 0): 0})
    ]

    states_explored = 1
    valid_count = 1
    invalid_count = 0
    pruned_count = 0
    convergence: List[Tuple[float, float]] = [(0.0, 0.0)]
    snapshots: List[List[Coord]] = []

    for idx in range(1, n):
        next_candidates: List[Tuple[float, float, List[Coord], Dict[Coord, int]]] = []
        seen_canonical: Set[Tuple[Coord, ...]] = set()

        for _prio, cur_inter, coords, pos_to_idx in beam:
            px, py, pz = coords[-1]
            cand_dirs = ((1, 0, 0),) if (idx == 1 and not pinned) else dirs
            if idx == 1 and not pinned:
                pruned_count += (2 * dim - 1)

            for dx, dy, dz in cand_dirs:
                nx, ny, nz = px + dx, py + dy, pz + dz
                nxt = (nx, ny, nz)
                states_explored += 1

                if nxt in pos_to_idx:
                    invalid_count += 1
                    continue
                if pinned and idx in pinned and nxt != pinned[idx]:
                    invalid_count += 1
                    continue

                if idx < n - 1:
                    if not any((nx + ex, ny + ey, nz + ez) not in pos_to_idx for ex, ey, ez in dirs):
                        pruned_count += 1
                        continue

                new_coords = coords + [nxt]
                if idx <= 18 and not pinned:
                    ckey = canonical_key(new_coords, dim=dim)
                    if ckey in seen_canonical:
                        pruned_count += 1
                        continue
                    seen_canonical.add(ckey)

                valid_count += 1
                new_map = dict(pos_to_idx)
                new_map[nxt] = idx
                added = partial_interaction_energy(seq, new_coords, new_map, idx, mode=mode)
                new_inter = cur_inter + added

                if model is not None and idx < n - 1:
                    feat = extract_partial_features(seq, new_coords, new_inter, dim)
                    future_est = model.predict_one(feat)
                    prio = new_inter + 0.55 * max(-25.0, min(5.0, future_est))
                else:
                    cx = sum(p[0] for p in new_coords) / len(new_coords)
                    cy = sum(p[1] for p in new_coords) / len(new_coords)
                    cz = sum(p[2] for p in new_coords) / len(new_coords)
                    rg2 = sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2 for p in new_coords) / len(new_coords)
                    prio = new_inter + 0.05 * rg2

                next_candidates.append((prio, new_inter, new_coords, new_map))

        if not next_candidates:
            break

        next_candidates.sort(key=lambda item: item[0])
        if len(next_candidates) > beam_width:
            pruned_count += len(next_candidates) - beam_width
        beam = next_candidates[:beam_width]

        best_so_far = min(beam, key=lambda item: item[1])
        convergence.append((time.perf_counter() - t0, best_so_far[1]))
        if idx in (max(2, n // 3), max(3, (2 * n) // 3), n - 1):
            snapshots.append(center_coords(best_so_far[2]))

    completed = [b for b in beam if len(b[2]) == n]
    if completed:
        best_coords = min(completed, key=lambda b: evaluate_energy(seq, b[2], mode=mode).total)[2]
    else:
        best_coords = straight_chain(n)

    best_eval = evaluate_energy(seq, best_coords, mode=mode)
    runtime = time.perf_counter() - t0
    peak_kb = mem.peak_kb()
    mem.__exit__(None, None, None)

    branch_factor = 2.65 if dim == 2 else 4.68
    raw_space = branch_factor ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    label = "AI-Guided Beam Search" if use_ai else "Beam Search (Classical)"
    return SolverResult(
        algorithm=label,
        sequence=seq,
        dim=dim,
        mode=mode,
        best_coords=center_coords(best_coords),
        energy=best_eval,
        states_explored=states_explored,
        valid_count=valid_count,
        invalid_count=invalid_count,
        pruned_count=pruned_count,
        pruning_pct=pruning_pct,
        runtime_sec=runtime,
        peak_memory_kb=peak_kb,
        convergence=convergence,
        snapshots=snapshots or [center_coords(best_coords)],
        notes=(
            f"Beam width={beam_width}, canonical duplicate elimination, and NumPy neural lookahead."
            if use_ai
            else f"Beam width={beam_width}, canonical duplicate elimination, and greedy compactness lookahead."
        ),
        extra={"beam_candidates": [b[2] for b in completed[:6]]},
        geometry="lattice_2d",
    )
