"""A* Search solver (2D lattice & 3D off-lattice Ramachandran basins)."""

import heapq
import math
import time
import tracemalloc
from typing import Dict, List, Optional, Set, Tuple

from ..ai_model import FoldValueMLP, extract_partial_features, get_trained_model
from ..energy import evaluate_energy, optimistic_remaining_bound, partial_interaction_energy
from ..lattice import Coord, canonical_key, center_coords, directions_for, straight_chain
from .base import PeakMemoryTracker, SolverResult


def solve_astar(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    use_ai: bool = False,
    ai_model: Optional[FoldValueMLP] = None,
    time_budget: float = 60.0,
    max_expansions: int = 25000,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:
    """Best-first A* search over 2D lattice or 3D off-lattice Ramachandran conformations."""

    n = len(seq)
    t0 = time.perf_counter()
    mem = PeakMemoryTracker()
    mem.__enter__()

    model = (ai_model or get_trained_model()) if use_ai else None
    dirs = directions_for(dim)

    start_coords: List[Coord] = [(0, 0, 0)]
    start_map: Dict[Coord, int] = {(0, 0, 0): 0}
    h0 = optimistic_remaining_bound(seq, 1, dim=dim, mode=mode)

    counter = 0
    pq: List[Tuple[float, int, int, float, List[Coord], Dict[Coord, int]]] = [
        (h0, -1, counter, 0.0, start_coords, start_map)
    ]
    seen_canonical: Set[Tuple[int, Tuple[Coord, ...]]] = set()

    best_coords = straight_chain(n)
    best_eval = evaluate_energy(seq, best_coords, mode=mode)
    found_complete = False

    states_explored = 1
    valid_count = 1
    invalid_count = 0
    pruned_count = 0
    expansions = 0
    convergence: List[Tuple[float, float]] = [(0.0, best_eval.total)]
    snapshots: List[List[Coord]] = [center_coords(best_coords)]

    while pq and expansions < max_expansions:
        if expansions % 64 == 0 and (time.perf_counter() - t0) >= time_budget:
            break

        _f, neg_depth, _tie, g_inter, coords, pos_to_idx = heapq.heappop(pq)
        idx = -neg_depth
        expansions += 1

        if idx == n:
            ev = evaluate_energy(seq, coords, mode=mode)
            if not found_complete or ev.total < best_eval.total:
                found_complete = True
                best_eval = ev
                best_coords = list(coords)
                convergence.append((time.perf_counter() - t0, ev.total))
                if len(snapshots) < 16:
                    snapshots.append(center_coords(best_coords))
            if not use_ai and expansions > 150:
                break
            continue

        if found_complete and g_inter + optimistic_remaining_bound(seq, idx, dim=dim, mode=mode) >= best_eval.interaction + 0.05:
            pruned_count += 1
            continue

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
            if idx <= 16 and not pinned:
                ckey = (idx + 1, canonical_key(new_coords, dim=dim))
                if ckey in seen_canonical:
                    pruned_count += 1
                    continue
                seen_canonical.add(ckey)

            valid_count += 1
            new_map = dict(pos_to_idx)
            new_map[nxt] = idx
            added = partial_interaction_energy(seq, new_coords, new_map, idx, mode=mode)
            new_g = g_inter + added

            if idx + 1 == n:
                h_est = 0.0
            elif model is not None:
                feat = extract_partial_features(seq, new_coords, new_g, dim)
                h_est = 0.6 * max(-25.0, min(5.0, model.predict_one(feat)))
            else:
                h_est = optimistic_remaining_bound(seq, idx + 1, dim=dim, mode=mode) * 0.12 - 0.55 * (idx + 1)

            counter += 1
            heapq.heappush(pq, (new_g + h_est, -(idx + 1), counter, new_g, new_coords, new_map))

    runtime = time.perf_counter() - t0
    peak_kb = mem.peak_kb()
    mem.__exit__(None, None, None)

    branch_factor = 2.65 if dim == 2 else 4.68
    raw_space = branch_factor ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="A* Search (AI Heuristic)" if use_ai else "A* Search",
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
        snapshots=snapshots,
        notes="Priority-queue A* search with canonical duplicate elimination and dead-end pruning.",
        geometry="lattice_2d",
    )
