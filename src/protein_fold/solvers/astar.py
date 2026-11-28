"""A* Search solver (2D lattice & 3D off-lattice Ramachandran basins)."""

import heapq
import math
import time
import tracemalloc
from typing import Dict, List, Optional, Set, Tuple

from ..ai_model import FoldValueMLP, extract_partial_features, get_trained_model
from ..energy import evaluate_energy, optimistic_remaining_bound, partial_interaction_energy
from ..lattice import Coord, canonical_key, center_coords, directions_for, straight_chain
from ..offlattice import (
    AnglePair,
    ResidueAtoms,
    StepFrame,
    advance_step_frame,
    basins_for_residue,
    extended_angles,
    incremental_clash_and_energy,
    initial_step_frame,
    make_offlattice_bundle,
    offlattice_signature,
    optimistic_offlattice_bound,
)
from .base import PeakMemoryTracker, SolverResult


def _solve_astar_offlattice_3d(
    seq: str,
    mode: str = "mj",
    use_ai: bool = False,
    ai_model: Optional[FoldValueMLP] = None,
    time_budget: float = 60.0,
    max_expansions: int = 16000,
) -> SolverResult:
    n = len(seq)
    t0 = time.perf_counter()
    mem = PeakMemoryTracker()
    mem.__enter__()

    model = (ai_model or get_trained_model()) if use_ai else None

    best_angles: List[AnglePair] = extended_angles(n)
    best_eval, best_ca, best_bb, best_ss, best_hb, best_q = make_offlattice_bundle(seq, best_angles, mode=mode)
    found_complete = False

    # Heap items: (f_score, -depth, tie, g_energy, angles, placed_atoms, frame)
    counter = 0
    h0 = optimistic_offlattice_bound(seq, 0, mode=mode) * 0.15
    pq: List[Tuple[float, int, int, float, List[AnglePair], List[ResidueAtoms], StepFrame]] = [
        (h0, 0, counter, 0.0, [], [], initial_step_frame())
    ]
    seen_sigs: Set[Tuple[int, Tuple[int, ...]]] = set()

    states_explored = 1
    valid_count = 1
    invalid_count = 0
    pruned_count = 0
    expansions = 0
    convergence: List[Tuple[float, float]] = [(0.0, best_eval.total)]
    snapshots: List[List[Tuple[float, float, float]]] = [best_ca]

    while pq and expansions < max_expansions:
        if expansions % 48 == 0 and (time.perf_counter() - t0) >= time_budget:
            break

        _f, neg_depth, _tie, g_e, angs, placed, frame = heapq.heappop(pq)
        idx = -neg_depth
        expansions += 1

        if idx == n:
            ev, ca, bb, ss, hb, q = make_offlattice_bundle(seq, angs, mode=mode)
            if ev.collisions == 0 and (not found_complete or ev.total < best_eval.total):
                found_complete = True
                best_eval = ev
                best_angles = list(angs)
                best_ca = ca
                best_bb = bb
                best_ss = ss
                best_hb = hb
                best_q = q
                convergence.append((time.perf_counter() - t0, ev.total))
                if len(snapshots) < 16:
                    snapshots.append(ca)
            if not use_ai and expansions > 180 and found_complete:
                break
            continue

        if found_complete and g_e + optimistic_offlattice_bound(seq, idx, mode=mode) >= best_eval.total + 0.15:
            pruned_count += 1
            continue

        code = seq[idx]
        cands = basins_for_residue(code)
        if idx == 0:
            cands = ((math.radians(-62.0), math.radians(-41.0)),
                     (math.radians(-62.0), math.radians(130.0)),
                     (math.radians(-62.0), math.radians(12.0)))
        elif idx == n - 1:
            cands = cands[:3]

        for phi, psi in cands:
            states_explored += 1
            atom, next_frame = advance_step_frame(frame, code, phi, psi, is_first=(idx == 0))
            clash, delta = incremental_clash_and_energy(seq, placed, atom, idx, phi, psi, mode=mode)
            if clash:
                invalid_count += 1
                continue

            new_placed = placed + [atom]
            if idx >= 4 and idx <= 16:
                sig = (idx + 1, offlattice_signature([p.CA for p in new_placed]))
                if sig in seen_sigs:
                    pruned_count += 1
                    continue
                seen_sigs.add(sig)

            valid_count += 1
            new_angs = angs + [(phi, psi)]
            new_g = g_e + delta

            if idx + 1 == n:
                h_est = 0.0
            elif model is not None:
                ca_pts = [p.CA for p in new_placed]
                feat = extract_partial_features(seq, ca_pts, new_g, dim=3, step_scale=3.80)
                h_est = 0.55 * max(-30.0, min(6.0, model.predict_one(feat))) - 0.85 * (idx + 1)
            else:
                h_est = optimistic_offlattice_bound(seq, idx + 1, mode=mode) * 0.12 - 1.15 * (idx + 1)

            counter += 1
            heapq.heappush(pq, (new_g + h_est, -(idx + 1), counter, new_g, new_angs, new_placed, next_frame))

    runtime = time.perf_counter() - t0
    peak_kb = mem.peak_kb()
    mem.__exit__(None, None, None)

    raw_space = 4.6 ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="A* Search (AI Heuristic)" if use_ai else "A* Search",
        sequence=seq,
        dim=3,
        mode=mode,
        best_coords=best_ca,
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
        notes="Priority-queue A* over 3D Ramachandran basins with steric clash & distance-signature deduplication.",
        extra={"best_angles": best_angles},
        geometry="offlattice_3d",
        backbone=best_bb,
        secondary_structure=best_ss,
        hbonds=best_hb,
        quality=best_q,
    )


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
    if dim == 3 and not pinned:
        return _solve_astar_offlattice_3d(
            seq, mode=mode, use_ai=use_ai, ai_model=ai_model,
            time_budget=time_budget, max_expansions=max_expansions,
        )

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
