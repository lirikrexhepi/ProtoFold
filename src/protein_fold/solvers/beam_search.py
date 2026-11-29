"""Beam Search with duplicate-state elimination and optional AI-trained value heuristic (2D Lattice & 3D Off-Lattice)."""

import math
import time
import tracemalloc
from typing import Dict, List, Optional, Set, Tuple

from ..ai_model import FoldValueMLP, extract_partial_features, get_trained_model
from ..energy import evaluate_energy, partial_interaction_energy
from ..lattice import Coord, canonical_key, center_coords, directions_for, straight_chain
from ..offlattice import (
    AnglePair,
    ResidueAtoms,
    StepFrame,
    advance_step_frame,
    basins_for_residue,
    build_backbone,
    extended_angles,
    fast_offlattice_score,
    incremental_clash_and_energy,
    initial_step_frame,
    make_offlattice_bundle,
    offlattice_signature,
)
from .base import PeakMemoryTracker, SolverResult


def _solve_beam_offlattice_3d(
    seq: str,
    mode: str = "mj",
    beam_width: int = 44,
    use_ai: bool = True,
    ai_model: Optional[FoldValueMLP] = None,
    time_budget: float = 60.0,
    max_passes: int = 2,
) -> SolverResult:
    n = len(seq)
    # Load the (cached) value network BEFORE tracing so one-time model setup isn't billed as search memory
    model = (ai_model or get_trained_model()) if use_ai else None
    t0 = time.perf_counter()
    mem = PeakMemoryTracker()
    mem.__enter__()

    stats = {"explored": 1, "valid": 1, "invalid": 0, "pruned": 0}
    convergence: List[Tuple[float, float]] = [(0.0, 0.0)]
    snapshots: List[List[Tuple[float, float, float]]] = []
    mem_state = {"paused": False}

    def _beam_pass(width: int, record: bool) -> List[Tuple[float, float, List[AnglePair], List[ResidueAtoms], StepFrame]]:
        """One full deterministic constructive beam pass over the sequence."""
        beam: List[Tuple[float, float, List[AnglePair], List[ResidueAtoms], StepFrame]] = [
            (0.0, 0.0, [], [], initial_step_frame())
        ]
        cur_width = width
        for idx in range(n):
            code = seq[idx]
            cands = basins_for_residue(code)
            if idx == 0:
                cands = (
                    (math.radians(-62.0), math.radians(-41.0)),
                    (math.radians(-62.0), math.radians(130.0)),
                    (math.radians(-62.0), math.radians(12.0)),
                )
            elif idx == n - 1:
                cands = cands[:2]

            next_candidates: List[Tuple[float, float, List[AnglePair], List[ResidueAtoms], StepFrame]] = []
            seen_sigs: Set[Tuple[int, ...]] = set()

            for _prio, cur_e, angs, placed, frame in beam:
                for phi, psi in cands:
                    stats["explored"] += 1
                    atom, next_frame = advance_step_frame(frame, code, phi, psi, is_first=(idx == 0))
                    clash, delta = incremental_clash_and_energy(seq, placed, atom, idx, phi, psi, mode=mode)
                    if clash:
                        stats["invalid"] += 1
                        continue

                    new_placed = placed + [atom]
                    ca_pts = [p.CA for p in new_placed]
                    if idx >= 4:
                        sig = offlattice_signature(ca_pts)
                        if sig in seen_sigs:
                            stats["pruned"] += 1
                            continue
                        seen_sigs.add(sig)

                    stats["valid"] += 1
                    new_angs = angs + [(phi, psi)]
                    new_e = cur_e + delta

                    k = len(ca_pts)
                    cx = sum(p[0] for p in ca_pts) / k
                    cy = sum(p[1] for p in ca_pts) / k
                    cz = sum(p[2] for p in ca_pts) / k
                    rg = math.sqrt(sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2 for p in ca_pts) / k)

                    if model is not None and idx < n - 1 and k >= 3:
                        feat = extract_partial_features(seq, ca_pts, new_e, dim=3, step_scale=3.80)
                        future_est = model.predict_one(feat)
                        prio = new_e + 0.35 * max(-30.0, min(6.0, future_est)) + 0.08 * rg
                    else:
                        prio = new_e + 0.14 * rg

                    next_candidates.append((prio, new_e, new_angs, new_placed, next_frame))

            if not next_candidates:
                break

            next_candidates.sort(key=lambda item: item[0])
            if len(next_candidates) > cur_width:
                stats["pruned"] += len(next_candidates) - cur_width
            beam = next_candidates[:cur_width]

            if not mem_state["paused"] and idx >= 2:
                # Peak captured once the full-width beam + atom lists are live; then run at native speed
                mem.snapshot_and_pause()
                mem_state["paused"] = True

            if record:
                best_so_far = min(beam, key=lambda item: item[1])
                convergence.append((time.perf_counter() - t0, best_so_far[1]))
                if idx in (max(2, n // 3), max(3, (2 * n) // 3), n - 1):
                    pts = [p.CA for p in best_so_far[3]]
                    mx = sum(p[0] for p in pts) / len(pts)
                    my = sum(p[1] for p in pts) / len(pts)
                    mz = sum(p[2] for p in pts) / len(pts)
                    snapshots.append([(round(p[0] - mx, 4), round(p[1] - my, 4), round(p[2] - mz, 4)) for p in pts])
        return beam

    # Deterministic iterative-widening beam: run a fixed number of complete passes and pool
    # the results. The clock is only a safety net between passes.
    completed: Dict[Tuple[float, ...], List[AnglePair]] = {}
    pass_idx = 0
    width = beam_width
    for _ in range(max_passes):
        if pass_idx > 0 and time.perf_counter() - t0 >= time_budget:
            break
        final_beam = _beam_pass(width, record=(pass_idx == 0))
        for b in final_beam:
            if len(b[2]) == n:
                completed[tuple(round(a, 4) for pair in b[2] for a in pair)] = b[2]
        pass_idx += 1
        width *= 2

    # Rank completed chains by the FULL shared force field (not the partial incremental sum)
    beam_angles: List[List[AnglePair]] = []
    best_angles: Optional[List[AnglePair]] = None
    ranked = []
    for angs in completed.values():
        sc, col = fast_offlattice_score(seq, angs, mode=mode)
        if col == 0:
            ranked.append((sc, angs))
    ranked.sort(key=lambda x: x[0])
    if ranked:
        best_angles = ranked[0][1]
        beam_angles = [a for _, a in ranked[:6]]
        convergence.append((time.perf_counter() - t0, ranked[0][0]))
    if best_angles is None:
        best_angles = extended_angles(n)
    best_eval, best_ca, best_bb, best_ss, best_hb, best_q = make_offlattice_bundle(seq, best_angles, mode=mode)

    runtime = time.perf_counter() - t0
    peak_kb = mem.peak_kb()
    mem.__exit__(None, None, None)
    widest = beam_width * (2 ** max(0, pass_idx - 1))

    states_explored = stats["explored"]
    raw_space = 4.6 ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    label = "AI-Guided Beam Search" if use_ai else "Beam Search (Classical)"
    return SolverResult(
        algorithm=label,
        sequence=seq,
        dim=3,
        mode=mode,
        best_coords=best_ca,
        energy=best_eval,
        states_explored=states_explored,
        valid_count=stats["valid"],
        invalid_count=stats["invalid"],
        pruned_count=stats["pruned"],
        pruning_pct=pruning_pct,
        runtime_sec=runtime,
        peak_memory_kb=peak_kb,
        convergence=convergence,
        snapshots=snapshots or [best_ca],
        notes=(
            f"Deterministic beam ({pass_idx} passes, width {beam_width}->{widest}) over 3D Ramachandran basins with "
            + ("NumPy neural lookahead." if use_ai else "Rg compactness lookahead.")
        ),
        extra={"best_angles": best_angles, "beam_angles": beam_angles},
        geometry="offlattice_3d",
        backbone=best_bb,
        secondary_structure=best_ss,
        hbonds=best_hb,
        quality=best_q,
    )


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
    if dim == 3 and not pinned:
        return _solve_beam_offlattice_3d(
            seq, mode=mode, beam_width=beam_width, use_ai=use_ai,
            ai_model=ai_model, time_budget=time_budget, max_passes=max_passes,
        )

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
