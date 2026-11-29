"""Simulated Annealing solver (2D lattice & 3D continuous-angle off-lattice)."""

import math
import random
import time
import tracemalloc
from typing import Dict, List, Optional, Tuple

from ..energy import evaluate_energy, fast_score
from ..lattice import Coord, center_coords, straight_chain
from ..moves import propose_valid_move
from ..offlattice import (
    AnglePair,
    SequenceEnergyCache,
    build_backbone,
    extended_angles,
    fast_offlattice_score,
    hairpin_seed_angles,
    helix_seed_angles,
    make_offlattice_bundle,
    propose_offlattice_move,
    random_valid_angles,
)
from .base import PeakMemoryTracker, SolverResult, eval_budget


def _solve_sa_offlattice_3d(
    seq: str,
    mode: str = "mj",
    time_budget: float = 60.0,
    max_steps: Optional[int] = None,
    seed: int = 42,
    initial_angles: Optional[List[AnglePair]] = None,
) -> SolverResult:
    n = len(seq)
    rng = random.Random(seed)
    t0 = time.perf_counter()
    mem = PeakMemoryTracker()
    mem.__enter__()

    cache = SequenceEnergyCache(seq, mode=mode)

    if initial_angles is not None:
        cur_angles = list(initial_angles)
        cur_score, cur_col = fast_offlattice_score(seq, cur_angles, mode=mode, cache=cache)
        if cur_col > 0:
            cur_angles = extended_angles(n)
            cur_score, cur_col = fast_offlattice_score(seq, cur_angles, mode=mode, cache=cache)
    else:
        # Start from the best clash-free seed among extended, helix, hairpin, and random folds
        seeds = [extended_angles(n), helix_seed_angles(seq), hairpin_seed_angles(seq)]
        for _ in range(3):
            seeds.append(random_valid_angles(seq, rng, max_attempts=12))
        cur_angles = seeds[0]
        cur_score, _ = fast_offlattice_score(seq, cur_angles, mode=mode, cache=cache)
        for s_ang in seeds[1:]:
            sc, col = fast_offlattice_score(seq, s_ang, mode=mode, cache=cache)
            if col == 0 and sc < cur_score:
                cur_angles = s_ang
                cur_score = sc

    best_angles = list(cur_angles)
    best_score = cur_score

    # Deterministic work budget: every run spends the same number of annealing steps,
    # with cooling calibrated to that step count. The clock is only a safety net.
    steps_limit = max_steps if max_steps is not None else eval_budget(n)
    t_start = max(2.2, n * 0.16)
    t_end = 0.04
    alpha = (t_end / t_start) ** (1.0 / max(1, steps_limit))
    temp = t_start

    states_explored = 1
    valid_count = 1
    invalid_count = 0
    pruned_count = 0
    convergence: List[Tuple[float, float]] = [(0.0, best_score)]
    snapshots: List[List[Tuple[float, float, float]]] = [build_backbone(seq, best_angles).centered_ca_list()]

    stagnant = 0
    for step in range(1, steps_limit + 1):
        if step == 20:
            mem.snapshot_and_pause()
        if step % 32 == 0 and (time.perf_counter() - t0) >= time_budget:
            break

        temp_ratio = max(0.05, min(1.0, (temp - t_end) / max(1e-6, t_start - t_end)))
        cand, _ = propose_offlattice_move(seq, cur_angles, rng, temp_ratio=temp_ratio)
        states_explored += 1

        cand_score, cand_col = fast_offlattice_score(seq, cand, mode=mode, cache=cache)
        if cand_col > 0:
            invalid_count += 1
            # Reject hard steric clashes directly (keep chain strictly physical)
            if cand_col > 1 or rng.random() > 0.04 * temp_ratio:
                stagnant += 1
                temp = max(t_end, temp * alpha)
                continue
        else:
            valid_count += 1

        delta = cand_score - cur_score
        if delta <= 0 or rng.random() < math.exp(-delta / max(1e-6, temp)):
            cur_angles = cand
            cur_score = cand_score
            if cand_col == 0 and cand_score < best_score - 1e-4:
                best_score = cand_score
                best_angles = list(cand)
                stagnant = 0
                convergence.append((time.perf_counter() - t0, best_score))
                if len(snapshots) < 18:
                    snapshots.append(build_backbone(seq, best_angles).centered_ca_list())
            else:
                stagnant += 1
        else:
            pruned_count += 1
            stagnant += 1

        if stagnant > max(220, n * 16):
            temp = min(t_start * 0.50, temp * 4.5)
            stagnant = 0
        else:
            temp = max(t_end, temp * alpha)

    peak_kb = mem.peak_kb()
    mem.__exit__(None, None, None)
    best_eval, best_ca, best_bb, best_ss, best_hb, best_q = make_offlattice_bundle(seq, best_angles, mode=mode)
    runtime = time.perf_counter() - t0

    raw_space = 4.6 ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="Simulated Annealing",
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
        notes="Continuous (phi, psi) cooling with Gaussian torsion, peptide-plane shear, basin jump, and secondary-structure fragment moves.",
        extra={"best_angles": best_angles},
        geometry="offlattice_3d",
        backbone=best_bb,
        secondary_structure=best_ss,
        hbonds=best_hb,
        quality=best_q,
    )


def solve_simulated_annealing(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
    max_steps: Optional[int] = None,
    seed: int = 42,
    initial_coords: Optional[List[Coord]] = None,
    initial_angles: Optional[List[AnglePair]] = None,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:
    if dim == 3 and not pinned:
        return _solve_sa_offlattice_3d(
            seq, mode=mode, time_budget=time_budget, max_steps=max_steps,
            seed=seed, initial_angles=initial_angles,
        )

    n = len(seq)
    rng = random.Random(seed)
    mem = PeakMemoryTracker()
    mem.__enter__()
    t0 = time.perf_counter()

    cur_coords = list(initial_coords) if initial_coords else straight_chain(n)
    cur_score = fast_score(seq, cur_coords, mode=mode)
    best_coords = list(cur_coords)
    best_score = cur_score

    steps_limit = max_steps or max(1500, n * 350)
    t_start = max(2.5, n * 0.25)
    t_end = 0.03
    alpha = (t_end / t_start) ** (1.0 / max(1, steps_limit))
    temp = t_start

    states_explored = 1
    valid_count = 1
    invalid_count = 0
    pruned_count = 0
    convergence: List[Tuple[float, float]] = [(0.0, best_score)]
    snapshots: List[List[Coord]] = [center_coords(best_coords)]

    stagnant = 0
    for step in range(1, steps_limit + 1):
        if step % 50 == 0 and (time.perf_counter() - t0) >= time_budget:
            break

        cand, _ = propose_valid_move(cur_coords, rng, dim=dim, pinned=pinned)
        states_explored += 1
        if cand is None:
            invalid_count += 1
            temp = max(t_end, temp * alpha)
            continue

        valid_count += 1
        cand_score = fast_score(seq, cand, mode=mode)
        delta = cand_score - cur_score

        if delta <= 0 or rng.random() < math.exp(-delta / max(1e-6, temp)):
            cur_coords = cand
            cur_score = cand_score
            if cand_score < best_score - 1e-6:
                best_score = cand_score
                best_coords = list(cand)
                stagnant = 0
                convergence.append((time.perf_counter() - t0, best_score))
                if len(snapshots) < 18:
                    snapshots.append(center_coords(best_coords))
            else:
                stagnant += 1
        else:
            pruned_count += 1
            stagnant += 1

        if stagnant > max(300, n * 25):
            temp = min(t_start * 0.45, temp * 4.0)
            stagnant = 0
        else:
            temp = max(t_end, temp * alpha)

    runtime = time.perf_counter() - t0
    best_eval = evaluate_energy(seq, best_coords, mode=mode)
    peak_kb = mem.peak_kb()
    mem.__exit__(None, None, None)

    branch_factor = 2.65 if dim == 2 else 4.68
    raw_space = branch_factor ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="Simulated Annealing",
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
        notes="Adaptive cooling with Pivot, Corner Flip, Crankshaft, and Pull moves + local-trap reheating.",
        geometry="lattice_2d",
    )
