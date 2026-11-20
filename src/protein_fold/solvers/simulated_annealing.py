"""Simulated Annealing solver (2D lattice & 3D continuous-angle off-lattice)."""

import math
import random
import time
import tracemalloc
from typing import Dict, List, Optional, Tuple

from ..energy import evaluate_energy, fast_score
from ..lattice import Coord, center_coords, straight_chain
from ..moves import propose_valid_move
from .base import PeakMemoryTracker, SolverResult, eval_budget


def solve_simulated_annealing(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
    max_steps: Optional[int] = None,
    seed: int = 42,
    initial_coords: Optional[List[Coord]] = None,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:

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
