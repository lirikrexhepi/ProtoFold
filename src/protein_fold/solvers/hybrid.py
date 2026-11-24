"""Hybrid Optimizer: AI Beam + Genetic Exploration -> Continuous SA Polish."""

import time
import tracemalloc
from typing import Dict, List, Optional

from ..energy import evaluate_energy
from ..lattice import Coord, center_coords
from .base import PeakMemoryTracker, SolverResult, eval_budget
from .beam_search import solve_beam_search
from .genetic import solve_genetic_algorithm
from .simulated_annealing import solve_simulated_annealing


def solve_hybrid(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
    seed: int = 42,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:

    mem = PeakMemoryTracker()
    mem.__enter__()
    t0 = time.perf_counter()

    ga_res = solve_genetic_algorithm(
        seq, dim=dim, mode=mode, time_budget=time_budget, pop_size=32, generations=35, seed=seed, pinned=pinned
    )
    beam_ai = solve_beam_search(
        seq, dim=dim, mode=mode, beam_width=36, use_ai=True, time_budget=time_budget, pinned=pinned
    )
    beam_cl = solve_beam_search(
        seq, dim=dim, mode=mode, beam_width=40, use_ai=False, time_budget=time_budget, pinned=pinned
    )

    pool: List[List[Coord]] = []
    for cand_res in (beam_ai, beam_cl, ga_res):
        if cand_res.best_coords:
            pool.append(cand_res.best_coords)
    for c in ga_res.extra.get("final_population", [])[:2]:
        pool.append(c)

    scored_pool = sorted(
        [(evaluate_energy(seq, c, mode=mode).total, c) for c in pool],
        key=lambda x: x[0],
    )
    top_seeds = [scored_pool[0][1]]
    if len(scored_pool) > 1:
        top_seeds.append(scored_pool[1][1])

    best_coords = top_seeds[0]
    best_eval = evaluate_energy(seq, best_coords, mode=mode)

    convergence = list(ga_res.convergence)
    t_offset = ga_res.runtime_sec
    for br in (beam_cl, beam_ai):
        for t_b, e_b in br.convergence:
            if e_b < convergence[-1][1]:
                convergence.append((t_offset + t_b, e_b))
        t_offset += br.runtime_sec

    snapshots = list(ga_res.snapshots[:5]) + list(beam_ai.snapshots[:4])
    total_explored = ga_res.states_explored + beam_ai.states_explored + beam_cl.states_explored
    total_valid = ga_res.valid_count + beam_ai.valid_count + beam_cl.valid_count
    total_invalid = ga_res.invalid_count + beam_ai.invalid_count + beam_cl.invalid_count
    total_pruned = ga_res.pruned_count + beam_ai.pruned_count + beam_cl.pruned_count

    # SA polish: fixed deterministic step count per seed (clock is only a safety net)
    for i, seed_coords in enumerate(top_seeds):
        sa_res = solve_simulated_annealing(
            seq,
            dim=dim,
            mode=mode,
            time_budget=time_budget,
            max_steps=max(900, len(seq) * 200),
            seed=seed + i * 17,
            initial_coords=seed_coords,
            pinned=pinned,
        )
        total_explored += sa_res.states_explored
        total_valid += sa_res.valid_count
        total_invalid += sa_res.invalid_count
        total_pruned += sa_res.pruned_count
        for t_s, e_s in sa_res.convergence:
            if e_s < convergence[-1][1]:
                convergence.append((t_offset + t_s, e_s))
        t_offset += sa_res.runtime_sec
        if sa_res.energy.total < best_eval.total:
            best_eval = sa_res.energy
            best_coords = sa_res.best_coords
            snapshots.extend(sa_res.snapshots[-4:])

    runtime = time.perf_counter() - t0
    peak_kb = max(mem.peak_kb(), ga_res.peak_memory_kb, beam_ai.peak_memory_kb, beam_cl.peak_memory_kb)
    mem.__exit__(None, None, None)

    branch_factor = 2.65 if dim == 2 else 4.68
    raw_space = branch_factor ** max(1, len(seq) - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - total_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="Hybrid (GA + AI Beam + SA)",
        sequence=seq,
        dim=dim,
        mode=mode,
        best_coords=center_coords(best_coords),
        energy=best_eval,
        states_explored=total_explored,
        valid_count=total_valid,
        invalid_count=total_invalid,
        pruned_count=total_pruned,
        pruning_pct=pruning_pct,
        runtime_sec=runtime,
        peak_memory_kb=peak_kb,
        convergence=convergence,
        snapshots=snapshots or [center_coords(best_coords)],
        notes="Genetic diversity -> AI-Guided Beam filter -> Simulated Annealing fine-grain polishing.",
        geometry="lattice_2d",
    )
