"""Hybrid Optimizer: AI Beam + Genetic Exploration -> Continuous SA Polish."""

import time
import tracemalloc
from typing import Dict, List, Optional

from ..energy import evaluate_energy
from ..lattice import Coord, center_coords
from ..offlattice import AnglePair, fast_offlattice_score, make_offlattice_bundle
from .base import PeakMemoryTracker, SolverResult, eval_budget
from .beam_search import solve_beam_search
from .genetic import solve_genetic_algorithm
from .simulated_annealing import solve_simulated_annealing


def _solve_hybrid_offlattice_3d(
    seq: str,
    mode: str = "mj",
    time_budget: float = 60.0,
    seed: int = 42,
) -> SolverResult:
    t0 = time.perf_counter()
    # No outer tracemalloc wrapper: a nested tracer would keep tracing ON for every inner stage
    # (~4x slowdown). Peak memory = max of the stages' own honest peaks.
    stage_peaks: List[float] = []

    # Deterministic stage budgets: 1 beam pass per variant, fixed GA generations, fixed SA steps.
    budget = eval_budget(len(seq))
    bw = max(3, int(0.10 * budget / (6.3 * len(seq))))
    beam_ai = solve_beam_search(
        seq, dim=3, mode=mode, beam_width=bw, use_ai=True, time_budget=time_budget, max_passes=1,
    )
    beam_cl = solve_beam_search(
        seq, dim=3, mode=mode, beam_width=bw, use_ai=False, time_budget=time_budget, max_passes=1,
    )
    ga_evals = int(0.45 * budget)

    beam_seeds: List[List[AnglePair]] = []
    for br in (beam_ai, beam_cl):
        ba = br.extra.get("best_angles")
        if ba:
            beam_seeds.append(ba)

    ga_res = solve_genetic_algorithm(
        seq, dim=3, mode=mode, time_budget=time_budget, pop_size=26, generations=40,
        seed=seed, seed_angles=beam_seeds, max_evals=ga_evals,
    )

    # Pick top 2 distinct clash-free seeds to polish in continuous angle space
    pool: List[List[AnglePair]] = []
    for res in (beam_ai, beam_cl, ga_res):
        if res.extra.get("best_angles"):
            pool.append(res.extra["best_angles"])
    for cand in ga_res.extra.get("final_population_angles", [])[:2]:
        pool.append(cand)

    scored_pool = []
    for ang in pool:
        sc, col = fast_offlattice_score(seq, ang, mode=mode)
        if col == 0:
            scored_pool.append((sc, ang))
    scored_pool.sort(key=lambda x: x[0])

    top_seeds = [scored_pool[0][1]]
    if len(scored_pool) > 1:
        top_seeds.append(scored_pool[1][1])

    best_angles = top_seeds[0]
    best_eval, best_ca, best_bb, best_ss, best_hb, best_q = make_offlattice_bundle(seq, best_angles, mode=mode)

    convergence = list(beam_ai.convergence)
    t_offset = beam_ai.runtime_sec
    for br in (beam_cl, ga_res):
        for tb, eb in br.convergence:
            if not convergence or eb < convergence[-1][1]:
                convergence.append((t_offset + tb, eb))
        t_offset += br.runtime_sec

    snapshots = list(beam_ai.snapshots[:4]) + list(ga_res.snapshots[:4])
    total_explored = beam_ai.states_explored + beam_cl.states_explored + ga_res.states_explored
    total_valid = beam_ai.valid_count + beam_cl.valid_count + ga_res.valid_count
    total_invalid = beam_ai.invalid_count + beam_cl.invalid_count + ga_res.invalid_count
    total_pruned = beam_ai.pruned_count + beam_cl.pruned_count + ga_res.pruned_count

    # SA polish: fixed deterministic step count per seed (clock is only a safety net)
    used = beam_ai.states_explored + beam_cl.states_explored + ga_res.states_explored
    per_seed_steps = max(300, (budget - used) // 2)
    for i, seed_ang in enumerate(top_seeds):
        sa_res = solve_simulated_annealing(
            seq, dim=3, mode=mode, time_budget=time_budget,
            max_steps=per_seed_steps, seed=seed + i * 17, initial_angles=seed_ang,
        )
        total_explored += sa_res.states_explored
        total_valid += sa_res.valid_count
        total_invalid += sa_res.invalid_count
        total_pruned += sa_res.pruned_count
        stage_peaks.append(sa_res.peak_memory_kb)
        for ts, es in sa_res.convergence:
            if not convergence or es < convergence[-1][1]:
                convergence.append((t_offset + ts, es))
        t_offset += sa_res.runtime_sec
        if sa_res.energy.collisions == 0 and sa_res.energy.total < best_eval.total:
            best_eval = sa_res.energy
            best_ca = sa_res.best_coords
            best_bb = sa_res.backbone
            best_ss = sa_res.secondary_structure
            best_hb = sa_res.hbonds
            best_q = sa_res.quality
            best_angles = sa_res.extra.get("best_angles", best_angles)
            snapshots.extend(sa_res.snapshots[-4:])

    runtime = time.perf_counter() - t0
    peak_kb = max([ga_res.peak_memory_kb, beam_ai.peak_memory_kb, beam_cl.peak_memory_kb] + stage_peaks)

    raw_space = 4.6 ** max(1, len(seq) - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - total_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="Hybrid (GA + AI Beam + SA)",
        sequence=seq,
        dim=3,
        mode=mode,
        best_coords=best_ca,
        energy=best_eval,
        states_explored=total_explored,
        valid_count=total_valid,
        invalid_count=total_invalid,
        pruned_count=total_pruned,
        pruning_pct=pruning_pct,
        runtime_sec=runtime,
        peak_memory_kb=peak_kb,
        convergence=convergence,
        snapshots=snapshots or [best_ca],
        notes="AI-Guided Ramachandran Beam -> Genetic torsion crossover -> Continuous Simulated Annealing polish.",
        extra={"best_angles": best_angles},
        geometry="offlattice_3d",
        backbone=best_bb,
        secondary_structure=best_ss,
        hbonds=best_hb,
        quality=best_q,
    )


def solve_hybrid(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
    seed: int = 42,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:
    if dim == 3 and not pinned:
        return _solve_hybrid_offlattice_3d(seq, mode=mode, time_budget=time_budget, seed=seed)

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
