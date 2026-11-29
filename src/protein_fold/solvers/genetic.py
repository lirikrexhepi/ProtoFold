"""Genetic Algorithm (2D lattice & 3D continuous-angle off-lattice with torsion crossover & clash repair)."""

import random
import time
import tracemalloc
from typing import Dict, List, Optional, Tuple

from ..energy import evaluate_energy, fast_score
from ..lattice import Coord, center_coords, directions_for, straight_chain
from ..moves import propose_valid_move
from ..offlattice import (
    AnglePair,
    SequenceEnergyCache,
    basins_for_residue,
    build_backbone,
    extended_angles,
    fast_offlattice_score,
    hairpin_seed_angles,
    helix_seed_angles,
    make_offlattice_bundle,
    propose_offlattice_move,
    random_valid_angles,
    wrap_angle,
)
from .base import PeakMemoryTracker, SolverResult, eval_budget


def _crossover_angles(
    seq: str,
    parent_a: List[AnglePair],
    parent_b: List[AnglePair],
    rng: random.Random,
    cache: SequenceEnergyCache,
) -> Optional[Tuple[List[AnglePair], float]]:
    """Torsion-angle 1-point or 2-point splice with Ramachandran hinge clash repair."""
    n = len(parent_a)
    if n < 4:
        return None
    if n >= 7 and rng.random() < 0.45:
        c1, c2 = sorted(rng.sample(range(1, n - 1), 2))
        child = parent_a[:c1] + parent_b[c1:c2] + parent_a[c2:]
        hinge = c1
    else:
        cut = rng.randrange(1, n - 1)
        child = parent_a[:cut] + parent_b[cut:]
        hinge = cut

    sc, col = fast_offlattice_score(seq, child, mode=cache.mode, cache=cache)
    if col == 0:
        return child, sc

    # Hinge clash repair: try Ramachandran basins at the splice residue
    opts = list(basins_for_residue(seq[hinge]))
    rng.shuffle(opts)
    for bp, bs in opts:
        repaired = list(child)
        repaired[hinge] = (wrap_angle(bp + rng.gauss(0, 0.1)), wrap_angle(bs + rng.gauss(0, 0.1)))
        rsc, rcol = fast_offlattice_score(seq, repaired, mode=cache.mode, cache=cache)
        if rcol == 0:
            return repaired, rsc
    return None


def _solve_ga_offlattice_3d(
    seq: str,
    mode: str = "mj",
    time_budget: float = 60.0,
    pop_size: int = 34,
    generations: int = 70,
    seed: int = 42,
    seed_angles: Optional[List[List[AnglePair]]] = None,
    max_evals: Optional[int] = None,
) -> SolverResult:
    n = len(seq)
    eval_cap = max_evals if max_evals is not None else eval_budget(n)
    rng = random.Random(seed)
    t0 = time.perf_counter()
    mem = PeakMemoryTracker()
    mem.__enter__()

    cache = SequenceEnergyCache(seq, mode=mode)
    population: List[List[AnglePair]] = []
    scores: List[float] = []

    def _add_if_valid(ang: List[AnglePair]) -> None:
        sc, col = fast_offlattice_score(seq, ang, mode=mode, cache=cache)
        if col == 0:
            population.append(ang)
            scores.append(sc)

    if seed_angles:
        for s in seed_angles:
            _add_if_valid(list(s))
    _add_if_valid(helix_seed_angles(seq))
    _add_if_valid(hairpin_seed_angles(seq))
    _add_if_valid(extended_angles(n))
    # Honest peak = scorer tables + seed individuals live; then stop tracing (4x overhead)
    mem.snapshot_and_pause()

    # Diverse initial population: a few cheap random-basin attempts per slot, falling back to
    # physically valid mutants of the seed folds (random 30+ residue chains almost always clash).
    attempts_left = pop_size * 3
    while len(population) < pop_size:
        if attempts_left > 0:
            attempts_left -= 1
            cand = random_valid_angles(seq, rng, max_attempts=2)
            sc, col = fast_offlattice_score(seq, cand, mode=mode, cache=cache)
            if col == 0 and cand != extended_angles(n):
                population.append(cand)
                scores.append(sc)
                continue
        if not population:
            population.append(extended_angles(n))
            scores.append(fast_offlattice_score(seq, population[0], mode=mode, cache=cache)[0])
            continue
        parent = population[rng.randrange(len(population))]
        mut = list(parent)
        for _ in range(rng.randint(2, 5)):
            mut, _ = propose_offlattice_move(seq, mut, rng, temp_ratio=1.0)
        sc, col = fast_offlattice_score(seq, mut, mode=mode, cache=cache)
        population.append(mut)
        scores.append(sc if col == 0 else sc + 50.0)

    states_explored = len(population)
    valid_count = len(population)
    invalid_count = 0
    pruned_count = 0

    best_idx = min(range(len(population)), key=lambda i: scores[i])
    best_angles = list(population[best_idx])
    best_score = scores[best_idx]
    convergence: List[Tuple[float, float]] = [(0.0, best_score)]
    snapshots: List[List[Tuple[float, float, float]]] = [build_backbone(seq, best_angles).centered_ca_list()]

    elite_k = max(2, pop_size // 8)
    stall_limit = max(15, min(40, generations // 2))
    gens_since_improve = 0

    for gen in range(generations):
        if gen == 2:
            mem.snapshot_and_pause()
        if (time.perf_counter() - t0) >= time_budget:
            break
        if gens_since_improve >= stall_limit or states_explored >= eval_cap:
            break

        order = sorted(range(len(population)), key=lambda i: scores[i])
        next_pop: List[List[AnglePair]] = [list(population[i]) for i in order[:elite_k]]
        next_scores: List[float] = [scores[i] for i in order[:elite_k]]

        # Generation-driven mutation annealing (deterministic, no clock dependence)
        temp_ratio = max(0.12, 1.0 - states_explored / max(1, eval_cap))
        improved = False

        while len(next_pop) < pop_size:
            if (time.perf_counter() - t0) >= time_budget or states_explored >= eval_cap:
                break
            t1 = min(rng.sample(range(len(population)), 3), key=lambda i: scores[i])
            t2 = min(rng.sample(range(len(population)), 3), key=lambda i: scores[i])

            child: Optional[List[AnglePair]] = None
            child_sc: Optional[float] = None
            if rng.random() < 0.70:
                xres = _crossover_angles(seq, population[t1], population[t2], rng, cache)
                states_explored += 1
                if xres is not None:
                    child, child_sc = xres
                    valid_count += 1
                else:
                    invalid_count += 1

            if child is None:
                child = list(population[t1])
                child_sc = scores[t1]

            # Mutate via 1-2 physical moves, keeping clash-free mutations
            for _ in range(rng.choice((1, 1, 2))):
                mut, _ = propose_offlattice_move(seq, child, rng, temp_ratio=temp_ratio)
                states_explored += 1
                msc, mcol = fast_offlattice_score(seq, mut, mode=mode, cache=cache)
                if mcol == 0:
                    child = mut
                    child_sc = msc
                    valid_count += 1
                else:
                    invalid_count += 1

            assert child_sc is not None
            next_pop.append(child)
            next_scores.append(child_sc)
            if child_sc < best_score - 1e-4:
                best_score = child_sc
                best_angles = list(child)
                improved = True
                convergence.append((time.perf_counter() - t0, best_score))
                if len(snapshots) < 18:
                    snapshots.append(build_backbone(seq, best_angles).centered_ca_list())

        population = next_pop
        scores = next_scores
        gens_since_improve = 0 if improved else gens_since_improve + 1

    peak_kb = mem.peak_kb()
    mem.__exit__(None, None, None)
    best_eval, best_ca, best_bb, best_ss, best_hb, best_q = make_offlattice_bundle(seq, best_angles, mode=mode)
    runtime = time.perf_counter() - t0

    raw_space = 4.6 ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))
    ranked_pop = [c for _, c in sorted(zip(scores, population), key=lambda x: x[0])[:6]]

    return SolverResult(
        algorithm="Genetic Algorithm",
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
        notes="Continuous (phi, psi) tournament selection, torsion splice crossover with hinge clash repair, and physical fragment mutation.",
        extra={"best_angles": best_angles, "final_population_angles": ranked_pop},
        geometry="offlattice_3d",
        backbone=best_bb,
        secondary_structure=best_ss,
        hbonds=best_hb,
        quality=best_q,
    )


def _random_valid_fold(n: int, rng: random.Random, dim: int) -> List[Coord]:
    dirs = directions_for(dim)
    for _ in range(40):
        coords: List[Coord] = [(0, 0, 0)]
        seen = {(0, 0, 0)}
        ok = True
        for _step in range(1, n):
            px, py, pz = coords[-1]
            opts = [(px + dx, py + dy, pz + dz) for dx, dy, dz in dirs if (px + dx, py + dy, pz + dz) not in seen]
            if not opts:
                ok = False
                break
            nxt = rng.choice(opts)
            coords.append(nxt)
            seen.add(nxt)
        if ok:
            return coords
    return straight_chain(n)


def _crossover_splice(
    parent_a: List[Coord],
    parent_b: List[Coord],
    rng: random.Random,
    dim: int,
) -> Optional[List[Coord]]:
    n = len(parent_a)
    if n < 4:
        return None
    cut = rng.randrange(1, n - 1)
    prefix = list(parent_a[: cut + 1])
    seen = set(prefix)
    dirs = directions_for(dim)

    steps_b = [
        (parent_b[i][0] - parent_b[i - 1][0], parent_b[i][1] - parent_b[i - 1][1], parent_b[i][2] - parent_b[i - 1][2])
        for i in range(cut + 1, n)
    ]

    rot_mats = [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
        ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
    ]
    rng.shuffle(rot_mats)
    for mat in rot_mats:
        cand = list(prefix)
        occ = set(seen)
        ok = True
        for dx, dy, dz in steps_b:
            rx = mat[0][0] * dx + mat[0][1] * dy + mat[0][2] * dz
            ry = mat[1][0] * dx + mat[1][1] * dy + mat[1][2] * dz
            rz = mat[2][0] * dx + mat[2][1] * dy + mat[2][2] * dz
            if dim == 2 and rz != 0:
                rx, rz = rz, 0
            px, py, pz = cand[-1]
            nxt = (px + rx, py + ry, pz + rz)
            if nxt in occ:
                alts = [(px + ax, py + ay, pz + az) for ax, ay, az in dirs if (px + ax, py + ay, pz + az) not in occ]
                if not alts:
                    ok = False
                    break
                nxt = rng.choice(alts)
            cand.append(nxt)
            occ.add(nxt)
        if ok:
            return cand
    return None


def solve_genetic_algorithm(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
    pop_size: int = 44,
    generations: int = 70,
    seed: int = 42,
    pinned: Optional[Dict[int, Coord]] = None,
    seed_angles: Optional[List[List[AnglePair]]] = None,
    max_evals: Optional[int] = None,
) -> SolverResult:
    if dim == 3 and not pinned:
        return _solve_ga_offlattice_3d(
            seq, mode=mode, time_budget=time_budget,
            pop_size=min(pop_size, 36), generations=10 ** 6,
            seed=seed, seed_angles=seed_angles, max_evals=max_evals,
        )

    n = len(seq)
    rng = random.Random(seed)
    mem = PeakMemoryTracker()
    mem.__enter__()
    t0 = time.perf_counter()

    population: List[List[Coord]] = [_random_valid_fold(n, rng, dim) for _ in range(pop_size)]
    scores: List[float] = [fast_score(seq, c, mode=mode) for c in population]

    states_explored = pop_size
    valid_count = pop_size
    invalid_count = 0
    pruned_count = 0

    best_idx = min(range(pop_size), key=lambda i: scores[i])
    best_coords = list(population[best_idx])
    best_score = scores[best_idx]
    convergence: List[Tuple[float, float]] = [(0.0, best_score)]
    snapshots: List[List[Coord]] = [center_coords(best_coords)]

    elite_k = max(2, pop_size // 10)

    for _gen in range(generations):
        if (time.perf_counter() - t0) >= time_budget:
            break

        order = sorted(range(pop_size), key=lambda i: scores[i])
        next_pop: List[List[Coord]] = [list(population[i]) for i in order[:elite_k]]
        next_scores: List[float] = [scores[i] for i in order[:elite_k]]

        while len(next_pop) < pop_size:
            t1 = min(rng.sample(range(pop_size), 3), key=lambda i: scores[i])
            t2 = min(rng.sample(range(pop_size), 3), key=lambda i: scores[i])
            child = None
            if not pinned and rng.random() < 0.72:
                child = _crossover_splice(population[t1], population[t2], rng, dim)
                states_explored += 1
                if child is None:
                    invalid_count += 1

            if child is None:
                child = list(population[t1])

            for _ in range(rng.choice((1, 1, 2))):
                mut, _ = propose_valid_move(child, rng, dim=dim, pinned=pinned)
                states_explored += 1
                if mut is not None:
                    child = mut
                    valid_count += 1
                else:
                    invalid_count += 1

            sc = fast_score(seq, child, mode=mode)
            next_pop.append(child)
            next_scores.append(sc)
            if sc < best_score - 1e-6:
                best_score = sc
                best_coords = list(child)
                convergence.append((time.perf_counter() - t0, best_score))
                if len(snapshots) < 18:
                    snapshots.append(center_coords(best_coords))

        population = next_pop
        scores = next_scores

    runtime = time.perf_counter() - t0
    best_eval = evaluate_energy(seq, best_coords, mode=mode)
    peak_kb = mem.peak_kb()
    mem.__exit__(None, None, None)

    branch_factor = 2.65 if dim == 2 else 4.68
    raw_space = branch_factor ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="Genetic Algorithm",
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
        notes="Tournament selection, relative-direction crossover with collision repair, elitism, and multi-move mutation.",
        extra={"final_population": [c for _, c in sorted(zip(scores, population))[:8]]},
        geometry="lattice_2d",
    )
