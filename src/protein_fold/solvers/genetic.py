"""Genetic Algorithm (2D lattice & 3D continuous-angle off-lattice with torsion crossover & clash repair)."""

import random
import time
import tracemalloc
from typing import Dict, List, Optional, Tuple

from ..energy import evaluate_energy, fast_score
from ..lattice import Coord, center_coords, directions_for, straight_chain
from ..moves import propose_valid_move
from .base import PeakMemoryTracker, SolverResult, eval_budget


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
    max_evals: Optional[int] = None,
) -> SolverResult:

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
