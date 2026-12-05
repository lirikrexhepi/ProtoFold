"""Sequence-aware Strategy Router: automatically picks or combines the optimal solver."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .biology import sequence_profile
from .lattice import Coord
from .solvers.astar import solve_astar
from .solvers.base import SolverResult
from .solvers.beam_search import solve_beam_search
from .solvers.branch_and_bound import solve_branch_and_bound
from .solvers.fragment_descent import solve_fragment_descent
from .solvers.genetic import solve_genetic_algorithm
from .solvers.hybrid import solve_hybrid
from .solvers.simulated_annealing import solve_simulated_annealing


@dataclass
class StrategyPlan:
    strategy_id: str
    label: str
    reason: str
    profile: Dict[str, float]


def choose_strategy(seq: str, dim: int = 3) -> StrategyPlan:
    """Analyze protein length & amino-acid composition to select the optimal solver."""
    prof = sequence_profile(seq)
    n = int(prof["length"])
    oily = prof["oily_ratio"]
    charged = prof["charge_ratio"]

    # 1. Exact threshold: Branch & Bound proves global optimum in milliseconds
    exact_limit = 11 if dim == 2 else 7
    if n <= exact_limit:
        return StrategyPlan(
            strategy_id="bnb",
            label="Exact Branch & Bound",
            reason=(
                f"At {n} residues in {dim}D, exact search with symmetry & lower-bound pruning "
                "finds the guaranteed optimal basin fold in under a second."
            ),
            profile=prof,
        )

    # 2. Medium balanced chains: Pair-Guided Fragment Descent is fastest & lowest-memory
    if n <= 18 and oily < 0.58:
        return StrategyPlan(
            strategy_id="fragment_descent",
            label="Fragment Descent - ProtoFold",
            reason=(
                f"At {n} residues ({int(charged * 100)}% charged), Pair-Guided Fragment Descent uses "
                "windowed secondary-structure priors, analytical pair-torque rotations, and O(N) memory."
            ),
            profile=prof,
        )

    # 3. Long or dense hydrophobic chains: Pair-Guided Fragment Descent handles rugged landscapes cleanly
    if oily >= 0.58:
        why = (
            f"High hydrophobic density ({int(oily * 100)}%) creates rugged packing traps. "
            "Pair-Guided Fragment Descent combines predicted contact pairs, 9-motif fragments, and heavy-atom polish."
        )
    else:
        why = (
            f"At {n} residues, the torsion space is vast. Pair-Guided Fragment Descent explores "
            "sequence-matched super-secondary topologies in O(N) memory with analytical torque descent."
        )

    return StrategyPlan(
        strategy_id="fragment_descent",
        label="Pair-Guided Fragment Descent",
        reason=why,
        profile=prof,
    )


def solve_auto(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
    pinned: Optional[Dict[int, Coord]] = None,
) -> Tuple[StrategyPlan, SolverResult]:
    plan = choose_strategy(seq, dim=dim)
    if plan.strategy_id == "bnb":
        res = solve_branch_and_bound(seq, dim=dim, mode=mode, time_budget=time_budget, pinned=pinned)
    else:
        res = solve_fragment_descent(seq, dim=dim, mode=mode, time_budget=time_budget, pinned=pinned)
    res.notes = plan.reason
    return plan, res


def solve_by_id(
    strategy_id: str,
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:
    if strategy_id == "bnb":
        return solve_branch_and_bound(seq, dim=dim, mode=mode, time_budget=time_budget, pinned=pinned)
    if strategy_id == "astar":
        return solve_astar(seq, dim=dim, mode=mode, use_ai=False, time_budget=time_budget, pinned=pinned)
    if strategy_id == "sa":
        return solve_simulated_annealing(seq, dim=dim, mode=mode, time_budget=time_budget, pinned=pinned)
    if strategy_id == "ga":
        return solve_genetic_algorithm(seq, dim=dim, mode=mode, time_budget=time_budget, pinned=pinned)
    if strategy_id == "beam_classical":
        return solve_beam_search(seq, dim=dim, mode=mode, beam_width=40, use_ai=False, time_budget=time_budget, pinned=pinned)
    if strategy_id == "beam_ai":
        return solve_beam_search(seq, dim=dim, mode=mode, beam_width=40, use_ai=True, time_budget=time_budget, pinned=pinned)
    if strategy_id == "hybrid":
        return solve_hybrid(seq, dim=dim, mode=mode, time_budget=time_budget, pinned=pinned)
    if strategy_id in ("fragment_descent", "kinfold"):
        return solve_fragment_descent(seq, dim=dim, mode=mode, time_budget=time_budget, pinned=pinned)
    raise ValueError(f"Unknown strategy_id: {strategy_id}")


def compare_all_algorithms(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
) -> List[SolverResult]:
    """Run all solvers on the same sequence and force field for side-by-side comparison."""
    results: List[SolverResult] = []
    if len(seq) <= 13:
        results.append(solve_branch_and_bound(seq, dim=dim, mode=mode, time_budget=time_budget))
    if len(seq) <= 18:
        results.append(solve_astar(seq, dim=dim, mode=mode, use_ai=False, time_budget=time_budget))
    results.append(solve_simulated_annealing(seq, dim=dim, mode=mode, time_budget=time_budget))
    results.append(solve_genetic_algorithm(seq, dim=dim, mode=mode, time_budget=time_budget))
    results.append(solve_beam_search(seq, dim=dim, mode=mode, beam_width=36, use_ai=False, time_budget=time_budget))
    results.append(solve_beam_search(seq, dim=dim, mode=mode, beam_width=36, use_ai=True, time_budget=time_budget))
    results.append(solve_hybrid(seq, dim=dim, mode=mode, time_budget=time_budget))
    results.append(solve_fragment_descent(seq, dim=dim, mode=mode, time_budget=time_budget))
    return results
