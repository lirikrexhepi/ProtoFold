"""End-to-end verification tests for lattice, energy, moves, solvers, AI, physics priors, and router."""

import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))

from protein_fold.biology import validate_sequence
from protein_fold.energy import evaluate_energy
from protein_fold.lattice import canonical_key, is_valid_chain
from protein_fold.moves import try_corner_flip, try_crankshaft_move, try_pivot_move, try_pull_move
from protein_fold.offlattice import is_valid_offlattice_coords, predict_sequence_priors
from protein_fold.router import choose_strategy, solve_auto, solve_by_id


def test_validation_and_energy() -> None:
    assert validate_sequence("a c d e") == "ACDE"
    valid_pts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    ok, col = is_valid_chain(valid_pts, dim=2)
    assert ok and col == 0

    clash_pts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 0, 0)]
    ok2, col2 = is_valid_chain(clash_pts, dim=2)
    assert not ok2 and col2 == 1

    ev_good = evaluate_energy("AIIF", valid_pts, mode="mj")
    ev_clash = evaluate_energy("AIIF", clash_pts, mode="mj")
    assert ev_clash.collision > 0 and ev_clash.total > ev_good.total


def test_canonical_symmetry() -> None:
    a = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0)]
    b = [(0, 0, 0), (0, 1, 0), (-1, 1, 0), (-1, 2, 0)]  # 90-deg rotated twin
    assert canonical_key(a, dim=2) == canonical_key(b, dim=2)


def test_moves_preserve_validity() -> None:
    rng = random.Random(10)
    pts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0), (2, 0, 0), (3, 0, 0)]
    for fn in (try_pivot_move, try_corner_flip, try_crankshaft_move, try_pull_move):
        for _ in range(15):
            cand = fn(pts, rng, dim=3)
            if cand is not None:
                ok, col = is_valid_chain(cand, dim=3)
                assert ok and col == 0, f"{fn.__name__} produced invalid fold"


def test_sequence_priors_and_quality() -> None:
    priors = predict_sequence_priors("MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNG", mode="mj")
    assert len(priors.p_helix) == 38
    assert len(priors.top_pairs) > 0
    assert all(abs((priors.p_helix[i] + priors.p_sheet[i] + priors.p_coil[i]) - 1.0) < 1e-5 for i in range(38))


def test_all_solvers_and_router() -> None:
    short_seq = "ACDEFGH"
    assert choose_strategy(short_seq, dim=3).strategy_id == "bnb"
    long_seq = "AILVFWCMKEDAILVFWCMKED"
    assert choose_strategy(long_seq, dim=3).strategy_id == "fragment_descent"

    for dim in (2, 3):
        for aid in ("bnb", "astar", "beam_classical", "beam_ai", "sa", "ga", "hybrid", "fragment_descent"):
            res = solve_by_id(aid, short_seq, dim=dim, mode="mj", time_budget=0.8)
            if dim == 2:
                ok, col = is_valid_chain(res.best_coords, dim=dim)
            else:
                ok, col = is_valid_offlattice_coords(res.best_coords)
                assert res.quality is not None
                assert 0.0 <= res.quality["mean_plddt"] <= 100.0
            assert ok and col == 0, f"{aid} dim={dim} produced invalid chain"
            assert res.energy.collisions == 0
            assert res.peak_memory_kb > 0

    plan, auto_res = solve_auto("AILVFWKEDNSTQR", dim=3, mode="mj", time_budget=1.2)
    ok, _ = is_valid_offlattice_coords(auto_res.best_coords)
    assert ok and plan.label


if __name__ == "__main__":
    test_validation_and_energy()
    test_canonical_symmetry()
    test_moves_preserve_validity()
    test_sequence_priors_and_quality()
    test_all_solvers_and_router()
    print("ALL TESTS PASSED")
