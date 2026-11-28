"""Common result type and honest peak-memory tracker shared across all folding algorithms."""

from dataclasses import dataclass, field
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ..energy import EnergyBreakdown

AnyCoord = Tuple[Union[int, float], Union[int, float], Union[int, float]]


class PeakMemoryTracker:
    """Honest, nested-safe Python + NumPy peak heap tracker backed by `tracemalloc`.

    On Python 3.12+/NumPy 2.x, `tracemalloc` tracks both Python objects and NumPy C buffers.
    Supports nested calls (e.g., Hybrid calling Beam/GA/SA internally) without prematurely
    stopping the outer tracer.
    """

    def __init__(self) -> None:
        self._started_here = False
        self._start_current = 0
        self._frozen_peak_kb: Optional[float] = None

    def __enter__(self) -> "PeakMemoryTracker":
        if not tracemalloc.is_tracing():
            tracemalloc.start(1)
            self._started_here = True
            self._start_current = 0
        else:
            self._started_here = False
            cur, _ = tracemalloc.get_traced_memory()
            self._start_current = cur
        return self

    def snapshot_and_pause(self) -> float:
        """Record true measured peak after full working structures are live and stop tracing overhead."""
        val = self.peak_kb()
        self._frozen_peak_kb = max(self._frozen_peak_kb or 0.0, val)
        if self._started_here and tracemalloc.is_tracing():
            tracemalloc.stop()
        return self._frozen_peak_kb

    def peak_kb(self) -> float:
        if not tracemalloc.is_tracing():
            return self._frozen_peak_kb or 0.0
        cur, peak = tracemalloc.get_traced_memory()
        if self._started_here:
            measured = round(max(0.1, peak / 1024.0), 2)
        else:
            measured = round(max(0.1, max(peak - self._start_current, cur - self._start_current, 1024) / 1024.0), 2)
        return max(self._frozen_peak_kb or 0.0, measured)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._started_here and tracemalloc.is_tracing():
            tracemalloc.stop()


@dataclass
class SolverResult:
    algorithm: str
    sequence: str
    dim: int
    mode: str
    best_coords: List[AnyCoord]
    energy: EnergyBreakdown
    states_explored: int
    valid_count: int
    invalid_count: int
    pruned_count: int
    pruning_pct: float
    runtime_sec: float
    peak_memory_kb: float
    convergence: List[Tuple[float, float]] = field(default_factory=list)  # (elapsed_sec, best_energy)
    snapshots: List[List[AnyCoord]] = field(default_factory=list)  # keyframes for live animation
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)
    geometry: str = "lattice_2d"  # "lattice_2d" or "offlattice_3d"
    backbone: Optional[List[Dict[str, Any]]] = None
    secondary_structure: str = ""
    hbonds: List[Tuple[int, int]] = field(default_factory=list)
    quality: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "algorithm": self.algorithm,
            "sequence": self.sequence,
            "dim": self.dim,
            "mode": self.mode,
            "geometry": self.geometry,
            "best_coords": [list(c) for c in self.best_coords],
            "energy": {
                "interaction": self.energy.interaction,
                "collision": self.energy.collision,
                "structure": self.energy.structure,
                "total": self.energy.total,
                "collisions": self.energy.collisions,
                "contacts": [[i, j, w] for (i, j, w) in self.energy.contacts],
            },
            "states_explored": self.states_explored,
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "pruned_count": self.pruned_count,
            "pruning_pct": round(self.pruning_pct, 2),
            "runtime_sec": round(self.runtime_sec, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 1),
            "convergence": [[round(t, 4), round(e, 4)] for (t, e) in self.convergence],
            "snapshots": [[list(c) for c in snap] for snap in self.snapshots],
            "notes": self.notes,
            "secondary_structure": self.secondary_structure,
            "hbonds": [[int(a), int(b)] for (a, b) in self.hbonds],
            "extra": {
                k: v for k, v in self.extra.items()
                if k not in ("beam_candidates", "final_population", "best_angles", "beam_angles", "final_population_angles")
            },
        }
        if self.backbone is not None:
            out["backbone"] = self.backbone
        if self.quality is not None:
            out["quality"] = self.quality
        return out


def eval_budget(n: int) -> int:
    return max(20000, 500 * n)
