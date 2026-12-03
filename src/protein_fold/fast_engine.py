"""Shared chain evaluator used across 3D solvers.

Keeps an MRU cache of packed (N, 7, 3) atom tensors so candidate moves that change
only a few torsions can update via suffix rotations instead of rebuilding from scratch,
with the same in-place force-field scorer used by fragment descent.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import List, Sequence, Tuple

import numpy as np

from .offlattice import AnglePair, build_backbone

_TWO_PI = 2.0 * math.pi
_MRU_SLOTS = 6
_MAX_INCREMENTAL_DEPTH = 48  # full NeRF rebuild after this many chained updates (kills float drift)


class _Slot:
    __slots__ = ("phi", "psi", "atoms", "depth")

    def __init__(self, phi: np.ndarray, psi: np.ndarray, atoms: np.ndarray, depth: int) -> None:
        self.phi = phi
        self.psi = psi
        self.atoms = atoms
        self.depth = depth


class FastChainEngine:
    def __init__(self, seq: str, mode: str) -> None:
        # Lazy import: fragment_descent imports offlattice at module import time.
        from .solvers.fragment_descent import _LeanInplaceScorer

        self.seq = seq
        self.mode = mode
        self.n = n = len(seq)
        has_H = np.array([i > 0 and seq[i] != "P" for i in range(n)], dtype=bool)
        self.scorer = _LeanInplaceScorer(seq, mode=mode, has_H=has_H)
        self.slots: List[_Slot] = []
        self.tmp = np.empty((n, 7, 3), dtype=np.float64)
        self.R = np.empty((3, 3), dtype=np.float64)
        self.max_changed = max(6, n // 3)

    def _build_atoms(self, angles: Sequence[AnglePair]) -> np.ndarray:
        from .solvers.fragment_descent import _pack_atoms

        return _pack_atoms(build_backbone(self.seq, angles))

    def atoms_for(self, angles: Sequence[AnglePair]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        from .solvers.fragment_descent import _apply_phi_rot, _apply_psi_rot

        n = self.n
        phi = np.fromiter((a[0] for a in angles), dtype=np.float64, count=n)
        psi = np.fromiter((a[1] for a in angles), dtype=np.float64, count=n)

        best_slot = None
        best_changed = None
        for slot in self.slots:
            diff = (phi != slot.phi) | (psi != slot.psi)
            cnt = int(np.count_nonzero(diff))
            if cnt == 0:
                return slot.atoms, phi, psi
            if cnt <= self.max_changed and slot.depth < _MAX_INCREMENTAL_DEPTH:
                if best_changed is None or cnt < best_changed.size:
                    best_slot = slot
                    best_changed = np.nonzero(diff)[0]

        if best_slot is not None:
            atoms = best_slot.atoms.copy()
            tmp, R = self.tmp, self.R
            for k in best_changed.tolist():
                dphi = (phi[k] - best_slot.phi[k] + math.pi) % _TWO_PI - math.pi
                dpsi = (psi[k] - best_slot.psi[k] + math.pi) % _TWO_PI - math.pi
                if dphi:
                    _apply_phi_rot(atoms, tmp, R, k, dphi)
                if dpsi:
                    _apply_psi_rot(atoms, tmp, R, k, dpsi)
            depth = best_slot.depth + 1
        else:
            atoms = self._build_atoms(angles)
            depth = 0

        self.slots.insert(0, _Slot(phi, psi, atoms, depth))
        if len(self.slots) > _MRU_SLOTS:
            self.slots.pop()
        return atoms, phi, psi

    def score(self, angles: Sequence[AnglePair]) -> Tuple[float, int]:
        if self.n < 2:
            return 0.0, 0
        atoms, phi, psi = self.atoms_for(angles)
        return self.scorer.score(atoms, phi, psi, reject=False)


_local = threading.local()
_MAX_ENGINES = 4


def get_engine(seq: str, mode: str) -> FastChainEngine:
    """Per-thread LRU of engines keyed by (sequence, energy mode)."""
    cache = getattr(_local, "engines", None)
    if cache is None:
        cache = _local.engines = OrderedDict()
    key = (seq, mode)
    eng = cache.get(key)
    if eng is None:
        eng = FastChainEngine(seq, mode)
        cache[key] = eng
        if len(cache) > _MAX_ENGINES:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    return eng
