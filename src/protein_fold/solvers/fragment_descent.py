"""Pair-guided fragment descent for 3D off-lattice and 2D lattice protein folding.

Five stages:
  1. Sequence & SS Profile: 5-residue windowed GOR-IV/Chou-Fasman secondary-structure
     probabilities [P(H), P(E), P(C)], amphipathic periodicity, and turn-hinge detection.
  2. Pairwise Contact Prior: extracts sparse top-3N attractive residue pairs (disulfides,
     salt bridges, aromatic pi-stacking, beta-sheet pairs, hydrophobic core contacts).
  3. Fragment & Super-Secondary Topology Assembly: evaluates PDB-calibrated alpha-helix,
     2:2 Type I' / Type II' antiparallel beta-hairpins, 3-strand beta-meanders, helix-turn-helix,
     alpha/beta Rossmann/Protein-G motifs, 3-helix bundles, and pair-pinch topologies; retains
     the top 3 structurally distinct basins.
  4. Contiguous Rigid-Body Pair-Torque Search: packs 7 atom slots per residue into an
     (N, 7, 3) tensor (N, H, CA, C, CB, SC, O) so phi/psi suffix rotations run as a single
     3x3 matrix multiply (`np.matmul`), paired with analytical torque-guided contact folding,
     9-motif 3-mer fragment insertions, peptide-plane shear/backrub moves, adaptive operator
     weights, early-exit clash rejection, and a bounded 128-entry Tabu ring buffer.
  5. Multi-Scale Deterministic Heavy-Atom Polish: exact NeRF rebuild + decaying-step coordinate
     & shear descent (0.18 -> 0.08 -> 0.032 -> 0.014 rad) for H-bonds and heavy-atom packing.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..biology import AA_BY_CODE, is_hydrophobic, pair_interaction
from ..energy import evaluate_energy, fast_score
from ..lattice import Coord, canonical_key, center_coords, straight_chain
from ..moves import propose_valid_move
from ..offlattice import (
    _B_INV_SP,
    _B_INV_SS,
    _B_PHI,
    _B_PSI,
    _NCAP_CODES,
    _PRO_PHI,
    _PRO_PSI,
    _TURN_PREF,
    SIDECHAIN_RADIUS,
    AnglePair,
    BackboneGeometry,
    SequencePriors,
    basins_for_residue,
    build_backbone,
    extended_angles,
    fast_offlattice_score,
    helix_seed_angles,
    make_offlattice_bundle,
    predict_sequence_priors,
    wrap_angle,
)
from .base import PeakMemoryTracker, SolverResult, eval_budget


# Atom slot layout inside contiguous (N, 7, 3) tensor:
# 0: N, 1: H, 2: CA, 3: C, 4: CB, 5: SC, 6: O
# Phi_k rotates slots [3:7] on residue k + all slots on k+1..N-1 in ONE matmul!
# Psi_k rotates slot [6:7] on residue k + all slots on k+1..N-1 in ONE matmul!
_IDX_N = 0
_IDX_H = 1
_IDX_CA = 2
_IDX_C = 3
_IDX_CB = 4
_IDX_SC = 5
_IDX_O = 6

# Curated 9-Motif 3-Residue Structural Fragment Library (PDB-calibrated)
_FRAG_LIB: Dict[str, Tuple[Tuple[float, float], ...]] = {
    "helix":     ((-62.0, -41.0), (-62.0, -41.0), (-62.0, -41.0)),
    "helix_310": ((-52.0, -26.0), (-52.0, -26.0), (-58.0, -34.0)),
    "strand":    ((-136.0, 136.0), (-132.0, 135.0), (-136.0, 136.0)),
    "turn_Ip":   ((53.0, 46.0), (71.0, 9.0), (-95.0, 140.0)),
    "turn_II":   ((-58.0, 118.0), (78.0, 6.0), (-122.0, 135.0)),
    "turn_I":    ((-60.0, -30.0), (-90.0, 0.0), (-120.0, 130.0)),
    "ncap":      ((-88.0, 138.0), (-62.0, -41.0), (-62.0, -41.0)),
    "ccap":      ((-62.0, -41.0), (-90.0, 10.0), (58.0, 40.0)),
    "ppii":      ((-72.0, 145.0), (-75.0, 142.0), (-72.0, 145.0)),
}
_FRAG_LIB_RAD: Dict[str, Tuple[Tuple[float, float], ...]] = {
    k: tuple((math.radians(p), math.radians(s)) for p, s in v)
    for k, v in _FRAG_LIB.items()
}


def _pack_atoms(g: BackboneGeometry, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Pack BackboneGeometry into contiguous (N, 7, 3) array [N, H, CA, C, CB, SC, O]."""
    n = g.CA.shape[0]
    arr = out if out is not None else np.empty((n, 7, 3), dtype=np.float64)
    arr[:, _IDX_N, :] = g.N
    arr[:, _IDX_H, :] = g.H
    arr[:, _IDX_CA, :] = g.CA
    arr[:, _IDX_C, :] = g.C
    arr[:, _IDX_CB, :] = g.CB
    arr[:, _IDX_SC, :] = g.SC
    arr[:, _IDX_O, :] = g.O
    return arr


def _rodrigues_suffix_inplace(
    atoms: np.ndarray,
    tmp: np.ndarray,
    R: np.ndarray,
    k: int,
    origin: np.ndarray,
    ax: float,
    ay: float,
    az: float,
    theta: float,
    start_slot: int,
) -> None:
    """Single-matmul rigid-body suffix rotation around (origin, unit_axis) in-place."""
    c = math.cos(theta)
    s = math.sin(theta)
    omc = 1.0 - c
    # Store R.T directly so np.matmul(tsl, R, out=sl) needs no transpose view
    R[0, 0] = c + ax * ax * omc
    R[1, 0] = ax * ay * omc - az * s
    R[2, 0] = ax * az * omc + ay * s
    R[0, 1] = ay * ax * omc + az * s
    R[1, 1] = c + ay * ay * omc
    R[2, 1] = ay * az * omc - ax * s
    R[0, 2] = az * ax * omc - ay * s
    R[1, 2] = az * ay * omc + ax * s
    R[2, 2] = c + az * az * omc

    # Rotate residue k downstream slots [start_slot:7]
    sub = atoms[k, start_slot:, :]
    tsub = tmp[k, start_slot:, :]
    np.subtract(sub, origin, out=tsub)
    np.matmul(tsub, R, out=sub)
    sub += origin

    # Rotate entire downstream chain [k+1:N] in ONE BLAS call!
    if k + 1 < atoms.shape[0]:
        sl = atoms[k + 1:]
        tsl = tmp[k + 1:]
        np.subtract(sl, origin, out=tsl)
        np.matmul(tsl, R, out=sl)
        sl += origin


def _apply_phi_rot(atoms: np.ndarray, tmp: np.ndarray, R: np.ndarray, k: int, dphi: float) -> None:
    if abs(dphi) < 1e-9:
        return
    ca = atoms[k, _IDX_CA]
    nn = atoms[k, _IDX_N]
    ax = float(ca[0] - nn[0])
    ay = float(ca[1] - nn[1])
    az = float(ca[2] - nn[2])
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-12:
        return
    inv = 1.0 / norm
    _rodrigues_suffix_inplace(atoms, tmp, R, k, ca.copy(), ax * inv, ay * inv, az * inv, dphi, _IDX_C)


def _apply_psi_rot(atoms: np.ndarray, tmp: np.ndarray, R: np.ndarray, k: int, dpsi: float) -> None:
    if abs(dpsi) < 1e-9:
        return
    cc = atoms[k, _IDX_C]
    ca = atoms[k, _IDX_CA]
    ax = float(cc[0] - ca[0])
    ay = float(cc[1] - ca[1])
    az = float(cc[2] - ca[2])
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-12:
        return
    inv = 1.0 / norm
    _rodrigues_suffix_inplace(atoms, tmp, R, k, cc.copy(), ax * inv, ay * inv, az * inv, dpsi, _IDX_O)


def _torque_sign_for_pair(atoms: np.ndarray, i: int, j: int, k: int, use_psi: bool) -> float:
    """Analytical sign of d/dtheta |SC[j] - SC[i]|^2 around bond axis at hinge k (i < k <= j)."""
    if use_psi:
        piv = atoms[k, _IDX_C]
        prv = atoms[k, _IDX_CA]
    else:
        piv = atoms[k, _IDX_CA]
        prv = atoms[k, _IDX_N]
    ax = float(piv[0] - prv[0])
    ay = float(piv[1] - prv[1])
    az = float(piv[2] - prv[2])
    scj = atoms[j, _IDX_SC]
    sci = atoms[i, _IDX_SC]
    rx = float(scj[0] - piv[0])
    ry = float(scj[1] - piv[1])
    rz = float(scj[2] - piv[2])
    vx = ay * rz - az * ry
    vy = az * rx - ax * rz
    vz = ax * ry - ay * rx
    return (float(scj[0] - sci[0]) * vx) + (float(scj[1] - sci[1]) * vy) + (float(scj[2] - sci[2]) * vz)


# ---------------------------------------------------------------------------
# Ultra-Lean Pre-Allocated In-Place Biophysical Scorer (Exact Parity!)
