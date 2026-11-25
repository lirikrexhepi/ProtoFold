"""Off-lattice continuous 3D protein geometry (NeRF), biophysical force field, and AlphaFold-inspired priors.

Implements real polypeptide heavy-atom backbone kinematics in Angstroms using Engh & Huber
ideal bond lengths and bond angles, L-amino acid C-beta chirality, residue-specific side-chain
centroids (SC), full heavy-atom steric exclusion, published Miyazawa-Jernigan (1996) contact
energies, screened Debye-Huckel salt-bridge electrostatics, explicit Cys-Cys disulfide bridges,
cooperative DSSP backbone hydrogen bonds (alpha-helix i->i+4 propagation, 3_10 turns, and paired
beta-sheet ladders), 5-residue windowed GOR/Chou-Fasman Ramachandran propensities, local
coordination-number solvation/burial (SASA proxy), Flory compactness, sequence-predicted pairwise
contact/SS priors, and per-residue structural confidence (pLDDT-style 0-100).
Pure Python + NumPy implementation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .biology import AA_BY_CODE, HYDROPHOBIC_CODES, PAIR_ENERGY, is_hydrophobic, pair_interaction
from .energy import EnergyBreakdown

FloatCoord = Tuple[float, float, float]
AnglePair = Tuple[float, float]  # (phi_rad, psi_rad)

# ---------------------------------------------------------------------------
# Engh & Huber ideal covalent peptide geometry (Angstroms & radians)
# ---------------------------------------------------------------------------
BOND_N_CA = 1.458
BOND_CA_C = 1.525
BOND_C_N = 1.329
BOND_C_O = 1.231
BOND_N_H = 1.010
BOND_CA_CB = 1.530

ANG_C_N_CA = math.radians(121.7)
ANG_N_CA_C = math.radians(111.2)
ANG_CA_C_N = math.radians(116.2)
ANG_CA_C_O = math.radians(120.8)
ANG_C_N_H = math.radians(119.2)

_COS_C_N_CA, _SIN_C_N_CA = math.cos(ANG_C_N_CA), math.sin(ANG_C_N_CA)
_COS_N_CA_C, _SIN_N_CA_C = math.cos(ANG_N_CA_C), math.sin(ANG_N_CA_C)
_COS_CA_C_N, _SIN_CA_C_N = math.cos(ANG_CA_C_N), math.sin(ANG_CA_C_N)
_COS_CA_C_O, _SIN_CA_C_O = math.cos(ANG_CA_C_O), math.sin(ANG_CA_C_O)
_COS_C_N_H, _SIN_C_N_H = math.cos(ANG_C_N_H), math.sin(ANG_C_N_H)

# Residue steric radii & effective side-chain centroid offset along CA->CB (Angstroms)
SIDECHAIN_RADIUS: Dict[str, float] = {c: aa.steric_radius for c, aa in AA_BY_CODE.items()}
SIDECHAIN_CENTROID_SCALE: Dict[str, float] = {
    c: (0.0 if c == "G" else max(1.0, aa.sidechain_dist / BOND_CA_CB))
    for c, aa in AA_BY_CODE.items()
}

# Chou-Fasman / Levitt secondary-structure free-energy propensities (negative = favored)
_HELIX_PREF = {
    "A": -0.42, "L": -0.36, "E": -0.38, "M": -0.32, "Q": -0.26, "K": -0.24,
    "R": -0.20, "F": -0.14, "I": -0.10, "W": -0.10, "H": -0.12, "V": -0.06,
    "D": -0.06, "C": -0.04, "T": 0.02,  "S": 0.02,  "N": 0.08,  "Y": 0.06,
    "G": 0.42,  "P": 0.78,
}
_SHEET_PREF = {
    "V": -0.44, "I": -0.42, "Y": -0.34, "F": -0.32, "W": -0.28, "T": -0.28,
    "C": -0.24, "L": -0.18, "M": -0.14, "Q": -0.10, "R": -0.08, "A": -0.04,
    "K": -0.02, "S": -0.02, "H": -0.04, "N": 0.04,  "D": 0.18,  "E": 0.22,
    "G": 0.08,  "P": 0.24,
}
_TURN_PREF = {
    "G": -0.42, "P": -0.34, "N": -0.30, "D": -0.28, "S": -0.18, "T": -0.10,
    "C": -0.06, "Y": -0.04, "K": -0.02, "R": -0.02, "Q": 0.00,  "H": 0.00,
    "E": 0.06,  "A": 0.08,  "W": 0.08,  "M": 0.12,  "F": 0.12,  "L": 0.16,
    "V": 0.22,  "I": 0.24,
}
_NCAP_CODES = {"N", "D", "S", "T", "G", "P"}

# Canonical Ramachandran basins: (name, phi_deg, psi_deg, phi_std_deg, psi_std_deg)
RAMA_BASINS: Tuple[Tuple[str, float, float, float, float], ...] = (
    ("H",  -62.0,  -41.0, 14.0, 14.0),  # Right-handed alpha-helix
    ("E", -125.0,  130.0, 22.0, 22.0),  # Antiparallel/parallel beta-strand
    ("P",  -72.0,  145.0, 16.0, 18.0),  # Polyproline-II / extended coil
    ("T1", -64.0,  -14.0, 14.0, 14.0),  # Type-I beta turn / 3_10 helix
    ("T2", -92.0,   12.0, 18.0, 18.0),  # Beta-turn / bridge
    ("L",   58.0,   40.0, 16.0, 18.0),  # Left-handed alpha_L (Gly / turns)
)

RAMA_BASIN_RAD: Tuple[AnglePair, ...] = tuple(
    (math.radians(phi), math.radians(psi)) for _, phi, psi, _, _ in RAMA_BASINS
)
_RAMA_INV_STD: Tuple[Tuple[float, float, float, float], ...] = tuple(
    (math.radians(phi), math.radians(psi), 1.0 / math.radians(sp * 1.45), 1.0 / math.radians(ss * 1.45))
    for _, phi, psi, sp, ss in RAMA_BASINS
)

PRO_BASINS_RAD: Tuple[AnglePair, ...] = (
    (math.radians(-63.0), math.radians(-35.0)),  # Pro helix cap
    (math.radians(-63.0), math.radians(145.0)),  # Pro PPII
    (math.radians(-63.0), math.radians(0.0)),    # Pro turn
)

EXTENDED_PHI = math.radians(-135.0)
EXTENDED_PSI = math.radians(135.0)


def basins_for_residue(code: str) -> Tuple[AnglePair, ...]:
    """Return physically allowed discrete Ramachandran basins for an amino acid."""
    if code == "P":
        return PRO_BASINS_RAD
    if code in ("G", "N", "D", "S", "H"):
        return RAMA_BASIN_RAD
    return RAMA_BASIN_RAD[:5]


def extended_angles(length: int) -> List[AnglePair]:
    """Return an unfolded extended polypeptide angle sequence."""
    return [(EXTENDED_PHI, EXTENDED_PSI) for _ in range(length)]


def wrap_angle(a: float) -> float:
    """Wrap radian angle into (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _ang_diff(a: float, b: float) -> float:
    return wrap_angle(a - b)


# ---------------------------------------------------------------------------
# AlphaFold-Inspired Sequence Priors: Windowed SS Profile + Pair Contact Map
# ---------------------------------------------------------------------------
@dataclass
class SequencePriors:
    """Sequence-derived structural priors (GOR-style SS profile + sparse top-K pair contacts)."""
    p_helix: np.ndarray            # (N,) probability in [0, 1]
    p_sheet: np.ndarray            # (N,) probability in [0, 1]
    p_coil: np.ndarray             # (N,) probability in [0, 1]
    win_helix_pref: np.ndarray     # (N,) windowed helix propensity energy
    win_sheet_pref: np.ndarray     # (N,) windowed sheet propensity energy
    win_turn_pref: np.ndarray      # (N,) windowed turn propensity energy
    turn_hinges: List[int]         # Ranked residue indices likely to form turns/hinges
    top_pairs: List[Tuple[int, int, float, str]]  # (i, j, priority_score, kind)


def predict_sequence_priors(seq: str, mode: str = "mj") -> SequencePriors:
    """Compute windowed secondary-structure propensities, amphipathic periodicity,
    turn hinges, and sparse top-K predicted attractive contact pairs in O(N) memory.
    """
    n = len(seq)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return SequencePriors(empty, empty, empty, empty, empty, empty, [], [])

    raw_h = np.array([_HELIX_PREF.get(c, 0.0) for c in seq], dtype=np.float64)
    raw_e = np.array([_SHEET_PREF.get(c, 0.0) for c in seq], dtype=np.float64)
    raw_t = np.array([_TURN_PREF.get(c, 0.0) for c in seq], dtype=np.float64)
    hydro = np.array([1.0 if is_hydrophobic(c) else -1.0 for c in seq], dtype=np.float64)

    # 5-residue Gaussian-like local context window (GOR-IV inspired)
    win_h = np.empty(n, dtype=np.float64)
    win_e = np.empty(n, dtype=np.float64)
    win_t = np.empty(n, dtype=np.float64)
    weights = (0.10, 0.22, 0.36, 0.22, 0.10)

    for i in range(n):
        sh = se = st = wsum = 0.0
        for off, w in zip((-2, -1, 0, 1, 2), weights):
            j = i + off
            if 0 <= j < n:
                sh += w * raw_h[j]
                se += w * raw_e[j]
                st += w * raw_t[j]
                wsum += w
        # Preserve single-residue proline helix-breaker strongly
        h_val = 0.55 * raw_h[i] + 0.45 * (sh / wsum)
        e_val = 0.55 * raw_e[i] + 0.45 * (se / wsum)
        t_val = 0.60 * raw_t[i] + 0.40 * (st / wsum)

        # Amphipathic periodicity: i,i+3 / i,i+4 same hydropathy favors alpha-helix;
        # i,i+2 same hydropathy with i,i+1 opposite favors amphipathic beta-strand!
        if i + 4 < n and seq[i] != "P":
            if hydro[i] * hydro[i + 3] > 0 or hydro[i] * hydro[i + 4] > 0:
                h_val -= 0.05
        if i >= 1 and i + 1 < n and seq[i] != "P":
            if hydro[i - 1] * hydro[i + 1] > 0 and hydro[i] * hydro[i + 1] < 0:
                e_val -= 0.06

        # Pre-Proline residue favors extended / beta conformation
        if i + 1 < n and seq[i + 1] == "P":
            h_val += 0.22
            e_val -= 0.08

        win_h[i] = h_val
        win_e[i] = e_val
        win_t[i] = t_val

    # Softmax into 3-state SS probabilities [P(H), P(E), P(C)]
    temp = 0.26
    lh = np.exp(np.clip(-win_h / temp, -12.0, 12.0))
    le = np.exp(np.clip(-win_e / temp, -12.0, 12.0))
    lt = np.exp(np.clip(-win_t / temp, -12.0, 12.0))
    z = lh + le + lt + 1e-12
    p_h = lh / z
    p_e = le / z
    p_c = lt / z

    # Identify top turn hinges (interior positions with strong turn/coil propensity)
    hinge_scores: List[Tuple[float, int]] = []
    for i in range(2, max(2, n - 2)):
        score = float(p_c[i]) + 0.35 * float(p_c[min(n - 1, i + 1)])
        if seq[i] in ("G", "P", "N", "D"):
            score += 0.35
        hinge_scores.append((score, i))
    hinge_scores.sort(reverse=True)
    turn_hinges = [idx for _, idx in hinge_scores[: max(3, n // 4)]]

    # Sparse top-K predicted contact pairs (strictly O(N) stored: max 3*N pairs)
    # Captures disulfides, salt bridges, hydrophobic core pairs, aromatic stacking, & beta-hairpins
    max_pairs = max(8, min(96, 3 * n))
    raw_pairs: List[Tuple[float, int, int, str]] = []
    for i in range(n):
        ci = seq[i]
        qi = AA_BY_CODE[ci].charge
        for j in range(i + 4, n):
            cj = seq[j]
            qj = AA_BY_CODE[cj].charge
            w = pair_interaction(ci, cj, mode=mode)
            if w >= -0.35:
                continue
            kind = "hydrophobic"
            bonus = 0.0
            if ci == "C" and cj == "C":
                kind = "disulfide"
                bonus = -2.4
            elif qi != 0 and qj != 0 and qi == -qj:
                kind = "salt_bridge"
                bonus = -0.85
            elif ci in ("F", "W", "Y") and cj in ("F", "W", "Y"):
                kind = "aromatic"
                bonus = -0.45
            # Slight contact-order preference for realistic local-to-mid-range nucleation
            sep = j - i
            co_weight = 1.0 / (1.0 + 0.015 * max(0, sep - 12))
            # Bonus if both sit on predicted strands flanking a hinge
            if p_e[i] > 0.36 and p_e[j] > 0.36:
                kind = "sheet_pair"
                bonus -= 0.40
            prio = (w + bonus) * co_weight
            raw_pairs.append((prio, i, j, kind))

    raw_pairs.sort(key=lambda x: x[0])
    top_pairs = [(i, j, round(-prio, 3), kind) for prio, i, j, kind in raw_pairs[:max_pairs]]

    return SequencePriors(
        p_helix=p_h,
        p_sheet=p_e,
        p_coil=p_c,
        win_helix_pref=win_h,
        win_sheet_pref=win_e,
        win_turn_pref=win_t,
        turn_hinges=turn_hinges,
        top_pairs=top_pairs,
    )


# ---------------------------------------------------------------------------
# Fast Pure-Python 3D Vector NeRF Kinematics
