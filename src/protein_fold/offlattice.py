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
# ---------------------------------------------------------------------------
def _place_atom(
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    cx: float, cy: float, cz: float,
    r: float,
    cos_th: float,
    sin_th: float,
    cos_chi: float,
    sin_chi: float,
) -> FloatCoord:
    """Place atom D from (A, B, C) with bond length r, angle theta=angle(B,C,D), dihedral chi=dih(A,B,C,D)."""
    bcx = cx - bx
    bcy = cy - by
    bcz = cz - bz
    bcl = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
    if bcl < 1e-12:
        bcx, bcy, bcz = 1.0, 0.0, 0.0
    else:
        inv = 1.0 / bcl
        bcx *= inv
        bcy *= inv
        bcz *= inv

    abx = bx - ax
    aby = by - ay
    abz = bz - az

    nx = aby * bcz - abz * bcy
    ny = abz * bcx - abx * bcz
    nz = abx * bcy - aby * bcx
    nl = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nl < 1e-12:
        if abs(bcx) < 0.9:
            nx, ny, nz = 0.0, -bcz, bcy
        else:
            nx, ny, nz = -bcz, 0.0, bcx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    invn = 1.0 / nl
    nx *= invn
    ny *= invn
    nz *= invn

    mx = ny * bcz - nz * bcy
    my = nz * bcx - nx * bcz
    mz = nx * bcy - ny * bcx

    s_bc = -r * cos_th
    s_m = r * sin_th * cos_chi
    s_n = r * sin_th * sin_chi
    return (
        cx + s_bc * bcx + s_m * mx + s_n * nx,
        cy + s_bc * bcy + s_m * my + s_n * ny,
        cz + s_bc * bcz + s_m * mz + s_n * nz,
    )


def _compute_cb_and_sc(
    nx: float, ny: float, nz: float,
    cax: float, cay: float, caz: float,
    cx: float, cy: float, cz: float,
    sc_scale: float,
) -> Tuple[FloatCoord, FloatCoord]:
    """Compute exact tetrahedral L-amino-acid C-beta and effective side-chain centroid (SC)."""
    bx, by, bz = cax - nx, cay - ny, caz - nz
    ccx, ccy, ccz = cx - cax, cy - cay, cz - caz
    ax = by * ccz - bz * ccy
    ay = bz * ccx - bx * ccz
    az = bx * ccy - by * ccx

    dx = -0.58273431 * ax + 0.56802827 * bx - 0.54067466 * ccx
    dy = -0.58273431 * ay + 0.56802827 * by - 0.54067466 * ccy
    dz = -0.58273431 * az + 0.56802827 * bz - 0.54067466 * ccz

    cb = (cax + dx, cay + dy, caz + dz)
    if sc_scale <= 0.0:
        return (cax, cay, caz), (cax, cay, caz)
    # Blend CB + extended SC (moderate factor so bulky side chains pack without over-protruding)
    eff = 1.0 + 0.42 * (sc_scale - 1.0)
    sc = (cax + dx * eff, cay + dy * eff, caz + dz * eff)
    return cb, sc


@dataclass
class BackboneGeometry:
    """Full heavy-atom polypeptide backbone + side-chain centroids in Angstroms."""
    N: np.ndarray      # (N, 3)
    CA: np.ndarray     # (N, 3)
    C: np.ndarray      # (N, 3)
    O: np.ndarray      # (N, 3)
    CB: np.ndarray     # (N, 3)  (for Gly, equals CA)
    SC: np.ndarray     # (N, 3)  effective side-chain centroid
    H: np.ndarray      # (N, 3)  amide H (equals N for residue 0 and Proline)
    has_H: np.ndarray  # (N,) bool
    angles: List[AnglePair]

    def centered_ca_list(self) -> List[FloatCoord]:
        ca = self.CA
        mean = ca.mean(axis=0)
        shifted = ca - mean
        return [(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)) for p in shifted]

    def to_frontend_backbone(
        self,
        seq: str,
        ss: Optional[str] = None,
        plddt: Optional[Sequence[float]] = None,
    ) -> List[Dict[str, object]]:
        """Serialize centered N, CA, C, O, CB, SC, H coordinates + secondary structure + angles + pLDDT."""
        mean = self.CA.mean(axis=0)
        out: List[Dict[str, object]] = []
        for i in range(len(self.CA)):
            def _pt(arr: np.ndarray) -> List[float]:
                return [
                    round(float(arr[i, 0] - mean[0]), 3),
                    round(float(arr[i, 1] - mean[1]), 3),
                    round(float(arr[i, 2] - mean[2]), 3),
                ]
            phi_deg = round(math.degrees(self.angles[i][0]), 1)
            psi_deg = round(math.degrees(self.angles[i][1]), 1)
            out.append({
                "N": _pt(self.N),
                "CA": _pt(self.CA),
                "C": _pt(self.C),
                "O": _pt(self.O),
                "CB": _pt(self.CB),
                "SC": _pt(self.SC),
                "H": _pt(self.H) if bool(self.has_H[i]) else None,
                "ss": ss[i] if ss and i < len(ss) else "C",
                "phi": phi_deg,
                "psi": psi_deg,
                "plddt": round(float(plddt[i]), 1) if plddt and i < len(plddt) else 75.0,
            })
        return out


def build_backbone(seq: str, angles: Sequence[AnglePair]) -> BackboneGeometry:
    """Construct exact full-atom peptide backbone + side-chain centroids via NeRF."""
    n = len(angles)
    N_arr = np.empty((n, 3), dtype=np.float64)
    CA_arr = np.empty((n, 3), dtype=np.float64)
    C_arr = np.empty((n, 3), dtype=np.float64)
    O_arr = np.empty((n, 3), dtype=np.float64)
    CB_arr = np.empty((n, 3), dtype=np.float64)
    SC_arr = np.empty((n, 3), dtype=np.float64)
    H_arr = np.empty((n, 3), dtype=np.float64)
    has_H = np.zeros(n, dtype=bool)

    if n == 0:
        return BackboneGeometry(N_arr, CA_arr, C_arr, O_arr, CB_arr, SC_arr, H_arr, has_H, list(angles))

    c_prev = (
        -BOND_N_CA - BOND_C_N * math.cos(math.pi - ANG_C_N_CA),
        BOND_C_N * math.sin(math.pi - ANG_C_N_CA),
        0.0,
    )
    n_cur = (-BOND_N_CA, 0.0, 0.0)
    ca_cur = (0.0, 0.0, 0.0)

    for i in range(n):
        phi, psi = angles[i]
        c_phi, s_phi = math.cos(phi), math.sin(phi)
        c_psi, s_psi = math.cos(psi), math.sin(psi)

        c_cur = _place_atom(
            c_prev[0], c_prev[1], c_prev[2],
            n_cur[0], n_cur[1], n_cur[2],
            ca_cur[0], ca_cur[1], ca_cur[2],
            BOND_CA_C, _COS_N_CA_C, _SIN_N_CA_C, c_phi, s_phi,
        )
        o_cur = _place_atom(
            n_cur[0], n_cur[1], n_cur[2],
            ca_cur[0], ca_cur[1], ca_cur[2],
            c_cur[0], c_cur[1], c_cur[2],
            BOND_C_O, _COS_CA_C_O, _SIN_CA_C_O, -c_psi, -s_psi,
        )

        code = seq[i] if i < len(seq) else "A"
        sc_scale = SIDECHAIN_CENTROID_SCALE.get(code, 1.0)
        cb_cur, sc_cur = _compute_cb_and_sc(
            n_cur[0], n_cur[1], n_cur[2],
            ca_cur[0], ca_cur[1], ca_cur[2],
            c_cur[0], c_cur[1], c_cur[2],
            sc_scale,
        )

        N_arr[i] = n_cur
        CA_arr[i] = ca_cur
        C_arr[i] = c_cur
        O_arr[i] = o_cur
        CB_arr[i] = cb_cur
        SC_arr[i] = sc_cur

        if i > 0 and code != "P":
            ca_prev_x, ca_prev_y, ca_prev_z = CA_arr[i - 1, 0], CA_arr[i - 1, 1], CA_arr[i - 1, 2]
            h_cur = _place_atom(
                ca_prev_x, ca_prev_y, ca_prev_z,
                c_prev[0], c_prev[1], c_prev[2],
                n_cur[0], n_cur[1], n_cur[2],
                BOND_N_H, _COS_C_N_H, _SIN_C_N_H, 1.0, 0.0,
            )
            H_arr[i] = h_cur
            has_H[i] = True
        else:
            H_arr[i] = n_cur
            has_H[i] = False

        if i + 1 < n:
            n_next = _place_atom(
                n_cur[0], n_cur[1], n_cur[2],
                ca_cur[0], ca_cur[1], ca_cur[2],
                c_cur[0], c_cur[1], c_cur[2],
                BOND_C_N, _COS_CA_C_N, _SIN_CA_C_N, c_psi, s_psi,
            )
            ca_next = _place_atom(
                ca_cur[0], ca_cur[1], ca_cur[2],
                c_cur[0], c_cur[1], c_cur[2],
                n_next[0], n_next[1], n_next[2],
                BOND_N_CA, _COS_C_N_CA, _SIN_C_N_CA, -1.0, 0.0,
            )
            c_prev = c_cur
            n_cur = n_next
            ca_cur = ca_next

    return BackboneGeometry(N_arr, CA_arr, C_arr, O_arr, CB_arr, SC_arr, H_arr, has_H, list(angles))


# ---------------------------------------------------------------------------
# Incremental 1-residue step (for Branch & Bound / A* / Beam Search)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StepFrame:
    c_prev: FloatCoord
    n_cur: FloatCoord
    ca_cur: FloatCoord
    ca_prev: Optional[FloatCoord] = None


@dataclass(frozen=True)
class ResidueAtoms:
    N: FloatCoord
    CA: FloatCoord
    C: FloatCoord
    O: FloatCoord
    CB: FloatCoord
    SC: FloatCoord
    H: Optional[FloatCoord]


def initial_step_frame() -> StepFrame:
    c_prev = (
        -BOND_N_CA - BOND_C_N * math.cos(math.pi - ANG_C_N_CA),
        BOND_C_N * math.sin(math.pi - ANG_C_N_CA),
        0.0,
    )
    return StepFrame(c_prev=c_prev, n_cur=(-BOND_N_CA, 0.0, 0.0), ca_cur=(0.0, 0.0, 0.0), ca_prev=None)


def advance_step_frame(
    frame: StepFrame,
    code: str,
    phi: float,
    psi: float,
    is_first: bool,
) -> Tuple[ResidueAtoms, StepFrame]:
    """Advance polypeptide chain by 1 residue in O(1) time."""
    c_phi, s_phi = math.cos(phi), math.sin(phi)
    c_psi, s_psi = math.cos(psi), math.sin(psi)

    cp = frame.c_prev
    nc = frame.n_cur
    cac = frame.ca_cur

    c_cur = _place_atom(
        cp[0], cp[1], cp[2],
        nc[0], nc[1], nc[2],
        cac[0], cac[1], cac[2],
        BOND_CA_C, _COS_N_CA_C, _SIN_N_CA_C, c_phi, s_phi,
    )
    o_cur = _place_atom(
        nc[0], nc[1], nc[2],
        cac[0], cac[1], cac[2],
        c_cur[0], c_cur[1], c_cur[2],
        BOND_C_O, _COS_CA_C_O, _SIN_CA_C_O, -c_psi, -s_psi,
    )
    sc_scale = SIDECHAIN_CENTROID_SCALE.get(code, 1.0)
    cb_cur, sc_cur = _compute_cb_and_sc(
        nc[0], nc[1], nc[2],
        cac[0], cac[1], cac[2],
        c_cur[0], c_cur[1], c_cur[2],
        sc_scale,
    )

    h_cur: Optional[FloatCoord] = None
    if not is_first and code != "P" and frame.ca_prev is not None:
        cap = frame.ca_prev
        h_cur = _place_atom(
            cap[0], cap[1], cap[2],
            cp[0], cp[1], cp[2],
            nc[0], nc[1], nc[2],
            BOND_N_H, _COS_C_N_H, _SIN_C_N_H, 1.0, 0.0,
        )

    n_next = _place_atom(
        nc[0], nc[1], nc[2],
        cac[0], cac[1], cac[2],
        c_cur[0], c_cur[1], c_cur[2],
        BOND_C_N, _COS_CA_C_N, _SIN_CA_C_N, c_psi, s_psi,
    )
    ca_next = _place_atom(
        cac[0], cac[1], cac[2],
        c_cur[0], c_cur[1], c_cur[2],
        n_next[0], n_next[1], n_next[2],
        BOND_N_CA, _COS_C_N_CA, _SIN_C_N_CA, -1.0, 0.0,
    )

    res_atoms = ResidueAtoms(N=nc, CA=cac, C=c_cur, O=o_cur, CB=cb_cur, SC=sc_cur, H=h_cur)
    next_frame = StepFrame(c_prev=c_cur, n_cur=n_next, ca_cur=ca_next, ca_prev=cac)
    return res_atoms, next_frame


def incremental_clash_and_energy(
    seq: str,
    placed: List[ResidueAtoms],
    new_atom: ResidueAtoms,
    idx: int,
    phi: float,
    psi: float,
    mode: str = "mj",
) -> Tuple[bool, float]:
    """O(idx) clash check + incremental energy delta for placing residue idx."""
    code_i = seq[idx]
    r_i = SIDECHAIN_RADIUS[code_i]
    q_i = AA_BY_CODE[code_i].charge
    cax, cay, caz = new_atom.CA
    cbx, cby, cbz = new_atom.CB
    scx, scy, scz = new_atom.SC
    nx, ny, nz = new_atom.N
    ox, oy, oz = new_atom.O
    hi = new_atom.H

    delta = ramachandran_energy_one(code_i, phi, psi, mode=mode)

    for j in range(idx - 1):
        prev = placed[j]
        sep = idx - j
        code_j = seq[j]

        dx = cax - prev.CA[0]
        dy = cay - prev.CA[1]
        dz = caz - prev.CA[2]
        d2_ca = dx * dx + dy * dy + dz * dz
        if d2_ca < 12.60:  # 3.55 A^2
            return True, 1e6

        if d2_ca > 144.0:
            continue

        dn_x, dn_y, dn_z = nx - prev.CA[0], ny - prev.CA[1], nz - prev.CA[2]
        if dn_x * dn_x + dn_y * dn_y + dn_z * dn_z < 8.12:  # 2.85 A
            return True, 1e6
        do_x, do_y, do_z = ox - prev.CA[0], oy - prev.CA[1], oz - prev.CA[2]
        if do_x * do_x + do_y * do_y + do_z * do_z < 7.56:  # 2.75 A
            return True, 1e6
        doo_x, doo_y, doo_z = ox - prev.O[0], oy - prev.O[1], oz - prev.O[2]
        if doo_x * doo_x + doo_y * doo_y + doo_z * doo_z < 6.50:  # 2.55 A
            return True, 1e6

        cbdx = cbx - prev.CB[0]
        cbdy = cby - prev.CB[1]
        cbdz = cbz - prev.CB[2]
        d2_cb = cbdx * cbdx + cbdy * cbdy + cbdz * cbdz
        min_cb = 0.70 * (r_i + SIDECHAIN_RADIUS[code_j])
        if d2_cb < min_cb * min_cb:
            return True, 1e6

        if sep >= 3:
            scdx = scx - prev.SC[0]
            scdy = scy - prev.SC[1]
            scdz = scz - prev.SC[2]
            d2_sc = scdx * scdx + scdy * scdy + scdz * scdz
            if d2_sc < 72.25:  # < 8.5 A
                d_sc = math.sqrt(d2_sc)
                w = pair_interaction(code_i, code_j, mode=mode)
                if w != 0.0:
                    delta += _pair_distance_weight(d_sc, min_cb) * w * 0.90
                if mode == "mj":
                    q_j = AA_BY_CODE[code_j].charge
                    if q_i != 0 and q_j != 0:
                        delta += 2.6 * (q_i * q_j) * math.exp(-d_sc / 7.5) / max(3.2, d_sc)
            if mode == "mj" and sep >= 4 and code_i == "C" and code_j == "C" and d2_cb < 36.0:
                d_cb = math.sqrt(d2_cb)
                delta += -3.2 * math.exp(-((d_cb - 4.05) / 0.75) ** 2)

            if hi is not None:
                eh1 = _hbond_energy_pair(prev.C, prev.O, new_atom.N, hi, sep=sep)
                delta += eh1
            if prev.H is not None:
                eh2 = _hbond_energy_pair(new_atom.C, new_atom.O, prev.N, prev.H, sep=sep)
                delta += eh2

    return False, delta


# ---------------------------------------------------------------------------
# Smooth Biophysical Energy Terms & Shared Cache
