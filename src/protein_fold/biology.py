"""Amino acid properties and Miyazawa-Jernigan (1996) + biophysical pairwise contact energy tables."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class AminoAcid:
    code: str
    short: str
    name: str
    trait: str  # "oily", "polar", "pos", "neg"
    hydropathy: float  # Kyte-Doolittle scale (-4.5 to +4.5)
    charge: int  # -1, 0, +1
    sidechain_dist: float  # Effective CA->sidechain-centroid offset beyond CA (Angstroms)
    steric_radius: float   # Effective steric radius of side-chain centroid (Angstroms)


AMINO_ACIDS: List[AminoAcid] = [
    # Oily (hydrophobic)
    AminoAcid("A", "Ala", "Alanine",       "oily",  1.8,  0, 1.53, 1.85),
    AminoAcid("V", "Val", "Valine",        "oily",  4.2,  0, 1.96, 2.25),
    AminoAcid("I", "Ile", "Isoleucine",    "oily",  4.5,  0, 2.34, 2.45),
    AminoAcid("L", "Leu", "Leucine",       "oily",  3.8,  0, 2.61, 2.45),
    AminoAcid("M", "Met", "Methionine",    "oily",  1.9,  0, 2.75, 2.45),
    AminoAcid("F", "Phe", "Phenylalanine", "oily",  2.8,  0, 3.38, 2.65),
    AminoAcid("W", "Trp", "Tryptophan",    "oily", -0.9,  0, 3.85, 2.85),
    AminoAcid("P", "Pro", "Proline",       "oily", -1.6,  0, 1.88, 2.05),
    # Polar (water-friendly)
    AminoAcid("G", "Gly", "Glycine",       "polar", -0.4, 0, 0.00, 1.45),
    AminoAcid("S", "Ser", "Serine",        "polar", -0.8, 0, 1.92, 1.95),
    AminoAcid("T", "Thr", "Threonine",     "polar", -0.7, 0, 1.96, 2.10),
    AminoAcid("C", "Cys", "Cysteine",      "polar",  2.5, 0, 2.08, 2.05),
    AminoAcid("Y", "Tyr", "Tyrosine",      "polar", -1.3, 0, 3.62, 2.70),
    AminoAcid("N", "Asn", "Asparagine",    "polar", -3.5, 0, 2.52, 2.15),
    AminoAcid("Q", "Gln", "Glutamine",     "polar", -3.5, 0, 3.05, 2.30),
    # Positive (+)
    AminoAcid("K", "Lys", "Lysine",        "pos",   -3.9, 1, 3.65, 2.45),
    AminoAcid("R", "Arg", "Arginine",      "pos",   -4.5, 1, 4.05, 2.55),
    AminoAcid("H", "His", "Histidine",     "pos",   -3.2, 1, 3.16, 2.40),
    # Negative (-)
    AminoAcid("D", "Asp", "Aspartic",      "neg",   -3.5, -1, 2.52, 2.15),
    AminoAcid("E", "Glu", "Glutamic",      "neg",   -3.5, -1, 3.08, 2.30),
]

AA_BY_CODE: Dict[str, AminoAcid] = {aa.code: aa for aa in AMINO_ACIDS}
VALID_CODES = set(AA_BY_CODE.keys())
HYDROPHOBIC_CODES = {"A", "V", "I", "L", "M", "F", "W", "C"}
AROMATIC_CODES = {"F", "W", "Y"}
POSITIVE_CODES = {"K", "R", "H"}
NEGATIVE_CODES = {"D", "E"}

# ---------------------------------------------------------------------------
# Published Miyazawa & Jernigan (1996, J. Mol. Biol. 256:623-644, Table 3)
# effective inter-residue contact energies (e_ij, in RT units) shifted by
# solvent reference (+2.65 RT -> Betancourt-Thirumalai style zero-centered
# polar baseline so hydrophobic packing, salt bridges, aromatic pi-stacking,
# and disulfide affinity have accurate relative thermodynamics).
# Order: C M F I L V W Y A G T S N Q D E H R K P
# ---------------------------------------------------------------------------
_MJ_ORDER = "CMFILVWYAGTSNQDEHRKP"

# Upper-triangular published MJ-1996 Table 3 values (e_ij, negative = attractive)
_MJ96_RAW_UPPER = [
    # C
    [-5.44, -4.99, -5.80, -5.50, -5.83, -4.96, -4.95, -4.16, -3.57, -3.16, -3.11, -2.86, -2.59, -2.85, -2.41, -2.27, -3.60, -2.57, -1.95, -3.07],
    # M
    [-5.46, -6.56, -6.02, -6.41, -5.32, -5.55, -4.91, -3.94, -3.39, -3.51, -3.03, -2.95, -3.30, -2.57, -2.89, -3.98, -3.12, -2.48, -3.45],
    # F
    [-7.26, -6.84, -7.28, -6.29, -6.16, -5.66, -4.81, -4.13, -4.28, -4.02, -3.75, -4.10, -3.48, -3.56, -4.77, -3.98, -3.36, -4.25],
    # I
    [-6.54, -7.04, -6.05, -5.78, -5.25, -4.58, -3.78, -4.03, -3.52, -3.24, -3.67, -3.17, -3.27, -4.14, -3.63, -3.01, -3.76],
    # L
    [-7.37, -6.48, -6.14, -5.67, -4.91, -4.16, -4.34, -3.92, -3.74, -4.04, -3.40, -3.59, -4.54, -4.03, -3.37, -4.20],
    # V
    [-5.52, -5.18, -4.62, -4.04, -3.38, -3.46, -3.05, -2.83, -3.07, -2.48, -2.67, -3.58, -3.07, -2.49, -3.32],
    # W
    [-5.06, -4.66, -3.82, -3.42, -3.22, -2.99, -3.07, -3.11, -2.84, -2.99, -3.98, -3.41, -2.69, -3.73],
    # Y
    [-4.17, -3.36, -3.01, -3.01, -2.78, -2.76, -2.97, -2.76, -2.79, -3.52, -3.16, -2.60, -3.19],
    # A
    [-2.72, -2.31, -2.32, -2.01, -1.84, -1.89, -1.70, -1.51, -2.41, -1.83, -1.31, -2.03],
    # G
    [-2.24, -2.08, -1.82, -1.74, -1.66, -1.59, -1.22, -2.15, -1.72, -1.15, -1.87],
    # T
    [-2.12, -1.96, -1.88, -1.90, -1.80, -1.74, -2.42, -1.90, -1.31, -1.90],
    # S
    [-1.67, -1.58, -1.49, -1.63, -1.48, -2.11, -1.62, -1.05, -1.57],
    # N
    [-1.68, -1.71, -1.68, -1.51, -2.08, -1.64, -1.21, -1.53],
    # Q
    [-1.54, -1.46, -1.42, -1.98, -1.80, -1.29, -1.73],
    # D
    [-1.21, -1.02, -2.32, -2.29, -1.68, -1.33],
    # E
    [-0.91, -2.15, -2.27, -1.80, -1.26],
    # H
    [-3.05, -2.16, -1.35, -2.25],
    # R
    [-1.55, -0.59, -1.70],
    # K
    [-0.12, -0.97],
    # P
    [-1.75],
]


def _build_pair_matrix() -> Dict[str, Dict[str, float]]:
    """Build shifted Miyazawa-Jernigan (1996) contact energy matrix augmented with
    electrostatic desolvation, aromatic pi-pi stacking, and cation-pi terms.
    """
    mat: Dict[str, Dict[str, float]] = {c: {} for c in VALID_CODES}
    # Shift by +2.45 RT (polar Thr-Thr / Ser-Ser solvent baseline) and scale by 0.62
    # so energies stay in intuitive ~[-3.6, +2.0] kcal/mol-like reduced units.
    shift = 2.45
    scale = 0.62

    for i, c1 in enumerate(_MJ_ORDER):
        row = _MJ96_RAW_UPPER[i]
        for offset, raw_val in enumerate(row):
            j = i + offset
            c2 = _MJ_ORDER[j]
            e = (raw_val + shift) * scale

            aa1, aa2 = AA_BY_CODE[c1], AA_BY_CODE[c2]
            # Electrostatic pairing: opposite-charge salt bridge vs like-charge repulsion
            if aa1.charge != 0 and aa2.charge != 0:
                if aa1.charge == aa2.charge:
                    e += 0.95
                else:
                    e -= 0.95
            # Aromatic pi-pi stacking
            if c1 in AROMATIC_CODES and c2 in AROMATIC_CODES:
                e -= 0.40
            # Cation-pi stabilization (Arg/Lys with Phe/Trp/Tyr)
            if (c1 in POSITIVE_CODES and c2 in AROMATIC_CODES) or (c2 in POSITIVE_CODES and c1 in AROMATIC_CODES):
                e -= 0.35
            # Cysteine disulfide affinity (additional fine-range well applied in 3D geometry)
            if c1 == "C" and c2 == "C":
                e -= 0.85

            val = round(e, 3)
            mat[c1][c2] = val
            mat[c2][c1] = val
    return mat


PAIR_ENERGY: Dict[str, Dict[str, float]] = _build_pair_matrix()


def is_hydrophobic(code: str) -> bool:
    return code in HYDROPHOBIC_CODES


def pair_interaction(a: str, b: str, mode: str = "mj") -> float:
    """Return pairwise contact energy between two non-bonded amino acids."""
    if mode == "hp":
        return -1.0 if (a in HYDROPHOBIC_CODES and b in HYDROPHOBIC_CODES) else 0.0
    return PAIR_ENERGY[a][b]


def validate_sequence(seq: str) -> str:
    cleaned = "".join(ch for ch in seq.upper() if ch.isalpha())
    if not cleaned:
        raise ValueError("Sequence cannot be empty.")
    invalid = [ch for ch in cleaned if ch not in VALID_CODES]
    if invalid:
        raise ValueError(f"Unsupported amino acid letter(s): {''.join(sorted(set(invalid)))}")
    return cleaned


def sequence_profile(seq: str) -> Dict[str, float]:
    """Compute structural/chemical summary stats used by the strategy router."""
    n = len(seq)
    oily = sum(1 for c in seq if AA_BY_CODE[c].trait == "oily")
    pos = sum(1 for c in seq if AA_BY_CODE[c].charge > 0)
    neg = sum(1 for c in seq if AA_BY_CODE[c].charge < 0)
    polar = n - oily - pos - neg
    return {
        "length": n,
        "oily_ratio": oily / n,
        "polar_ratio": polar / n,
        "charge_ratio": (pos + neg) / n,
        "charge_balance": min(pos, neg) / max(1, max(pos, neg)),
    }
