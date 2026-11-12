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



def is_hydrophobic(code: str) -> bool:
    return code in HYDROPHOBIC_CODES


def pair_interaction(a: str, b: str, mode: str = 'hp') -> float:
    return -1.0 if (a in HYDROPHOBIC_CODES and b in HYDROPHOBIC_CODES) else 0.0
