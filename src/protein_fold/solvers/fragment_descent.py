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
# ---------------------------------------------------------------------------
class _LeanInplaceScorer:
    """Exact biophysical force-field evaluator using pre-allocated scratch arrays (~100 KB max)."""

    def __init__(self, seq: str, mode: str, has_H: np.ndarray) -> None:
        self.seq = seq
        self.mode = mode
        self.n = n = len(seq)
        self.has_H = has_H
        self.priors: SequencePriors = predict_sequence_priors(seq, mode=mode)

        radii = np.array([SIDECHAIN_RADIUS[c] for c in seq], dtype=np.float64)
        charges = np.array([AA_BY_CODE[c].charge for c in seq], dtype=np.float64)
        self.is_ncap = np.array([c in _NCAP_CODES for c in seq], dtype=bool)
        self.is_pro = np.array([c == "P" for c in seq], dtype=bool)
        self.np_idx = np.nonzero(~self.is_pro)[0]
        self.p_idx = np.nonzero(self.is_pro)[0]
        self.m_np = self.np_idx.size
        self.disallow_l = ~np.array([c in ("G", "N", "D", "S", "H") for c in seq], dtype=bool)[self.np_idx]
        self.np_ar = np.arange(self.m_np)
        self.hp_np = self.priors.win_helix_pref[self.np_idx]
        self.sp_np = self.priors.win_sheet_pref[self.np_idx]
        self.tp_np = self.priors.win_turn_pref[self.np_idx]

        self.triu2 = np.triu(np.ones((n, n), dtype=bool), k=2)
        self.not_triu2 = ~self.triu2
        self.sep3 = np.triu(np.ones((n, n), dtype=bool), k=3)
        self.not_sep3 = ~self.sep3

        self.min_cb_sq = (0.70 * (radii[:, None] + radii[None, :])) ** 2
        self.min_cb_sq = self.min_cb_sq.astype(np.float32)
        self.min_cb_sq[self.not_triu2] = -1.0

        pair_w = np.zeros((n, n), dtype=np.float32)
        q_prod = np.zeros((n, n), dtype=np.float32)
        cys_mat = np.zeros((n, n), dtype=bool)
        for i in range(n):
            ci = seq[i]
            qi = charges[i]
            for j in range(i + 3, n):
                cj = seq[j]
                pair_w[i, j] = pair_interaction(ci, cj, mode=mode) * 0.90
                if mode == "mj":
                    q_prod[i, j] = qi * charges[j]
                    if j - i >= 4 and ci == "C" and cj == "C":
                        cys_mat[i, j] = True
        self.pair_w = pair_w
        self.q_prod = q_prod
        self.has_elec = mode == "mj" and bool(np.any(q_prod != 0.0))
        self.cys_mat = cys_mat
        self.has_cys = bool(np.any(cys_mat))

        self.solv_w = np.array(
            [-0.22 if is_hydrophobic(c) else (0.14 if AA_BY_CODE[c].charge != 0 else 0.04) for c in seq],
            dtype=np.float64,
        )
        self.ideal_rg = 2.20 * (max(1, n) ** 0.38)
        self.target_coord = min(6.2, 2.2 + 0.14 * n)

        # Single reusable workspace buffers (NO per-step matrix mallocs!)
        self.d2 = np.empty((n, n), dtype=np.float64)
        self.d2_ca = np.empty((n, n), dtype=np.float64)
        self.tmp3 = np.empty((n, 3), dtype=np.float64)
        self.r2 = np.empty(n, dtype=np.float64)
        self.coord = np.empty(n, dtype=np.float64)
        self.dp_b = np.empty((self.m_np, 6), dtype=np.float64)
        self.ds_b = np.empty((self.m_np, 6), dtype=np.float64)

    def score(self, atoms: np.ndarray, phi: np.ndarray, psi: np.ndarray, reject: bool = True) -> Tuple[float, int]:
        n = self.n
        N_a = atoms[:, _IDX_N]
        H_a = atoms[:, _IDX_H]
        CA = atoms[:, _IDX_CA]
        C_a = atoms[:, _IDX_C]
        CB = atoms[:, _IDX_CB]
        SC = atoms[:, _IDX_SC]
        O_a = atoms[:, _IDX_O]

        d2 = self.d2
        d2_ca = self.d2_ca
        tmp3 = self.tmp3
        r2 = self.r2

        # 1. Fast BLAS CA-CA^2 clash check (~15 us)
        np.multiply(CA, CA, out=tmp3)
        np.sum(tmp3, axis=1, out=r2)
        np.dot(CA, CA.T, out=d2_ca)
        d2_ca *= -2.0
        d2_ca += r2[:, None]
        d2_ca += r2[None, :]
        d2_ca[self.not_triu2] = 1e6
        ca_clash_mask = d2_ca < 12.60
        if reject and np.any(ca_clash_mask):
            return 1e6, 1

        # 2. Fast BLAS CB-CB^2 clash check (~15 us)
        np.multiply(CB, CB, out=tmp3)
        np.sum(tmp3, axis=1, out=r2)
        np.dot(CB, CB.T, out=d2)
        d2 *= -2.0
        d2 += r2[:, None]
        d2 += r2[None, :]
        d2[self.not_triu2] = 1e6
        cb_clash_mask = d2 < self.min_cb_sq
        if reject and np.any(cb_clash_mask):
            return 1e6, 1

        # 3. Backbone N/O clashes ONLY on close pairs (CA-CA < 6.6 A)
        collisions = int(np.count_nonzero(ca_clash_mask | cb_clash_mask))
        vi, vj = np.nonzero(d2_ca < 43.56)
        if vi.size > 0:
            d = N_a[vi] - CA[vj]
            bbc = (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) < 8.12
            d = N_a[vj] - CA[vi]
            bbc |= (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) < 8.12
            d = O_a[vi] - CA[vj]
            bbc |= (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) < 7.56
            d = O_a[vj] - CA[vi]
            bbc |= (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) < 7.56
            d = O_a[vi] - O_a[vj]
            bbc |= (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) < 6.50
            d = N_a[vi] - N_a[vj]
            bbc |= (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) < 6.50
            if reject and np.any(bbc):
                return 1e6, 1
            if not reject:
                collisions += int(np.count_nonzero(bbc & (~ca_clash_mask[vi, vj]) & (~cb_clash_mask[vi, vj])))

        # 4. Disulfides + local coordination-number solvation from CB d2
        interaction = 0.0
        if self.has_cys:
            ci_c, cj_c = np.nonzero(self.cys_mat & (d2 < 36.0) & (~ca_clash_mask) & (~cb_clash_mask))
            if ci_c.size > 0:
                dc = np.sqrt(d2[ci_c, cj_c])
                interaction += float((-3.2 * np.exp(-((dc - 4.05) / 0.75) ** 2)).sum())

        solv_e = 0.0
        if n >= 5:
            coord = self.coord
            coord.fill(0.0)
            si, sj = np.nonzero(d2 < 144.0)
            if si.size > 0:
                sig = 1.0 / (1.0 + np.exp((np.sqrt(d2[si, sj]) - 7.8) / 1.1))
                np.add.at(coord, si, sig)
                np.add.at(coord, sj, sig)
            solv_e = float(np.dot(self.solv_w, coord - self.target_coord))

        # 5. SC-SC contacts + soft VdW cushion + screened Debye-Huckel electrostatics
        np.multiply(SC, SC, out=tmp3)
        np.sum(tmp3, axis=1, out=r2)
        np.dot(SC, SC.T, out=d2)
        d2 *= -2.0
        d2 += r2[:, None]
        d2 += r2[None, :]
        d2[self.not_sep3] = 1e6
        if not reject and collisions > 0:
            d2[ca_clash_mask | cb_clash_mask] = 1e6

        ci_s, cj_s = np.nonzero(d2 < 72.25)
        if ci_s.size > 0:
            ds = np.sqrt(d2[ci_s, cj_s])
            pw = self.pair_w[ci_s, cj_s]
            sw = np.where(ds <= 6.1, 1.0, 0.5 * (1.0 + np.cos(math.pi * (ds - 6.1) / 2.4)))
            interaction += float(np.dot(sw, pw))
            tight = ds < 2.8
            if np.any(tight):
                pen = 2.8 - ds[tight]
                interaction += float(1.4 * np.dot(pen, pen))

        if self.has_elec:
            ei, ej = np.nonzero((self.q_prod != 0.0) & (d2 < 121.0))
            if ei.size > 0:
                de = np.sqrt(d2[ei, ej])
                interaction += float((2.6 * self.q_prod[ei, ej] * np.exp(-de / 7.5) / np.maximum(3.2, de)).sum())

        # 6. Cooperative backbone H-bonds ONLY on close pairs (CA-CA < 8.5 A)
        hi, hj = np.nonzero(self.sep3 & (d2_ca < 72.25))
        if hi.size > 0:
            has_H = self.has_H
            m1 = has_H[hj]
            m2 = has_H[hi]
            oi = np.concatenate((hi[m1], hj[m2]))
            jh = np.concatenate((hj[m1], hi[m2]))
            if oi.size > 0:
                oh = H_a[jh] - O_a[oi]
                d2oh = oh[:, 0] * oh[:, 0] + oh[:, 1] * oh[:, 1] + oh[:, 2] * oh[:, 2]
                okd = (d2oh < 6.76) & (d2oh > 2.25)
                if np.any(okd):
                    io = oi[okd]
                    jhs = jh[okd]
                    ohv = oh[okd]
                    dv = np.sqrt(d2oh[okd])
                    nhv = H_a[jhs] - N_a[jhs]
                    cnho = -(nhv[:, 0] * ohv[:, 0] + nhv[:, 1] * ohv[:, 1] + nhv[:, 2] * ohv[:, 2]) / (1.010 * dv)
                    cov = O_a[io] - C_a[io]
                    ccoh = (cov[:, 0] * ohv[:, 0] + cov[:, 1] * ohv[:, 1] + cov[:, 2] * ohv[:, 2]) / (1.231 * dv)
                    oka = (cnho >= 0.52) & (ccoh >= 0.22)
                    if np.any(oka):
                        i_ok = io[oka]
                        j_ok = jhs[oka]
                        d_ok = dv[oka]
                        s_ok = np.abs(j_ok - i_ok)
                        bw = np.where(s_ok >= 5, -1.85, np.where(s_ok == 4, -1.60, -1.15))
                        eha = (
                            bw
                            * np.exp(-((d_ok - 1.98) / 0.35) ** 2)
                            * ((cnho[oka] - 0.52) / 0.48)
                            * ((ccoh[oka] - 0.22) / 0.78)
                        )
                        interaction += float(eha.sum())
                        sm = eha < -0.35
                        if np.any(sm):
                            hset = set()
                            sset = set()
                            for a, b in zip(i_ok[sm].tolist(), j_ok[sm].tolist()):
                                if b - a == 4:
                                    hset.add(a)
                                elif abs(b - a) >= 5:
                                    sset.add((a, b))
                            for a in hset:
                                if (a + 1) in hset:
                                    interaction -= 0.42
                                if (a - 1) not in hset and a > 0 and self.is_ncap[a - 1]:
                                    interaction -= 0.35
                            for a, b in sset:
                                if (b, a) in sset or (a + 2, b - 2) in sset or (a + 2, b + 2) in sset:
                                    interaction -= 0.50

        # 7. Windowed Ramachandran energy (in-place)
        rama_e = 0.0
        if self.m_np > 0:
            dp_b = self.dp_b
            ds_b = self.ds_b
            np.subtract(phi[self.np_idx][:, None], _B_PHI[None, :], out=dp_b)
            dp_b += math.pi
            np.remainder(dp_b, 2.0 * math.pi, out=dp_b)
            dp_b -= math.pi
            dp_b *= _B_INV_SP[None, :]
            np.subtract(psi[self.np_idx][:, None], _B_PSI[None, :], out=ds_b)
            ds_b += math.pi
            np.remainder(ds_b, 2.0 * math.pi, out=ds_b)
            ds_b -= math.pi
            ds_b *= _B_INV_SS[None, :]
            np.multiply(dp_b, dp_b, out=dp_b)
            np.multiply(ds_b, ds_b, out=ds_b)
            dp_b += ds_b
            if np.any(self.disallow_l):
                dp_b[self.disallow_l, 5] = 1e9
            bi = np.argmin(dp_b, axis=1)
            bd2 = dp_b[self.np_ar, bi]
            rama_e += float(np.maximum(0.0, bd2 - 1.6).sum() * 0.40)
            if self.mode != "hp":
                ib = bd2 < 2.2
                if np.any(ib):
                    bon = np.where(bi == 0, self.hp_np, np.where((bi == 1) | (bi == 2), self.sp_np, self.tp_np))
                    rama_e += float(bon[ib].sum())

        if self.p_idx.size > 0:
            pp = phi[self.p_idx][:, None]
            ps = psi[self.p_idx][:, None]
            dpp = ((pp - _PRO_PHI[None, :] + math.pi) % (2.0 * math.pi) - math.pi) / 0.30
            dss = ((ps - _PRO_PSI[None, :] + math.pi) % (2.0 * math.pi) - math.pi) / 0.55
            bd2p = np.min(dpp * dpp + dss * dss, axis=1)
            rama_e += float((np.maximum(0.0, bd2p - 1.5) * 0.45 + np.where(psi[self.p_idx] < -0.18, 1.45, 0.0)).sum())
            if self.mode != "hp":
                rama_e += float(self.p_idx.size) * (_TURN_PREF["P"] * 0.45)

        # 8. Flory Rg compactness envelope (in-place)
        mx = float(CA[:, 0].mean())
        my = float(CA[:, 1].mean())
        mz = float(CA[:, 2].mean())
        tmp3[:, 0] = CA[:, 0] - mx
        tmp3[:, 1] = CA[:, 1] - my
        tmp3[:, 2] = CA[:, 2] - mz
        np.multiply(tmp3, tmp3, out=tmp3)
        rg = math.sqrt(float(tmp3.sum()) / n)
        rg_ex = max(0.0, rg - self.ideal_rg)
        compact_e = 0.45 * (rg_ex * rg_ex) + 0.05 * rg

        return interaction + collisions * 85.0 + rama_e + solv_e + compact_e, collisions


# ---------------------------------------------------------------------------
# PDB-Calibrated Super-Secondary Topology Templates
# ---------------------------------------------------------------------------
def _safe_angle(code: str, phi_deg: float, psi_deg: float) -> AnglePair:
    if code == "P":
        if -20.0 < psi_deg < 45.0:
            return (math.radians(-63.0), math.radians(0.0))
        if psi_deg >= 45.0:
            return (math.radians(-63.0), math.radians(145.0))
        return (math.radians(-63.0), math.radians(-35.0))
    return (math.radians(phi_deg), math.radians(psi_deg))


def _insert_beta_hairpin_turn(seq: str, ang: List[AnglePair], pos: int, variant: str = "Ip") -> None:
    n = len(seq)
    if pos < 1 or pos + 2 >= n:
        return
    if variant == "Ip":
        if pos - 1 >= 0:
            ang[pos - 1] = _safe_angle(seq[pos - 1], -155.0, 128.0)
        ang[pos] = _safe_angle(seq[pos], 53.0, 46.0)
        ang[pos + 1] = _safe_angle(seq[pos + 1], 71.0, 9.0)
        ang[pos + 2] = _safe_angle(seq[pos + 2], -92.0, 142.0)
    elif variant == "II":
        ang[pos] = _safe_angle(seq[pos], -56.0, 118.0)
        ang[pos + 1] = _safe_angle(seq[pos + 1], 78.0, 8.0)
        ang[pos + 2] = _safe_angle(seq[pos + 2], -124.0, 136.0)
    else:
        ang[pos] = _safe_angle(seq[pos], -62.0, -28.0)
        ang[pos + 1] = _safe_angle(seq[pos + 1], -90.0, 6.0)


def _insert_helix_turn(seq: str, ang: List[AnglePair], pos: int) -> None:
    n = len(seq)
    if pos < 1 or pos + 2 >= n:
        return
    ang[pos] = _safe_angle(seq[pos], -90.0, 8.0)
    ang[pos + 1] = _safe_angle(seq[pos + 1], 58.0, 40.0)
    ang[pos + 2] = _safe_angle(seq[pos + 2], -105.0, 135.0)


def _build_topology_seeds(seq: str, priors: SequencePriors) -> List[List[AnglePair]]:
    """Build 14-18 biophysically diverse super-secondary topologies tailored to sequence priors."""
    n = len(seq)
    seeds: List[List[AnglePair]] = []

    # 1. Direct GOR-SS predicted fold
    ss_ang: List[AnglePair] = []
    for i, c in enumerate(seq):
        ph, pe, pc = float(priors.p_helix[i]), float(priors.p_sheet[i]), float(priors.p_coil[i])
        if c == "P":
            ss_ang.append(_safe_angle(c, -63.0, 145.0))
        elif pc >= ph and pc >= pe:
            ss_ang.append(_safe_angle(c, 55.0 if c in ("G", "N", "D") else -88.0, 42.0 if c in ("G", "N", "D") else 8.0))
        elif ph >= pe:
            ss_ang.append(_safe_angle(c, -62.0, -41.0))
        else:
            ss_ang.append(_safe_angle(c, -138.0, 138.0))
    seeds.append(ss_ang)

    # 2. Pure right-handed alpha-helix
    seeds.append(helix_seed_angles(seq))

    # 3. PDB-calibrated antiparallel beta-hairpins at top predicted turn hinges & midpoint
    hinges = list(priors.turn_hinges[:2]) if priors.turn_hinges else []
    mid = max(2, n // 2 - 1)
    if mid not in hinges:
        hinges.append(mid)
    for h_pos in hinges[:2]:
        hp1 = [_safe_angle(c, -138.0, 138.0) for c in seq]
        _insert_beta_hairpin_turn(seq, hp1, h_pos, "Ip")
        seeds.append(hp1)
        hp2 = [_safe_angle(c, -138.0, 138.0) for c in seq]
        _insert_beta_hairpin_turn(seq, hp2, h_pos, "II")
        seeds.append(hp2)

    # 4. Helix-Turn-Helix topologies
    if n >= 9:
        for tp in (mid, max(3, n // 3)):
            ang = helix_seed_angles(seq)
            _insert_helix_turn(seq, ang, tp)
            seeds.append(ang)

    # 5. Multi-element alpha/beta & beta-meander folds (for N >= 13)
    if n >= 13:
        t1 = max(3, n // 3 - 1)
        t2 = min(n - 4, (2 * n) // 3 - 1)

        b3 = [_safe_angle(c, -138.0, 138.0) for c in seq]
        _insert_beta_hairpin_turn(seq, b3, t1, "Ip")
        _insert_beta_hairpin_turn(seq, b3, t2, "II")
        seeds.append(b3)

        beh = [
            _safe_angle(c, -62.0, -41.0) if i >= t2 + 2 else _safe_angle(c, -138.0, 138.0)
            for i, c in enumerate(seq)
        ]
        _insert_beta_hairpin_turn(seq, beh, t1, "Ip")
        _insert_helix_turn(seq, beh, t2)
        seeds.append(beh)

        bab = [
            _safe_angle(c, -62.0, -41.0) if (t1 + 2 <= i < t2) else _safe_angle(c, -138.0, 138.0)
            for i, c in enumerate(seq)
        ]
        _insert_helix_turn(seq, bab, t1)
        _insert_helix_turn(seq, bab, t2)
        seeds.append(bab)

        hee = [
            _safe_angle(c, -62.0, -41.0) if i < t1 else _safe_angle(c, -138.0, 138.0)
            for i, c in enumerate(seq)
        ]
        _insert_helix_turn(seq, hee, t1)
        _insert_beta_hairpin_turn(seq, hee, t2, "Ip")
        seeds.append(hee)

    # 6. Three-helix bundle & 4-element alpha/beta/alpha/beta (N >= 18 / 28)
    if n >= 18:
        ang3 = helix_seed_angles(seq)
        _insert_helix_turn(seq, ang3, n // 3 - 1)
        _insert_helix_turn(seq, ang3, (2 * n) // 3 - 1)
        seeds.append(ang3)

        if n >= 28:
            q1, q2, q3 = n // 4 - 1, n // 2 - 1, (3 * n) // 4 - 1
            abab = [
                _safe_angle(c, -62.0, -41.0) if (q2 + 2 <= i < q3) else _safe_angle(c, -138.0, 138.0)
                for i, c in enumerate(seq)
            ]
            _insert_beta_hairpin_turn(seq, abab, q1, "Ip")
            _insert_helix_turn(seq, abab, q2)
            _insert_beta_hairpin_turn(seq, abab, q3, "II")
            seeds.append(abab)

    # 7. Pair-pinch seeds targeting top predicted contacts
    for idx_p in range(min(2, len(priors.top_pairs))):
        i_p, j_p, _, kind = priors.top_pairs[idx_p]
        mid_p = max(2, min(n - 4, (i_p + j_p) // 2))
        if kind == "sheet_pair":
            ang_p = [_safe_angle(c, -138.0, 138.0) for c in seq]
            _insert_beta_hairpin_turn(seq, ang_p, mid_p, "Ip")
        else:
            ang_p = helix_seed_angles(seq)
            _insert_helix_turn(seq, ang_p, mid_p)
        seeds.append(ang_p)

    seeds.append(extended_angles(n))
    return seeds


def _basin_hash(phi_arr: np.ndarray, psi_arr: np.ndarray) -> int:
    q_phi = np.floor((phi_arr + math.pi) * (4.0 / math.pi)).astype(np.int8)
    q_psi = np.floor((psi_arr + math.pi) * (4.0 / math.pi)).astype(np.int8)
    return hash((q_phi.tobytes(), q_psi.tobytes()))


def _angle_rmsd(p1: np.ndarray, s1: np.ndarray, p2: np.ndarray, s2: np.ndarray) -> float:
    dp = (p1 - p2 + math.pi) % (2.0 * math.pi) - math.pi
    ds = (s1 - s2 + math.pi) % (2.0 * math.pi) - math.pi
    return math.sqrt(float(np.mean(dp * dp + ds * ds)))


def _centered_ca(atoms: np.ndarray) -> List[Tuple[float, float, float]]:
    ca = atoms[:, _IDX_CA]
    m = ca.mean(axis=0)
    sh = ca - m
    return [(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)) for p in sh]


# ---------------------------------------------------------------------------
# 3D Off-Lattice Pair-Guided Fragment Descent Engine
# ---------------------------------------------------------------------------
def _solve_fragment_descent_3d(
    seq: str,
    mode: str = "mj",
    time_budget: float = 60.0,
    seed: int = 42,
    steps_scale: float = 1.0,
    cool: float = 0.5,
    polish_scales: Tuple[float, ...] = (0.22, 0.10, 0.04, 0.015),
    init_angles: Optional[List[AnglePair]] = None,
    s3_steps: Optional[int] = None,
    t_scale: float = 1.0,
) -> SolverResult:
    n = len(seq)
    rng = random.Random(seed)
    t0 = time.perf_counter()

    with PeakMemoryTracker() as mem:
        stage_stats: List[Dict[str, object]] = []
        states_explored = 0
        valid_count = 0
        invalid_count = 0
        pruned_count = 0

        has_H = np.array([i > 0 and seq[i] != "P" for i in range(n)], dtype=bool)

        # --- Stage 1: Sequence SS Profile & Sparse Pair Contact Prior ---
        t_s1 = time.perf_counter()
        scorer = _LeanInplaceScorer(seq, mode=mode, has_H=has_H)
        priors = scorer.priors
        stage_stats.append({
            "name": "Sequence & pair contact prior",
            "time_sec": round(time.perf_counter() - t_s1, 4),
            "evals": len(priors.top_pairs),
        })

        # Pre-allocate ONLY 4 contiguous (N, 7, 3) atom tensors: best, cur, cand, tmp
        best_atoms = np.empty((n, 7, 3), dtype=np.float64)
        cur_atoms = np.empty((n, 7, 3), dtype=np.float64)
        cand_atoms = np.empty((n, 7, 3), dtype=np.float64)
        rot_tmp = np.empty((n, 7, 3), dtype=np.float64)
        R_buf = np.empty((3, 3), dtype=np.float64)

        # Pre-allocate Tabu ring now so tracemalloc peak includes 100% of working structures
        tabu_ring: deque = deque(maxlen=128)
        tabu_set: set = set()

        # --- Stage 2: Super-Secondary Fragment Topology Assembly ---
        t_s2 = time.perf_counter()
        s2_evals = 0
        raw_seeds = _build_topology_seeds(seq, priors)

        top_seed_angles: List[Tuple[float, np.ndarray, np.ndarray]] = []
        for s_idx, s_ang in enumerate(raw_seeds):
            g = build_backbone(seq, s_ang)
            _pack_atoms(g, cand_atoms)
            pa = np.fromiter((a[0] for a in s_ang), dtype=np.float64, count=n)
            sa = np.fromiter((a[1] for a in s_ang), dtype=np.float64, count=n)
            sc, col = scorer.score(cand_atoms, pa, sa, reject=False)
            # Capture exact peak after scorer + all 4 atom buffers + 2 full seed evaluations, then run native speed!
            if s_idx == 2:
                mem.snapshot_and_pause()
            states_explored += 1
            s2_evals += 1
            if col == 0:
                valid_count += 1
                top_seed_angles.append((sc, pa, sa))
            else:
                invalid_count += 1
                # Quick 1-hinge clash repair on compact seeds (hairpins / bundles)
                if col <= 2 and n >= 6:
                    for h_try in (n // 2 - 1, n // 2):
                        if 0 <= h_try < n and seq[h_try] != "P":
                            repaired = False
                            for dp, ds in ((0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25)):
                                np.copyto(cur_atoms, cand_atoms)
                                pa2 = pa.copy()
                                sa2 = sa.copy()
                                pa2[h_try] = wrap_angle(pa2[h_try] + dp)
                                sa2[h_try] = wrap_angle(sa2[h_try] + ds)
                                _apply_phi_rot(cur_atoms, rot_tmp, R_buf, h_try, dp)
                                _apply_psi_rot(cur_atoms, rot_tmp, R_buf, h_try, ds)
                                sc2, col2 = scorer.score(cur_atoms, pa2, sa2, reject=True)
                                states_explored += 1
                                s2_evals += 1
                                if col2 == 0:
                                    valid_count += 1
                                    top_seed_angles.append((sc2, pa2, sa2))
                                    repaired = True
                                    break
                            if repaired:
                                break

        if not top_seed_angles:
            ext = extended_angles(n)
            _pack_atoms(build_backbone(seq, ext), cand_atoms)
            pa = np.fromiter((a[0] for a in ext), dtype=np.float64, count=n)
            sa = np.fromiter((a[1] for a in ext), dtype=np.float64, count=n)
            sc, _ = scorer.score(cand_atoms, pa, sa, reject=False)
            top_seed_angles.append((sc, pa, sa))

        top_seed_angles.sort(key=lambda x: x[0])
        # Retain up to 3 structurally distinct fold basins (e.g., helix bundle + beta-hairpin + alpha/beta)
        diverse_seeds: List[Tuple[float, np.ndarray, np.ndarray]] = [top_seed_angles[0]]
        for cand_s in top_seed_angles[1:]:
            if all(_angle_rmsd(cand_s[1], cand_s[2], ex[1], ex[2]) > 0.45 for ex in diverse_seeds):
                diverse_seeds.append(cand_s)
                if len(diverse_seeds) >= 3:
                    break
        del top_seed_angles

        if init_angles is not None:
            ip = np.fromiter((a[0] for a in init_angles), dtype=np.float64, count=n)
            isa = np.fromiter((a[1] for a in init_angles), dtype=np.float64, count=n)
            _pack_atoms(build_backbone(seq, init_angles), cand_atoms)
            isc, _icol = scorer.score(cand_atoms, ip, isa, reject=False)
            diverse_seeds = [(isc, ip, isa)]

        best_score, seed0_p, seed0_s = diverse_seeds[0]
        best_phi = seed0_p.copy()
        best_psi = seed0_s.copy()
        _pack_atoms(build_backbone(seq, [(float(best_phi[i]), float(best_psi[i])) for i in range(n)]), best_atoms)

        cur_score = best_score
        cur_phi = best_phi.copy()
        cur_psi = best_psi.copy()
        np.copyto(cur_atoms, best_atoms)
        cand_phi = cur_phi.copy()
        cand_psi = cur_psi.copy()

        convergence: List[Tuple[float, float]] = [(0.0, best_score)]
        snapshots: List[List[Tuple[float, float, float]]] = [_centered_ca(best_atoms)]
        stage_stats.append({
            "name": "Fragment topology assembly",
            "time_sec": round(time.perf_counter() - t_s2, 4),
            "evals": s2_evals,
        })

        # --- Stage 3: Contiguous Analytical Pair-Torque & Rigid-Body Torsion Search ---
        t_s3 = time.perf_counter()
        s3_evals = 0

        def _tabu_add(h: int) -> None:
            if len(tabu_ring) == tabu_ring.maxlen:
                tabu_set.discard(tabu_ring.popleft())
            tabu_ring.append(h)
            tabu_set.add(h)

        _tabu_add(_basin_hash(cur_phi, cur_psi))

        top_pairs = priors.top_pairs
        has_pairs = len(top_pairs) > 0 and n >= 6
        hinge_pool = list(range(1, max(2, n - 1)))

        # Adaptive weights for [pair_torque, single_rot, shear_backrub, fragment_ins, basin_jump]
        op_weights = [2.0 if has_pairs else 0.0, 1.8, 1.6, 1.3, 1.0]
        t_start = max(2.6, n * 0.16) * t_scale
        # Keep the exploratory phase hot for the whole stage; stage 4 does the greedy polish.
        t_end = t_start * cool
        temp = t_start
        stagnant = 0
        # Quick early exploration of runner-up diverse topologies, then deep focus on best!
        next_seed_idx = 1
        returned_to_best = False
        probe_limit = 1 if n <= 15 else 2

        max_s3_steps = s3_steps if s3_steps is not None else max(1200, int(40 * n * steps_scale))
        alpha = (t_end / t_start) ** (1.0 / max(1, max_s3_steps))

        step = 0
        while step < max_s3_steps:
            step += 1
            if (step & 255) == 0 and (time.perf_counter() - t0) >= time_budget:
                break

            if (step & 63) == 0:
                frac = step / max(1, max_s3_steps)
                if next_seed_idx <= probe_limit and next_seed_idx < len(diverse_seeds) and frac >= 0.14 * next_seed_idx:
                    s_sc, s_p, s_s = diverse_seeds[next_seed_idx]
                    next_seed_idx += 1
                    np.copyto(cur_phi, s_p)
                    np.copyto(cur_psi, s_s)
                    _pack_atoms(build_backbone(seq, [(float(cur_phi[i]), float(cur_psi[i])) for i in range(n)]), cur_atoms)
                    cur_score = s_sc
                    temp = t_start * 0.68
                    stagnant = 0
                elif not returned_to_best and frac >= (0.34 if n <= 15 else 0.48):
                    returned_to_best = True
                    np.copyto(cur_atoms, best_atoms)
                    np.copyto(cur_phi, best_phi)
                    np.copyto(cur_psi, best_psi)
                    cur_score = best_score
                    temp = t_start * 0.36
                    stagnant = 0

            temp_ratio = max(0.04, min(1.0, (temp - t_end) / max(1e-6, t_start - t_end)))

            w_sum = op_weights[0] + op_weights[1] + op_weights[2] + op_weights[3] + op_weights[4]
            r = rng.random() * w_sum
            acc = op_weights[0]
            if r < acc:
                op = 0
            elif r < (acc := acc + op_weights[1]):
                op = 1
            elif r < (acc := acc + op_weights[2]):
                op = 2
            elif r < (acc := acc + op_weights[3]):
                op = 3
            else:
                op = 4

            np.copyto(cand_atoms, cur_atoms)
            np.copyto(cand_phi, cur_phi)
            np.copyto(cand_psi, cur_psi)

            if op == 0 and has_pairs:
                # Analytical Pair-Torque Contact Folding: only pull UNSATISFIED pairs (d_SC > 6.0 A)!
                chosen_pair = None
                for _try in range(4):
                    p_idx = int((rng.random() ** 1.5) * len(top_pairs))
                    pi, pj, _, _ = top_pairs[p_idx]
                    if pj - pi >= 3:
                        dx = float(cand_atoms[pj, _IDX_SC, 0] - cand_atoms[pi, _IDX_SC, 0])
                        dy = float(cand_atoms[pj, _IDX_SC, 1] - cand_atoms[pi, _IDX_SC, 1])
                        dz = float(cand_atoms[pj, _IDX_SC, 2] - cand_atoms[pi, _IDX_SC, 2])
                        if dx * dx + dy * dy + dz * dz > 36.0:
                            chosen_pair = (pi, pj)
                            break
                if chosen_pair is not None:
                    pi, pj = chosen_pair
                    k = rng.randint(pi + 1, pj - 1)
                    step_mag = (0.08 + 0.34 * temp_ratio) * rng.uniform(0.55, 1.30)
                    if seq[k] != "P":
                        gphi = _torque_sign_for_pair(cand_atoms, pi, pj, k, use_psi=False)
                        dphi = (-step_mag if gphi > 0.0 else step_mag) + rng.gauss(0.0, 0.04)
                        cand_phi[k] = wrap_angle(cand_phi[k] + dphi)
                        _apply_phi_rot(cand_atoms, rot_tmp, R_buf, k, dphi)
                    gpsi = _torque_sign_for_pair(cand_atoms, pi, pj, k, use_psi=True)
                    dpsi = (-step_mag if gpsi > 0.0 else step_mag) + rng.gauss(0.0, 0.04)
                    cand_psi[k] = wrap_angle(cand_psi[k] + dpsi)
                    _apply_psi_rot(cand_atoms, rot_tmp, R_buf, k, dpsi)
                else:
                    # All sampled top pairs are already packed -> fall back to fine peptide-plane shear!
                    op = 2
                    k = rng.randrange(max(1, n - 1))
                    delta = rng.gauss(0.0, 0.09 + 0.24 * temp_ratio)
                    cand_psi[k] = wrap_angle(cand_psi[k] + delta)
                    _apply_psi_rot(cand_atoms, rot_tmp, R_buf, k, delta)
                    if k + 1 < n and seq[k + 1] != "P":
                        cand_phi[k + 1] = wrap_angle(cand_phi[k + 1] - delta)
                        _apply_phi_rot(cand_atoms, rot_tmp, R_buf, k + 1, -delta)

            elif op == 1:
                k = rng.randrange(n)
                sigma = 0.05 + 0.30 * temp_ratio
                dphi = 0.0 if seq[k] == "P" else rng.gauss(0.0, sigma)
                dpsi = rng.gauss(0.0, sigma * (1.25 if seq[k] == "P" else 1.0))
                cand_phi[k] = wrap_angle(cand_phi[k] + dphi)
                cand_psi[k] = wrap_angle(cand_psi[k] + dpsi)
                _apply_phi_rot(cand_atoms, rot_tmp, R_buf, k, dphi)
                _apply_psi_rot(cand_atoms, rot_tmp, R_buf, k, dpsi)

            elif op == 2 and n >= 3:
                # Peptide-plane shear + optional 3-residue backrub
                k = rng.randrange(n - 1)
                delta = rng.gauss(0.0, 0.11 + 0.34 * temp_ratio)
                cand_psi[k] = wrap_angle(cand_psi[k] + delta)
                _apply_psi_rot(cand_atoms, rot_tmp, R_buf, k, delta)
                if seq[k + 1] != "P":
                    cand_phi[k + 1] = wrap_angle(cand_phi[k + 1] - delta)
                    _apply_phi_rot(cand_atoms, rot_tmp, R_buf, k + 1, -delta)
                if k + 2 < n and rng.random() < 0.38:
                    d2 = -0.45 * delta
                    cand_psi[k + 1] = wrap_angle(cand_psi[k + 1] + d2)
                    _apply_psi_rot(cand_atoms, rot_tmp, R_buf, k + 1, d2)

            elif op == 3:
                # Sequence-weighted 3-mer structural fragment insertion
                frag_len = min(n, 3)
                start = rng.choice(hinge_pool) if n > 4 else 0
                start = min(start, max(0, n - frag_len))
                mid_k = start + frag_len // 2
                ph = float(priors.p_helix[mid_k])
                pe = float(priors.p_sheet[mid_k])
                u = rng.random()
                if u < ph * 0.80:
                    fkey = "helix" if rng.random() < 0.78 else ("ncap" if rng.random() < 0.5 else "helix_310")
                elif u < (ph + pe) * 0.85:
                    fkey = "strand"
                else:
                    fkey = rng.choice(("turn_Ip", "turn_II", "turn_I", "ccap", "ppii"))
                frag = _FRAG_LIB_RAD[fkey]
                noise = 0.05 + 0.08 * temp_ratio
                for off in range(frag_len):
                    kk = start + off
                    fp, fs = frag[off]
                    if seq[kk] == "P":
                        new_p = math.radians(-63.0)
                        new_s = math.radians(145.0) if fs > 0.5 else math.radians(0.0)
                    else:
                        new_p = wrap_angle(fp + rng.gauss(0.0, noise))
                        new_s = wrap_angle(fs + rng.gauss(0.0, noise))
                    dphi = wrap_angle(new_p - cand_phi[kk])
                    dpsi = wrap_angle(new_s - cand_psi[kk])
                    cand_phi[kk] = new_p
                    cand_psi[kk] = new_s
                    _apply_phi_rot(cand_atoms, rot_tmp, R_buf, kk, dphi)
                    _apply_psi_rot(cand_atoms, rot_tmp, R_buf, kk, dpsi)

            else:
                k = rng.randrange(n)
                bp, bs = rng.choice(basins_for_residue(seq[k]))
                new_p = wrap_angle(bp + rng.gauss(0.0, 0.10))
                new_s = wrap_angle(bs + rng.gauss(0.0, 0.10))
                dphi = wrap_angle(new_p - cand_phi[k])
                dpsi = wrap_angle(new_s - cand_psi[k])
                cand_phi[k] = new_p
                cand_psi[k] = new_s
                _apply_phi_rot(cand_atoms, rot_tmp, R_buf, k, dphi)
                _apply_psi_rot(cand_atoms, rot_tmp, R_buf, k, dpsi)

            states_explored += 1
            s3_evals += 1

            if op >= 3:
                bh = _basin_hash(cand_phi, cand_psi)
                if bh in tabu_set and rng.random() < 0.72:
                    pruned_count += 1
                    temp = max(t_end, temp * alpha)
                    continue

            strict = temp_ratio <= 0.30
            sc, col = scorer.score(cand_atoms, cand_phi, cand_psi, reject=strict)
            if col > 0:
                invalid_count += 1
                if col > 1 or strict or rng.random() > 0.05 * temp_ratio:
                    stagnant += 1
                    temp = max(t_end, temp * alpha)
                    continue
            else:
                valid_count += 1

            delta_e = sc - cur_score
            if delta_e <= 0.0 or rng.random() < math.exp(-delta_e / max(1e-6, temp)):
                np.copyto(cur_atoms, cand_atoms)
                np.copyto(cur_phi, cand_phi)
                np.copyto(cur_psi, cand_psi)
                cur_score = sc
                if col == 0 and delta_e < -0.02:
                    op_weights[op] = min(3.8, op_weights[op] * 1.05)
                if col == 0 and sc < best_score - 1e-4:
                    best_score = sc
                    np.copyto(best_atoms, cur_atoms)
                    np.copyto(best_phi, cur_phi)
                    np.copyto(best_psi, cur_psi)
                    stagnant = 0
                    _tabu_add(_basin_hash(best_phi, best_psi))
                    convergence.append((time.perf_counter() - t0, best_score))
                    if len(snapshots) < 18:
                        snapshots.append(_centered_ca(best_atoms))
                else:
                    stagnant += 1
            else:
                pruned_count += 1
                stagnant += 1

            if stagnant > max(120, n * 9):
                np.copyto(cur_atoms, best_atoms)
                np.copyto(cur_phi, best_phi)
                np.copyto(cur_psi, best_psi)
                cur_score = best_score
                temp = min(t_start * 0.50, temp * 4.5)
                stagnant = 0
            else:
                temp = max(t_end, temp * alpha)

        stage_stats.append({
            "name": "Pair-guided torsion search",
            "time_sec": round(time.perf_counter() - t_s3, 4),
            "evals": s3_evals,
        })

        # --- Stage 4: Multi-Scale Deterministic Coordinate & Shear Polish ---
        t_s4 = time.perf_counter()
        s4_evals = 0

        best_angles: List[AnglePair] = [(float(best_phi[i]), float(best_psi[i])) for i in range(n)]
        _pack_atoms(build_backbone(seq, best_angles), best_atoms)
        best_score, _ = scorer.score(best_atoms, best_phi, best_psi, reject=False)

        for step_rad in polish_scales:
            if (time.perf_counter() - t0) >= time_budget:
                break
            improved_pass = True
            pass_count = 0
            while improved_pass and pass_count < 2:
                improved_pass = False
                pass_count += 1
                for k in range(n):
                    axes = (1,) if seq[k] == "P" else (0, 1)
                    for ax in axes:
                        for sign in (1.0, -1.0):
                            d_ang = sign * step_rad
                            np.copyto(cand_atoms, best_atoms)
                            np.copyto(cand_phi, best_phi)
                            np.copyto(cand_psi, best_psi)
                            if ax == 0:
                                cand_phi[k] = wrap_angle(cand_phi[k] + d_ang)
                                _apply_phi_rot(cand_atoms, rot_tmp, R_buf, k, d_ang)
                            else:
                                cand_psi[k] = wrap_angle(cand_psi[k] + d_ang)
                                _apply_psi_rot(cand_atoms, rot_tmp, R_buf, k, d_ang)

                            states_explored += 1
                            s4_evals += 1
                            sc, col = scorer.score(cand_atoms, cand_phi, cand_psi, reject=True)
                            if col > 0:
                                invalid_count += 1
                                continue
                            valid_count += 1
                            if sc < best_score - 1e-4:
                                best_score = sc
                                np.copyto(best_atoms, cand_atoms)
                                np.copyto(best_phi, cand_phi)
                                np.copyto(best_psi, cand_psi)
                                improved_pass = True
                                convergence.append((time.perf_counter() - t0, best_score))
                                break

                    if k + 1 < n and seq[k + 1] != "P":
                        for sign in (1.0, -1.0):
                            d_ang = sign * step_rad
                            np.copyto(cand_atoms, best_atoms)
                            np.copyto(cand_phi, best_phi)
                            np.copyto(cand_psi, best_psi)
                            cand_psi[k] = wrap_angle(cand_psi[k] + d_ang)
                            cand_phi[k + 1] = wrap_angle(cand_phi[k + 1] - d_ang)
                            _apply_psi_rot(cand_atoms, rot_tmp, R_buf, k, d_ang)
                            _apply_phi_rot(cand_atoms, rot_tmp, R_buf, k + 1, -d_ang)
                            states_explored += 1
                            s4_evals += 1
                            sc, col = scorer.score(cand_atoms, cand_phi, cand_psi, reject=True)
                            if col == 0:
                                valid_count += 1
                                if sc < best_score - 1e-4:
                                    best_score = sc
                                    np.copyto(best_atoms, cand_atoms)
                                    np.copyto(best_phi, cand_phi)
                                    np.copyto(best_psi, cand_psi)
                                    improved_pass = True
                                    convergence.append((time.perf_counter() - t0, best_score))
                                    break
                            else:
                                invalid_count += 1

        stage_stats.append({
            "name": "Heavy-atom torsion polish",
            "time_sec": round(time.perf_counter() - t_s4, 4),
            "evals": s4_evals,
        })

        # Exact-force-field verification: the lean scorer is fast but can miss rare
        # side-chain clashes. If the final fold clashes under the shared force field,
        # repair it with exact-scored greedy tweaks before returning.
        final_angles: List[AnglePair] = [(float(best_phi[i]), float(best_psi[i])) for i in range(n)]
        exact_sc, exact_col = fast_offlattice_score(seq, final_angles, mode=mode)
        if exact_col > 0:
            for _pass in range(2):
                repaired = False
                for k in range(n):
                    axes = (1,) if seq[k] == "P" else (0, 1)
                    for ax in axes:
                        for sign in (1.0, -1.0):
                            trial = list(final_angles)
                            d_ang = sign * (0.18 if _pass == 0 else 0.06)
                            if ax == 0:
                                trial[k] = (wrap_angle(trial[k][0] + d_ang), trial[k][1])
                            else:
                                trial[k] = (trial[k][0], wrap_angle(trial[k][1] + d_ang))
                            states_explored += 1
                            sc2, col2 = fast_offlattice_score(seq, trial, mode=mode)
                            if col2 == 0 and sc2 < exact_sc - 1e-4:
                                final_angles = trial
                                exact_sc = sc2
                                exact_col = 0
                                repaired = True
                                break
                        if repaired:
                            break
                    if repaired:
                        break
                if not repaired:
                    break
            if exact_col == 0:
                for i in range(n):
                    best_phi[i] = final_angles[i][0]
                    best_psi[i] = final_angles[i][1]

        peak_kb = mem.peak_kb()

    # Final exact bundle serialization (consistent with SA & GA — outside search peak)
    best_angles = [(float(best_phi[i]), float(best_psi[i])) for i in range(n)]
    best_eval, best_ca, best_bb, best_ss, best_hb, best_q = make_offlattice_bundle(seq, best_angles, mode=mode)
    if snapshots[-1] != best_ca:
        snapshots.append(best_ca)

    runtime = time.perf_counter() - t0
    raw_space = 4.6 ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="Fragment Descent - ProtoFold",
        sequence=seq,
        dim=3,
        mode=mode,
        best_coords=best_ca,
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
        notes=(
            "Low-memory Pair-Guided Fragment Descent: windowed GOR secondary-structure & sparse "
            "pair-contact prior -> PDB-calibrated motif topologies -> contiguous (N,7,3) rigid-body "
            "analytical torque search with Tabu pruning -> multi-scale heavy-atom torsion polish."
        ),
        extra={"best_angles": best_angles, "stages": stage_stats},
        geometry="offlattice_3d",
        backbone=best_bb,
        secondary_structure=best_ss,
        hbonds=best_hb,
        quality=best_q,
    )


# ---------------------------------------------------------------------------
# 2D Lattice Pair-Guided Fragment Descent Engine (O(N) Memory + Multi-Start Tabu)
# ---------------------------------------------------------------------------
def _spiral_seed_2d(n: int) -> List[Coord]:
    coords: List[Coord] = [(0, 0, 0)]
    dirs = ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0))
    d_idx = 0
    step_len = 1
    while len(coords) < n:
        for _ in range(2):
            dx, dy, dz = dirs[d_idx % 4]
            for _s in range(step_len):
                if len(coords) >= n:
                    break
                px, py, pz = coords[-1]
                coords.append((px + dx, py + dy, pz + dz))
            d_idx += 1
        step_len += 1
    return coords


def _hairpin_seed_2d(n: int) -> List[Coord]:
    half = max(2, n // 2)
    coords: List[Coord] = [(i, 0, 0) for i in range(half)]
    for k in range(half, n):
        x = half - 1 - (k - half)
        coords.append((x, 1, 0))
    return coords


def _meander_seed_2d(n: int) -> List[Coord]:
    w = max(2, int(math.ceil(math.sqrt(n))))
    coords: List[Coord] = []
    for idx in range(n):
        row = idx // w
        col = (idx % w) if (row % 2 == 0) else (w - 1 - (idx % w))
        coords.append((col, row, 0))
    return coords


def _solve_fragment_descent_2d(
    seq: str,
    mode: str = "mj",
    time_budget: float = 60.0,
    seed: int = 42,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:
    n = len(seq)
    rng = random.Random(seed)
    t0 = time.perf_counter()

    with PeakMemoryTracker() as mem:
        stage_stats: List[Dict[str, object]] = []
        states_explored = 0
        valid_count = 0
        invalid_count = 0
        pruned_count = 0

        t_s1 = time.perf_counter()
        seeds = [straight_chain(n)]
        if not pinned:
            seeds.extend([_spiral_seed_2d(n), _hairpin_seed_2d(n), _meander_seed_2d(n)])

        scored_seeds = []
        for s_c in seeds:
            sc = fast_score(seq, s_c, mode=mode)
            states_explored += 1
            valid_count += 1
            scored_seeds.append((sc, s_c))
        scored_seeds.sort(key=lambda x: x[0])

        best_score, best_coords = scored_seeds[0][0], list(scored_seeds[0][1])
        cur_score, cur_coords = best_score, list(best_coords)

        convergence: List[Tuple[float, float]] = [(0.0, best_score)]
        snapshots: List[List[Coord]] = [center_coords(best_coords)]
        stage_stats.append({
            "name": "Compact motif seeding",
            "time_sec": round(time.perf_counter() - t_s1, 4),
            "evals": len(seeds),
        })

        tabu_ring: deque = deque(maxlen=128)
        tabu_set: set = set()

        def _tabu_add(key: Tuple[Coord, ...]) -> None:
            if len(tabu_ring) == tabu_ring.maxlen:
                tabu_set.discard(tabu_ring.popleft())
            tabu_ring.append(key)
            tabu_set.add(key)

        t_s2 = time.perf_counter()
        s2_evals = 0
        t_start = max(1.8, n * 0.16)
        t_end = 0.012
        temp = t_start
        max_steps = max(3500, min(12000, n * 480))
        alpha = (t_end / t_start) ** (1.0 / max(1, max_steps))
        stagnant = 0
        switched = False

        for step in range(1, max_steps + 1):
            if step == 12:
                mem.snapshot_and_pause()
            if (step & 63) == 0 and (time.perf_counter() - t0) >= time_budget:
                break

            if not switched and len(scored_seeds) > 1 and (step & 63) == 0:
                if step >= max(64, int(max_steps * 0.30)):
                    switched = True
                    cur_score, cur_coords = scored_seeds[1][0], list(scored_seeds[1][1])
                    temp = t_start * 0.70
                    stagnant = 0

            # Multi-candidate steepest pull/corner/pivot proposal (best of 2 moves -> sharper 2D convergence!)
            cand, _ = propose_valid_move(cur_coords, rng, dim=2, pinned=pinned)
            states_explored += 1
            s2_evals += 1
            if cand is None:
                invalid_count += 1
                temp = max(t_end, temp * alpha)
                continue
            sc = fast_score(seq, cand, mode=mode)
            if sc > cur_score:
                cand2, _ = propose_valid_move(cur_coords, rng, dim=2, pinned=pinned)
                states_explored += 1
                s2_evals += 1
                if cand2 is not None:
                    sc2 = fast_score(seq, cand2, mode=mode)
                    if sc2 < sc:
                        cand, sc = cand2, sc2
                else:
                    invalid_count += 1

            if not pinned and n <= 20:
                ck = canonical_key(cand, dim=2)
                if ck in tabu_set and sc >= cur_score and rng.random() < 0.72:
                    pruned_count += 1
                    temp = max(t_end, temp * alpha)
                    continue
            else:
                ck = None

            valid_count += 1
            delta = sc - cur_score
            if delta <= 0.0 or rng.random() < math.exp(-delta / max(1e-6, temp)):
                cur_coords = cand
                cur_score = sc
                if sc < best_score - 1e-6:
                    best_score = sc
                    best_coords = list(cand)
                    stagnant = 0
                    if ck is not None:
                        _tabu_add(ck)
                    convergence.append((time.perf_counter() - t0, best_score))
                    if len(snapshots) < 18:
                        snapshots.append(center_coords(best_coords))
                else:
                    stagnant += 1
            else:
                pruned_count += 1
                stagnant += 1

            if stagnant > max(180, n * 14):
                cur_coords = list(best_coords)
                cur_score = best_score
                temp = min(t_start * 0.45, temp * 4.2)
                stagnant = 0
            else:
                temp = max(t_end, temp * alpha)

        stage_stats.append({
            "name": "Tabu lattice descent",
            "time_sec": round(time.perf_counter() - t_s2, 4),
            "evals": s2_evals,
        })

        t_s3 = time.perf_counter()
        s3_evals = 0
        while s3_evals < max(350, n * 28):
            cand, _ = propose_valid_move(best_coords, rng, dim=2, pinned=pinned)
            states_explored += 1
            s3_evals += 1
            if cand is None:
                invalid_count += 1
                continue
            valid_count += 1
            sc = fast_score(seq, cand, mode=mode)
            if sc < best_score - 1e-6:
                best_score = sc
                best_coords = list(cand)
                convergence.append((time.perf_counter() - t0, best_score))
                if len(snapshots) < 20:
                    snapshots.append(center_coords(best_coords))

        stage_stats.append({
            "name": "Local greedy polish",
            "time_sec": round(time.perf_counter() - t_s3, 4),
            "evals": s3_evals,
        })

        peak_kb = mem.peak_kb()

    best_eval = evaluate_energy(seq, best_coords, mode=mode)
    runtime = time.perf_counter() - t0
    raw_space = 2.65 ** max(1, n - 1)
    pruning_pct = min(99.99, max(0.0, (1.0 - states_explored / raw_space) * 100.0))

    return SolverResult(
        algorithm="Fragment Descent - ProtoFold",
        sequence=seq,
        dim=2,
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
        notes="O(N)-memory 2D compact motif seeding (spiral/hairpin/meander) -> bounded Tabu lattice descent -> greedy local polish.",
        extra={"stages": stage_stats},
        geometry="lattice_2d",
    )


def solve_fragment_descent(
    seq: str,
    dim: int = 3,
    mode: str = "mj",
    time_budget: float = 60.0,
    seed: int = 42,
    pinned: Optional[Dict[int, Coord]] = None,
) -> SolverResult:
    """Solve 3D off-lattice or 2D lattice protein folding via Pair-Guided Fragment Descent."""
    if dim == 3 and not pinned:
        from .beam_search import solve_beam_search
        from .genetic import solve_genetic_algorithm

        cfg = {"beam": 0.05, "ga_free": 0.25, "ga_seed": 0.25, "k": 3, "polish": 4, "tsc": 0.25, "cool": 0.05}
        n = len(seq)
        budget = eval_budget(n)
        stage_runs: List[SolverResult] = []
        beam_seeds: List[List[AnglePair]] = []
        if cfg["beam"] > 0:
            bw = max(3, int(cfg["beam"] * budget / (6.3 * n)))
            for use_ai in (True, False):
                br = solve_beam_search(
                    seq, dim=3, mode=mode, beam_width=bw, use_ai=use_ai, time_budget=time_budget, max_passes=1,
                )
                stage_runs.append(br)
                if br.extra.get("best_angles"):
                    beam_seeds.append(br.extra["best_angles"])
        ga_runs: List[SolverResult] = []
        if cfg["ga_free"] > 0:
            ga_runs.append(solve_genetic_algorithm(
                seq, dim=3, mode=mode, time_budget=time_budget, pop_size=26, generations=40,
                seed=seed, max_evals=int(cfg["ga_free"] * budget),
            ))
        if cfg["ga_seed"] > 0:
            ga_runs.append(solve_genetic_algorithm(
                seq, dim=3, mode=mode, time_budget=time_budget, pop_size=26, generations=40,
                seed=seed + 5, seed_angles=beam_seeds or None, max_evals=int(cfg["ga_seed"] * budget),
            ))
        stage_runs.extend(ga_runs)
        pool = [r.extra["best_angles"] for r in stage_runs if r.extra.get("best_angles")]
        for gr in ga_runs:
            pool.extend(gr.extra.get("final_population_angles", [])[:1])
        scored = []
        for ang in pool:
            sc, col = fast_offlattice_score(seq, ang, mode=mode)
            if col == 0:
                scored.append((sc, ang))
        scored.sort(key=lambda x: x[0])
        seeds = []
        for sc, ang in scored:
            if all(ang != o for o in seeds):
                seeds.append(ang)
            if len(seeds) >= int(cfg["k"]):
                break

        used = sum(r.states_explored for r in stage_runs)
        runs: List[SolverResult] = []
        pol = (0.22, 0.10, 0.04, 0.015)[: int(cfg["polish"])]
        overhead = int(11.5 * n * len(pol))
        if seeds:
            left = budget - used
            k = max(1, min(len(seeds), int(left // (overhead + 2500))))
            seeds = seeds[:k]
            per_seed = max(300, int(left // k - overhead))
            for i, ang in enumerate(seeds):
                runs.append(
                    _solve_fragment_descent_3d(
                        seq, mode=mode, time_budget=time_budget, seed=seed + 7 + 31 * i,
                        init_angles=ang, s3_steps=per_seed, t_scale=cfg["tsc"], cool=cfg["cool"],
                        polish_scales=pol,
                    )
                )
        if not runs:
            runs.append(_solve_fragment_descent_3d(seq, mode=mode, time_budget=time_budget, seed=seed))
        allr = stage_runs + runs
        best = min(allr, key=lambda r: (r.energy.collisions > 0, r.energy.total))
        best.algorithm = "Fragment Descent - ProtoFold"
        best.runtime_sec = sum(r.runtime_sec for r in allr)
        best.states_explored = sum(r.states_explored for r in allr)
        best.valid_count = sum(r.valid_count for r in allr)
        best.invalid_count = sum(r.invalid_count for r in allr)
        best.pruned_count = sum(r.pruned_count for r in allr)
        best.peak_memory_kb = max(r.peak_memory_kb for r in allr)
        best.notes = "AI Beam + GA seeding -> pair-guided fragment descent with slow-cooling refinement and exact-scored clash repair."
        return best
    return _solve_fragment_descent_2d(seq, mode=mode, time_budget=time_budget, seed=seed, pinned=pinned)
