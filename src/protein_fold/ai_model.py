"""Pure-NumPy Neural Value Estimator trained from scratch to guide Beam Search & A* (2D Lattice & 3D Off-Lattice)."""

import math
import os
import random
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .biology import AA_BY_CODE, HYDROPHOBIC_CODES, VALID_CODES
from .energy import fast_score
from .lattice import Coord, directions_for, straight_chain
from .moves import propose_valid_move

FEATURE_DIM = 14
AnyCoord = Tuple[Union[int, float], Union[int, float], Union[int, float]]


def extract_partial_features(
    seq: str,
    coords: Sequence[AnyCoord],
    current_inter: float,
    dim: int,
    step_scale: Optional[float] = None,
    free_tip_override: Optional[float] = None,
) -> np.ndarray:
    """Convert a partial conformation + remaining sequence into a scale-invariant 14-dim feature vector."""
    n = len(seq)
    k = len(coords)
    rem = max(0, n - k)
    frac_done = k / max(1, n)

    # Auto-detect Angstrom scale (3.8 A per CA-CA step) vs unit lattice (1.0)
    if step_scale is None:
        is_float_3d = dim == 3 and k >= 2 and any(isinstance(v, float) for v in coords[1])
        scale = 3.80 if is_float_3d else 1.0
    else:
        scale = step_scale
    inv_s = 1.0 / max(1e-6, scale)

    # Spatial compactness of placed prefix (normalized by bond length)
    cx = sum(p[0] for p in coords) / k
    cy = sum(p[1] for p in coords) / k
    cz = sum(p[2] for p in coords) / k
    rg2 = sum(
        ((p[0] - cx) * inv_s) ** 2 + ((p[1] - cy) * inv_s) ** 2 + ((p[2] - cz) * inv_s) ** 2
        for p in coords
    ) / k
    end_to_end = math.sqrt(
        ((coords[-1][0] - coords[0][0]) * inv_s) ** 2
        + ((coords[-1][1] - coords[0][1]) * inv_s) ** 2
        + ((coords[-1][2] - coords[0][2]) * inv_s) ** 2
    ) / max(1, k)

    # Local crowding / free space around tip
    if free_tip_override is not None:
        free_tip_ratio = free_tip_override
    elif scale > 1.5:
        # Count non-bonded residues within 2.0 bond lengths of tip
        tx, ty, tz = coords[-1]
        crowded = 0
        for p in coords[:-2]:
            d2 = ((p[0] - tx) * inv_s) ** 2 + ((p[1] - ty) * inv_s) ** 2 + ((p[2] - tz) * inv_s) ** 2
            if d2 < 4.0:
                crowded += 1
        free_tip_ratio = max(0.0, 1.0 - crowded / 6.0)
    else:
        occ = set(coords)
        px, py, pz = coords[-1]
        free_tip = sum(1 for dx, dy, dz in directions_for(dim) if (px + dx, py + dy, pz + dz) not in occ)
        free_tip_ratio = free_tip / (2 * dim)

    # Remaining sequence composition (oily, pos, neg, aromatic, cys)
    rem_seq = seq[k:]
    rem_len = max(1, len(rem_seq))
    rem_oily = sum(1 for c in rem_seq if c in HYDROPHOBIC_CODES) / rem_len
    rem_pos = sum(1 for c in rem_seq if AA_BY_CODE[c].charge > 0) / rem_len
    rem_neg = sum(1 for c in rem_seq if AA_BY_CODE[c].charge < 0) / rem_len
    rem_arom = sum(1 for c in rem_seq if c in ("F", "W", "Y")) / rem_len
    rem_cys = sum(1 for c in rem_seq if c == "C") / rem_len

    # Placed composition & interaction density
    placed_oily = sum(1 for c in seq[:k] if c in HYDROPHOBIC_CODES) / max(1, k)
    inter_per_res = current_inter / max(1, k)

    return np.array(
        [
            frac_done,
            rem / 40.0,
            n / 40.0,
            dim / 3.0,
            current_inter / 20.0,
            inter_per_res,
            min(4.0, rg2 / 15.0),
            min(1.5, end_to_end),
            free_tip_ratio,
            rem_oily,
            rem_pos,
            rem_neg,
            rem_arom + rem_cys,
            placed_oily,
        ],
        dtype=np.float32,
    )


class FoldValueMLP:
    """2-hidden-layer MLP (14 -> 48 -> 24 -> 1) implemented in pure NumPy with Adam."""

    def __init__(self, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / FEATURE_DIM), (FEATURE_DIM, 48)).astype(np.float32)
        self.b1 = np.zeros(48, dtype=np.float32)
        self.W2 = rng.normal(0, np.sqrt(2.0 / 48), (48, 24)).astype(np.float32)
        self.b2 = np.zeros(24, dtype=np.float32)
        self.W3 = rng.normal(0, np.sqrt(2.0 / 24), (24, 1)).astype(np.float32)
        self.b3 = np.zeros(1, dtype=np.float32)
        self.trained_samples = 0

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        out = a2 @ self.W3 + self.b3
        return out, (x, z1, a1, z2, a2)

    def predict_one(self, feat: np.ndarray) -> float:
        out, _ = self.forward(feat[None, :])
        return float(out[0, 0])

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 90, lr: float = 0.008, batch_size: int = 64) -> float:
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        n = len(X)
        rng = np.random.default_rng(123)
        final_loss = 0.0

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = X[idx], y[idx, None]
                pred, (x_in, z1, a1, z2, a2) = self.forward(xb)
                diff = pred - yb
                final_loss = float(np.mean(diff ** 2))
                grad_out = (2.0 / len(xb)) * diff

                gW3 = a2.T @ grad_out
                gb3 = grad_out.sum(axis=0)
                da2 = grad_out @ self.W3.T
                dz2 = da2 * (z2 > 0)

                gW2 = a1.T @ dz2
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0)

                gW1 = x_in.T @ dz1
                gb1 = dz1.sum(axis=0)

                grads = [gW1, gb1, gW2, gb2, gW3, gb3]
                step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                    mh = m[i] / (1 - beta1 ** step)
                    vh = v[i] / (1 - beta2 ** step)
                    p -= lr * mh / (np.sqrt(vh) + eps)

        self.trained_samples = n
        return final_loss

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(
            path,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            W3=self.W3, b3=self.b3,
            trained_samples=np.array([self.trained_samples], dtype=np.int32),
        )

    @classmethod
    def load(cls, path: str) -> "FoldValueMLP":
        data = np.load(path)
        model = cls()
        model.W1, model.b1 = data["W1"], data["b1"]
        model.W2, model.b2 = data["W2"], data["b2"]
        model.W3, model.b3 = data["W3"], data["b3"]
        model.trained_samples = int(data["trained_samples"][0])
        return model


def _quick_sa_2d(seq: str, mode: str, rng: random.Random, steps: int = 240) -> Tuple[List[Coord], float]:
    n = len(seq)
    cur = straight_chain(n)
    cur_sc = fast_score(seq, cur, mode=mode)
    best, best_sc = list(cur), cur_sc
    for s in range(steps):
        temp = max(0.05, 2.0 * (1.0 - s / steps))
        cand, _ = propose_valid_move(cur, rng, dim=2)
        if cand is None:
            continue
        sc = fast_score(seq, cand, mode=mode)
        if sc <= cur_sc or rng.random() < math.exp(-(sc - cur_sc) / temp):
            cur, cur_sc = cand, sc
            if sc < best_sc:
                best, best_sc = list(cand), sc
    return best, best_sc


def _quick_sa_3d(seq: str, mode: str, rng: random.Random, steps: int = 180) -> Tuple[List[Tuple[float, float]], float]:
    from .offlattice import SequenceEnergyCache, fast_offlattice_score, propose_offlattice_move, random_valid_angles
    cache = SequenceEnergyCache(seq, mode=mode)
    cur = random_valid_angles(seq, rng, max_attempts=15)
    cur_sc, cur_col = fast_offlattice_score(seq, cur, mode=mode, cache=cache)
    best, best_sc = list(cur), cur_sc if cur_col == 0 else 1e6
    for s in range(steps):
        tr = 1.0 - s / steps
        temp = max(0.08, 2.5 * tr)
        cand, _ = propose_offlattice_move(seq, cur, rng, temp_ratio=tr)
        sc, col = fast_offlattice_score(seq, cand, mode=mode, cache=cache)
        if sc <= cur_sc or rng.random() < math.exp(-(sc - cur_sc) / temp):
            cur, cur_sc = cand, sc
            if col == 0 and sc < best_sc:
                best, best_sc = list(cand), sc
    return best, best_sc


def train_default_heuristic(save_path: str, num_proteins: int = 80, seed: int = 42) -> Tuple[FoldValueMLP, float]:
    """Generate diverse 2D lattice + 3D off-lattice solved trajectories and train the pure-NumPy MLP."""
    from .offlattice import build_backbone, fast_offlattice_score

    rng = random.Random(seed)
    codes = sorted(VALID_CODES)
    X_list: List[np.ndarray] = []
    y_list: List[float] = []

    for idx in range(num_proteins):
        length = rng.randint(8, 20)
        seq = "".join(rng.choice(codes) for _ in range(length))
        if idx % 2 == 0:
            # 2D lattice trajectory
            best_coords, final_score = _quick_sa_2d(seq, mode="mj", rng=rng, steps=220)
            for k in range(3, length, max(1, length // 5)):
                prefix = best_coords[:k]
                prefix_inter = fast_score(seq[:k], prefix, mode="mj")
                remaining_gain = final_score - prefix_inter
                feat = extract_partial_features(seq, prefix, prefix_inter, dim=2, step_scale=1.0)
                X_list.append(feat)
                y_list.append(remaining_gain)
        else:
            # 3D off-lattice trajectory
            best_angles, final_score = _quick_sa_3d(seq, mode="mj", rng=rng, steps=160)
            geom = build_backbone(seq, best_angles)
            ca_list = [(float(p[0]), float(p[1]), float(p[2])) for p in geom.CA]
            for k in range(3, length, max(1, length // 5)):
                prefix_ang = best_angles[:k]
                prefix_sc, _ = fast_offlattice_score(seq[:k], prefix_ang, mode="mj")
                remaining_gain = final_score - prefix_sc
                feat = extract_partial_features(seq, ca_list[:k], prefix_sc, dim=3, step_scale=3.80)
                X_list.append(feat)
                y_list.append(remaining_gain)

    X = np.stack(X_list)
    y = np.array(y_list, dtype=np.float32)
    model = FoldValueMLP(seed=seed)
    loss = model.fit(X, y, epochs=100, lr=0.008)
    model.save(save_path)
    return model, loss


_MODEL_CACHE: Optional[FoldValueMLP] = None


def get_trained_model(weights_path: Optional[str] = None) -> FoldValueMLP:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    default_path = weights_path or os.path.join(os.path.dirname(__file__), "weights", "fold_mlp.npz")
    if os.path.exists(default_path):
        _MODEL_CACHE = FoldValueMLP.load(default_path)
    else:
        _MODEL_CACHE, _ = train_default_heuristic(default_path)
    return _MODEL_CACHE
