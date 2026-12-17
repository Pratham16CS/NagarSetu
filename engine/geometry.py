from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    out = (arr / norms).astype(np.float32)
    return out[0] if single else out


def anisotropy_stats(X: np.ndarray) -> dict[str, float]:
    """Quantify representation anisotropy (narrow-cone geometry) on L2-normalized vectors."""
    mat = l2_normalize_rows(X)
    mu = mat.mean(axis=0)
    mu_norm = float(np.linalg.norm(mu))
    cone_deg = float(np.degrees(np.arccos(np.clip(mu_norm, -1.0, 1.0))))
    sim = mat @ mat.T
    triu = sim[np.triu_indices(mat.shape[0], k=1)]
    _, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
    top1_energy = float((s_vals[0] ** 2) / (s_vals ** 2).sum()) if s_vals.size else 0.0
    return {
        "mean_vec_norm": round(mu_norm, 4),
        "cone_half_angle_deg": round(cone_deg, 2),
        "pairwise_cos_mean": round(float(triu.mean()), 4) if triu.size else 0.0,
        "pairwise_cos_std": round(float(triu.std()), 4) if triu.size else 0.0,
        "top1_uncentered_energy_pct": round(top1_energy * 100.0, 2),
    }


class ABTTProjector:
    """All-but-the-Top (k=1) isotropy correction: subtracts corpus mean & top-1 format PC."""

    def __init__(self, n_components: int = 1) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.pcs_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ABTTProjector":
        mat = np.asarray(X, dtype=np.float32)
        if mat.shape[0] == 0:
            return self
        self.mean_ = mat.mean(axis=0).astype(np.float32)
        Xc = mat - self.mean_
        if self.n_components > 0 and Xc.shape[0] > self.n_components:
            pca = PCA(n_components=self.n_components, random_state=42).fit(Xc)
            self.pcs_ = pca.components_.astype(np.float32)
        else:
            self.pcs_ = None
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            return l2_normalize_rows(X)
        arr = np.asarray(X, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        Xc = arr - self.mean_
        if self.pcs_ is not None:
            Xc = Xc - (Xc @ self.pcs_.T) @ self.pcs_
        out = l2_normalize_rows(Xc)
        return out[0] if single else out

    def save(self, path: str | Path) -> None:
        if self.mean_ is None:
            return
        pcs = self.pcs_ if self.pcs_ is not None else np.empty((0, self.mean_.shape[0]), dtype=np.float32)
        np.savez(path, mean=self.mean_, pcs=pcs, n_components=np.array([self.n_components], dtype=np.int32))

    def load(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        data = np.load(p)
        self.mean_ = data["mean"].astype(np.float32)
        pcs = data["pcs"].astype(np.float32)
        self.pcs_ = pcs if pcs.shape[0] > 0 else None
        self.n_components = int(data["n_components"][0])
        return True