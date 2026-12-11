"""Orthogonal Procrustes alignment with minimum-norm polar nullspace completion.

Given Base representations ``X`` and Target representations ``Y`` (shape ``[N, d]``), we seek an orthogonal matrix
``Q in O(d)`` minimizing ``||X Q - Y||_F``. When ``N < d`` (the typical regime for residual-stream analysis at width
``d = 1024..8192``), the cross-covariance ``M = X^T Y`` is rank-deficient and the Procrustes minimizer is not unique:
a naive full SVD assigns an arbitrary orthogonal map on the ``(d - r)``-dimensional nullspace, corrupting held-out
generalization.

:func:`fit_orthogonal_procrustes` solves this exactly via the joint row-subspace factorization
``Q = I_d + V (Q_m - I_m) V^T`` where ``V in R^{d x m}`` (``m <= min(2N, d)``) is an orthonormal basis for
``span(rows(X), rows(Y))``. On the active rank ``r`` of ``M_m = (X V)^T (Y V) = U_1 S_1 V_1^T``, ``Q_m`` matches
``U_1 V_1^T``; on the subspace nullspace ``(U_2, V_2)``, it takes the unique closest-to-identity polar completion
``W* = polar(U_2^T V_2)``, while acting as the exact identity ``I_{d - m}`` on ``V_perp``. This is provably identical
to the full ``d x d`` minimum-norm minimizer of ``||Q - I_d||_F`` over all Procrustes optima, runs in ``O(d m^2 + m^3)``
time, and never materializes a ``d x d`` matrix during evaluation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from assay.core.stats import empirical_p_upper, json_safe

__all__ = [
    "ZERO_DIFF_FLOOR",
    "ProcrustesFit",
    "ProcrustesEval",
    "fit_orthogonal_procrustes",
    "evaluate_procrustes",
]

ZERO_DIFF_FLOOR = 1e-12


def _as_2d_float64(x: Any, what: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{what} must be a non-empty 2-D array, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise FloatingPointError(f"{what} must be finite")
    return arr


@dataclass
class ProcrustesFit:
    """Factorized minimum-norm orthogonal Procrustes map ``Q = I_d + V (Q_sub - I_m) V^T``."""

    V: np.ndarray  # [d, m] orthonormal basis of joint train span
    Q_sub: np.ndarray  # [m, m] orthogonal matrix in V-coordinates
    mean_x: np.ndarray | None  # [d] if centered else None
    mean_y: np.ndarray | None  # [d] if centered else None
    d: int
    n_train: int
    subspace_dim: int
    active_rank: int
    centered: bool

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted map to ``X`` (shape ``[N, d]``) without materializing a ``d x d`` matrix."""
        arr = _as_2d_float64(X, "X")
        if arr.shape[1] != self.d:
            raise ValueError(f"X has dim {arr.shape[1]}, expected {self.d}")
        if self.centered:
            assert self.mean_x is not None and self.mean_y is not None
            xw = arr - self.mean_x
        else:
            xw = arr
        if self.subspace_dim == 0:
            rot = xw.copy()
        else:
            proj = xw @ self.V  # [N, m]
            delta = (proj @ (self.Q_sub - np.eye(self.subspace_dim, dtype=np.float64))) @ self.V.T
            rot = xw + delta
        if self.centered:
            assert self.mean_y is not None
            return rot + self.mean_y
        return rot

    def matrix(self) -> np.ndarray:
        """Materialize the exact ``[d, d]`` orthogonal matrix ``Q = I_d + V (Q_sub - I_m) V^T``."""
        eye = np.eye(self.d, dtype=np.float64)
        if self.subspace_dim == 0:
            return eye
        return eye + (self.V @ (self.Q_sub - np.eye(self.subspace_dim, dtype=np.float64))) @ self.V.T

    def distance_to_identity(self) -> float:
        """Exact ``||Q - I_d||_F = ||Q_sub - I_m||_F``."""
        if self.subspace_dim == 0:
            return 0.0
        diff = self.Q_sub - np.eye(self.subspace_dim, dtype=np.float64)
        return float(np.linalg.norm(diff, ord="fro"))


def fit_orthogonal_procrustes(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    centered: bool = False,
    tol: float | None = None,
) -> ProcrustesFit:
    """Fit the minimum-norm orthogonal Procrustes alignment from ``X`` to ``Y`` (both ``[N, d]``).

    Minimizes ``||X_w Q - Y_w||_F`` over ``Q in O(d)``, breaking nullspace ambiguity uniquely by minimizing
    ``||Q - I_d||_F`` via the polar completion ``W* = polar(U_2^T V_2)`` and identity completion on ``V_perp``.
    """
    ax = _as_2d_float64(X, "X")
    ay = _as_2d_float64(Y, "Y")
    if ax.shape != ay.shape:
        raise ValueError(f"X and Y shapes differ: {ax.shape} vs {ay.shape}")
    if tol is not None and (isinstance(tol, bool) or not (math.isfinite(tol) and tol >= 0.0)):
        raise ValueError(f"tol must be a finite number >= 0 or None, got {tol!r}")

    n_train, d = ax.shape
    if centered:
        mean_x = ax.mean(axis=0)
        mean_y = ay.mean(axis=0)
        xw = ax - mean_x
        yw = ay - mean_y
    else:
        mean_x = mean_y = None
        xw, yw = ax, ay

    stacked = np.vstack([xw, yw])  # [2N, d]
    _, s_joint, vt_joint = np.linalg.svd(stacked, full_matrices=False)
    if s_joint.size == 0 or float(s_joint[0]) == 0.0:
        return ProcrustesFit(
            V=np.empty((d, 0), dtype=np.float64),
            Q_sub=np.empty((0, 0), dtype=np.float64),
            mean_x=mean_x,
            mean_y=mean_y,
            d=d,
            n_train=n_train,
            subspace_dim=0,
            active_rank=0,
            centered=centered,
        )
    eps = np.finfo(np.float64).eps
    s_thresh = float(tol) if tol is not None else max(stacked.shape) * eps * float(s_joint[0])
    m = int(np.sum(s_joint > s_thresh))
    if m == 0:
        return ProcrustesFit(
            V=np.empty((d, 0), dtype=np.float64),
            Q_sub=np.empty((0, 0), dtype=np.float64),
            mean_x=mean_x,
            mean_y=mean_y,
            d=d,
            n_train=n_train,
            subspace_dim=0,
            active_rank=0,
            centered=centered,
        )

    V = vt_joint[:m, :].T  # [d, m], orthonormal columns
    A = xw @ V  # [N, m]
    B = yw @ V  # [N, m]
    M = A.T @ B  # [m, m]

    U, s, Vt = np.linalg.svd(M, full_matrices=True)
    m_thresh = float(tol) if tol is not None else (max(m, 1) * eps * float(s[0]) if s.size else 0.0)
    r = int(np.sum(s > m_thresh)) if (s.size and float(s[0]) > 0.0) else 0

    if r == 0:
        Q_sub = np.eye(m, dtype=np.float64)
    elif r == m:
        Q_sub = U @ Vt
    else:
        U1, U2 = U[:, :r], U[:, r:]
        V1, V2 = Vt[:r, :].T, Vt[r:, :].T
        # Closest-to-identity polar completion on the nullspace: maximize tr(U2 W V2^T) = tr(W^T (U2^T V2))
        C = U2.T @ V2
        pl, _, prt = np.linalg.svd(C, full_matrices=True)
        W_star = pl @ prt
        Q_sub = U1 @ V1.T + U2 @ W_star @ V2.T

    return ProcrustesFit(
        V=V,
        Q_sub=Q_sub,
        mean_x=mean_x,
        mean_y=mean_y,
        d=d,
        n_train=n_train,
        subspace_dim=m,
        active_rank=r,
        centered=centered,
    )


def _r_rot(e_raw: float, e_proc: float, floor: float) -> float | None:
    if e_raw <= floor:
        return None
    return float(1.0 - e_proc / e_raw)


def _sq_err(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.sum(diff * diff))


@dataclass
class ProcrustesEval:
    """In-sample, held-out, and permutation-null orthogonal Procrustes summary (uncentered & centered)."""

    n_train: int
    n_test: int
    d: int
    subspace_dim: int
    active_rank: int
    distance_to_identity: float
    centered_distance_to_identity: float
    in_sample_e_raw: float
    in_sample_e_proc: float
    in_sample_r_rot: float | None
    heldout_e_raw: float
    heldout_e_proc: float
    heldout_r_rot: float | None
    in_sample_centered_e_raw: float
    in_sample_centered_e_proc: float
    in_sample_centered_r_rot: float | None
    heldout_centered_e_raw: float
    heldout_centered_e_proc: float
    heldout_centered_r_rot: float | None
    heldout_mean_shift_r2: float | None
    n_permutations: int
    null_heldout_r_rot: list[float]
    rank_heldout_r_rot: int | None
    p_heldout_r_rot: float | None
    null_heldout_centered_r_rot: list[float]
    rank_heldout_centered_r_rot: int | None
    p_heldout_centered_r_rot: float | None

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def evaluate_procrustes(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    *,
    n_permutations: int = 19,
    seed: int = 0,
    zero_diff_tol: float = ZERO_DIFF_FLOOR,
) -> ProcrustesEval:
    """Fit uncentered and centered minimum-norm Procrustes on train, evaluate on held-out test, and run a
    drift-permutation null.

    Zero-diff guard: whenever ``E_raw <= zero_diff_tol``, the corresponding ``R_rot`` (and its null p-value) is
    ``None`` instead of dividing by zero. The permutation null permutes the training drift vectors
    ``Delta_tr = Y_tr - X_tr`` across Base rows (preserving exact Base activations, drift norm distribution, and
    mean drift while breaking ``Delta`` vs ``X`` dependence), making real and null held-out ``R_rot`` exchangeable
    under ``H_0: Delta independent of X``.
    """
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, (int, np.integer)) or int(n_permutations) < 0:
        raise ValueError(f"n_permutations must be an integer >= 0, got {n_permutations!r}")
    if isinstance(zero_diff_tol, bool) or not (math.isfinite(zero_diff_tol) and zero_diff_tol >= 0.0):
        raise ValueError(f"zero_diff_tol must be finite >= 0, got {zero_diff_tol!r}")

    xtr = _as_2d_float64(X_train, "X_train")
    ytr = _as_2d_float64(Y_train, "Y_train")
    xte = _as_2d_float64(X_test, "X_test")
    yte = _as_2d_float64(Y_test, "Y_test")
    if xtr.shape != ytr.shape:
        raise ValueError(f"X_train and Y_train shapes differ: {xtr.shape} vs {ytr.shape}")
    if xte.shape != yte.shape:
        raise ValueError(f"X_test and Y_test shapes differ: {xte.shape} vs {yte.shape}")
    if xtr.shape[1] != xte.shape[1]:
        raise ValueError(f"train dim {xtr.shape[1]} != test dim {xte.shape[1]}")

    fit_u = fit_orthogonal_procrustes(xtr, ytr, centered=False)
    fit_c = fit_orthogonal_procrustes(xtr, ytr, centered=True)

    # Uncentered errors
    in_e_raw = _sq_err(ytr, xtr)
    in_e_proc = _sq_err(ytr, fit_u.apply(xtr))
    ho_e_raw = _sq_err(yte, xte)
    ho_e_proc = _sq_err(yte, fit_u.apply(xte))
    in_r = _r_rot(in_e_raw, in_e_proc, zero_diff_tol)
    ho_r = _r_rot(ho_e_raw, ho_e_proc, zero_diff_tol)

    # Centered errors (using ONLY train means, zero test leakage)
    assert fit_c.mean_x is not None and fit_c.mean_y is not None
    mean_shift = fit_c.mean_y - fit_c.mean_x
    in_c_e_raw = _sq_err(ytr, xtr + mean_shift)
    in_c_e_proc = _sq_err(ytr, fit_c.apply(xtr))
    ho_c_e_raw = _sq_err(yte, xte + mean_shift)
    ho_c_e_proc = _sq_err(yte, fit_c.apply(xte))
    in_c_r = _r_rot(in_c_e_raw, in_c_e_proc, zero_diff_tol)
    ho_c_r = _r_rot(ho_c_e_raw, ho_c_e_proc, zero_diff_tol)
    ho_ms_r2 = _r_rot(ho_e_raw, ho_c_e_raw, zero_diff_tol)

    # Drift-permutation null
    n_perm = int(n_permutations)
    null_u: list[float] = []
    null_c: list[float] = []
    rank_u = p_u = rank_c = p_c = None
    if n_perm > 0 and (ho_r is not None or ho_c_r is not None):
        rng = np.random.default_rng(seed)
        delta_tr = ytr - xtr
        delta_c_tr = delta_tr - mean_shift
        for _ in range(n_perm):
            perm = rng.permutation(xtr.shape[0])
            if ho_r is not None:
                f_null_u = fit_orthogonal_procrustes(xtr, xtr + delta_tr[perm], centered=False)
                e_null_u = _sq_err(yte, f_null_u.apply(xte))
                r_nu = _r_rot(ho_e_raw, e_null_u, zero_diff_tol)
                assert r_nu is not None
                null_u.append(r_nu)
            if ho_c_r is not None:
                f_null_c = fit_orthogonal_procrustes(xtr, xtr + mean_shift + delta_c_tr[perm], centered=True)
                e_null_c = _sq_err(yte, f_null_c.apply(xte))
                r_nc = _r_rot(ho_c_e_raw, e_null_c, zero_diff_tol)
                assert r_nc is not None
                null_c.append(r_nc)
        if ho_r is not None:
            rank_u, p_u = empirical_p_upper(ho_r, null_u)
        if ho_c_r is not None:
            rank_c, p_c = empirical_p_upper(ho_c_r, null_c)

    return ProcrustesEval(
        n_train=int(xtr.shape[0]),
        n_test=int(xte.shape[0]),
        d=int(xtr.shape[1]),
        subspace_dim=fit_u.subspace_dim,
        active_rank=fit_u.active_rank,
        distance_to_identity=fit_u.distance_to_identity(),
        centered_distance_to_identity=fit_c.distance_to_identity(),
        in_sample_e_raw=in_e_raw,
        in_sample_e_proc=in_e_proc,
        in_sample_r_rot=in_r,
        heldout_e_raw=ho_e_raw,
        heldout_e_proc=ho_e_proc,
        heldout_r_rot=ho_r,
        in_sample_centered_e_raw=in_c_e_raw,
        in_sample_centered_e_proc=in_c_e_proc,
        in_sample_centered_r_rot=in_c_r,
        heldout_centered_e_raw=ho_c_e_raw,
        heldout_centered_e_proc=ho_c_e_proc,
        heldout_centered_r_rot=ho_c_r,
        heldout_mean_shift_r2=ho_ms_r2,
        n_permutations=n_perm,
        null_heldout_r_rot=null_u,
        rank_heldout_r_rot=rank_u,
        p_heldout_r_rot=p_u,
        null_heldout_centered_r_rot=null_c,
        rank_heldout_centered_r_rot=rank_c,
        p_heldout_centered_r_rot=p_c,
    )
