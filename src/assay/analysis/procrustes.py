"""Orthogonal Procrustes alignment with minimum-norm polar nullspace completion.

Given Base representations ``X`` and Target representations ``Y`` (shape ``[N, d]``), we seek an orthogonal matrix
``Q in O(d)`` minimizing ``||X Q - Y||_F``. When ``N < d`` (the typical regime for residual-stream analysis at width
``d = 1024..8192``), the cross-covariance ``M = X^T Y`` is rank-deficient and the Procrustes minimizer is not unique:
a naive full SVD assigns an arbitrary orthogonal map on the ``(d - r)``-dimensional nullspace, corrupting held-out
generalization.

:func:`fit_orthogonal_procrustes` solves this exactly via the joint row-subspace factorization
``Q = I_d + V (Q_m - I_m) V^T`` where ``V in R^{d x m}`` (``m <= min(2N, d)``) is an orthonormal basis for
``span(rows(X), rows(Y))``. On the active rank ``r`` of ``M_m = (X V)^T (Y V) = U_1 S_1 V_1^T``, ``Q_m`` matches
``U_1 V_1^T``; on the subspace nullspace ``(U_2, V_2)``, it takes the closest-to-identity polar completion
``W* = polar(U_2^T V_2)`` (unique whenever ``U_2^T V_2`` is nonsingular, which holds in general position), while
acting as the exact identity ``I_{d - m}`` on ``V_perp``. This matches the full ``d x d`` minimum-norm minimizer of
``||Q - I_d||_F`` over all Procrustes optima, runs in ``O(d m^2 + m^3)`` time, and never materializes a ``d x d``
matrix during evaluation.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core._passages import calibration_passages, evaluation_passages
from assay.core.hooks import record_residual
from assay.core.stats import assess_holm_power, empirical_p_upper, holm_bonferroni, json_safe

__all__ = [
    "ZERO_DIFF_FLOOR",
    "ProcrustesFit",
    "ProcrustesEval",
    "LayerProcrustes",
    "ProcrustesProfile",
    "fit_orthogonal_procrustes",
    "evaluate_procrustes",
    "layerwise_procrustes_profile",
]

ZERO_DIFF_FLOOR = 1e-12

_FAST_FP64_CAPS: frozenset[tuple[int, int]] = frozenset({(7, 0), (8, 0), (9, 0), (10, 0)})
_FAST_FP64_NAMES: tuple[str, ...] = ("A100", "A800", "H100", "H200", "H800", "B100", "B200", "GB200", "V100")
_SLOW_FP64_NAMES: tuple[str, ...] = ("L4", "T4", "RTX", "G4", "GEFORCE")


def _cuda_has_fast_fp64() -> bool:
    """Return ``True`` only for native-FP64 datacenter CUDA GPUs (V100, A100, H100/H200, B200).

    1/64-rate FP64 GPUs (L4, T4, RTX/Ada/Blackwell consumer and G4 workstation SKUs) execute small-to-medium
    float64 ``cusolverDnDgesvd`` SVDs far slower than CPU LAPACK ``dgesdd``.
    """
    if not torch.cuda.is_available():
        return False
    try:
        name = str(torch.cuda.get_device_name(0)).upper()
    except Exception:  # noqa: BLE001
        name = ""
    try:
        raw_cap = torch.cuda.get_device_capability(0)
        cap: tuple[int, int] | None = (int(raw_cap[0]), int(raw_cap[1]))
    except Exception:  # noqa: BLE001
        cap = None
    if any(tok in name for tok in _SLOW_FP64_NAMES):
        return False
    if any(tok in name for tok in _FAST_FP64_NAMES):
        return True
    return cap in _FAST_FP64_CAPS


def _as_2d_float64(x: Any, what: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{what} must be a non-empty 2-D array, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise FloatingPointError(f"{what} must be finite")
    return arr


def _solve_subspace_q_sub_np(M: np.ndarray, tol: float | None = None) -> tuple[np.ndarray, int]:
    """Solve ``Q_sub in O(m)`` with minimum-norm polar nullspace completion from ``[m, m]`` cross-covariance ``M``."""
    m = int(M.shape[0])
    if m == 0:
        return np.empty((0, 0), dtype=np.float64), 0
    eps = np.finfo(np.float64).eps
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
    return Q_sub, r


def _solve_subspace_q_sub_torch(M: torch.Tensor, tol: float | None = None) -> tuple[torch.Tensor, int]:
    """Float64 PyTorch (CUDA/CPU) solver for ``Q_sub in O(m)`` with minimum-norm polar nullspace completion."""
    m = int(M.shape[0])
    if m == 0:
        return torch.empty((0, 0), dtype=torch.float64, device=M.device), 0
    eps = float(np.finfo(np.float64).eps)
    U, s, Vt = torch.linalg.svd(M, full_matrices=True)
    s0 = float(s[0].item()) if s.numel() else 0.0
    m_thresh = float(tol) if tol is not None else (max(m, 1) * eps * s0 if s.numel() else 0.0)
    r = int((s > m_thresh).sum().item()) if (s.numel() and s0 > 0.0) else 0
    if r == 0:
        Q_sub = torch.eye(m, dtype=torch.float64, device=M.device)
    elif r == m:
        Q_sub = U @ Vt
    else:
        U1, U2 = U[:, :r], U[:, r:]
        V1, V2 = Vt[:r, :].T, Vt[r:, :].T
        C = U2.T @ V2
        pl, _, prt = torch.linalg.svd(C, full_matrices=True)
        W_star = pl @ prt
        Q_sub = U1 @ V1.T + U2 @ W_star @ V2.T
    return Q_sub, r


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

    Minimizes ``||X_w Q - Y_w||_F`` over ``Q in O(d)``, breaking nullspace ambiguity by minimizing ``||Q - I_d||_F``
    via the polar completion ``W* = polar(U_2^T V_2)`` (unique whenever ``U_2^T V_2`` is nonsingular, which holds in
    general position) and identity completion on ``V_perp``.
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
    Q_sub, r = _solve_subspace_q_sub_np(M, tol=tol)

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
    _use_torch_svd: bool | None = None,
    _cpu_workers: int | None = None,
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

    # Subspace-accelerated drift-permutation null:
    # For every permutation `perm`, span(rows(xtr), rows(xtr + delta_tr[perm])) == span(rows(xtr), rows(ytr)) == span(V_u)
    # and (since mean(delta_c_tr[perm]) == 0) span(rows(xw_tr), rows(xw_tr + delta_c_tr[perm])) == span(V_c).
    # Project train/test into V_u and V_c ONCE; each permutation solves only an [m, m] SVD + polar completion.
    n_perm = int(n_permutations)
    null_u: list[float] = []
    null_c: list[float] = []
    rank_u = p_u = rank_c = p_c = None
    if n_perm > 0 and (ho_r is not None or ho_c_r is not None):
        rng = np.random.default_rng(seed)
        perms = [rng.permutation(xtr.shape[0]) for _ in range(n_perm)]
        delta_tr = ytr - xtr
        delta_c_tr = delta_tr - mean_shift
        use_torch = _cuda_has_fast_fp64() if _use_torch_svd is None else bool(_use_torch_svd)
        svd_dev = torch.device("cuda" if torch.cuda.is_available() and use_torch else "cpu")
        cpu_threads = (
            min(4, os.cpu_count() or 1)
            if _cpu_workers is None
            else max(1, int(_cpu_workers))
        )
        pool_u = (
            not use_torch
            and ho_r is not None
            and cpu_threads > 1
            and ((n_perm >= 16 and fit_u.subspace_dim >= 128) if _cpu_workers is None else fit_u.subspace_dim > 0)
        )
        pool_c = (
            not use_torch
            and ho_c_r is not None
            and cpu_threads > 1
            and ((n_perm >= 16 and fit_c.subspace_dim >= 128) if _cpu_workers is None else fit_c.subspace_dim > 0)
        )
        pool = ThreadPoolExecutor(max_workers=cpu_threads) if (pool_u or pool_c) else None
        try:
            if ho_r is not None:
                if fit_u.subspace_dim == 0:
                    null_u = [0.0] * n_perm
                else:
                    V_u = fit_u.V
                    A_tr_u = xtr @ V_u
                    D_tr_u = delta_tr @ V_u
                    A_te_u = xte @ V_u
                    Y_te_Vu = yte @ V_u
                    perp_u = (yte - xte) - (Y_te_Vu - A_te_u) @ V_u.T
                    e_perp_u = float(np.sum(perp_u * perp_u))
                    if use_torch:
                        with torch.no_grad():
                            A_tr_ut = torch.from_numpy(A_tr_u).to(device=svd_dev, dtype=torch.float64)
                            D_tr_ut = torch.from_numpy(D_tr_u).to(device=svd_dev, dtype=torch.float64)
                            A_te_ut = torch.from_numpy(A_te_u).to(device=svd_dev, dtype=torch.float64)
                            Y_te_Vut = torch.from_numpy(Y_te_Vu).to(device=svd_dev, dtype=torch.float64)
                            for perm in perms:
                                perm_t = torch.from_numpy(perm).to(device=svd_dev, dtype=torch.long)
                                M_ut = A_tr_ut.T @ (A_tr_ut + D_tr_ut.index_select(0, perm_t))
                                Q_ut, _ = _solve_subspace_q_sub_torch(M_ut)
                                diff_ut = Y_te_Vut - A_te_ut @ Q_ut
                                e_null_u = e_perp_u + float((diff_ut * diff_ut).sum().item())
                                r_nu = _r_rot(ho_e_raw, e_null_u, zero_diff_tol)
                                assert r_nu is not None
                                null_u.append(r_nu)
                    else:

                        def _solve_perm_u(perm: np.ndarray) -> float:
                            M_u = A_tr_u.T @ (A_tr_u + D_tr_u[perm])
                            Q_u, _ = _solve_subspace_q_sub_np(M_u)
                            e_null_u = e_perp_u + _sq_err(Y_te_Vu, A_te_u @ Q_u)
                            r_nu = _r_rot(ho_e_raw, e_null_u, zero_diff_tol)
                            assert r_nu is not None
                            return r_nu

                        if pool is not None and pool_u:
                            null_u = list(pool.map(_solve_perm_u, perms))
                        else:
                            null_u = [_solve_perm_u(perm) for perm in perms]

            if ho_c_r is not None:
                if fit_c.subspace_dim == 0:
                    null_c = [0.0] * n_perm
                else:
                    V_c = fit_c.V
                    xw_tr = xtr - fit_c.mean_x
                    A_tr_c = xw_tr @ V_c
                    D_tr_c = delta_c_tr @ V_c
                    xw_te = xte - fit_c.mean_x
                    yw_te = yte - fit_c.mean_y
                    A_te_c = xw_te @ V_c
                    Y_te_Vc = yw_te @ V_c
                    perp_c = (yw_te - xw_te) - (Y_te_Vc - A_te_c) @ V_c.T
                    e_perp_c = float(np.sum(perp_c * perp_c))
                    if use_torch:
                        with torch.no_grad():
                            A_tr_ct = torch.from_numpy(A_tr_c).to(device=svd_dev, dtype=torch.float64)
                            D_tr_ct = torch.from_numpy(D_tr_c).to(device=svd_dev, dtype=torch.float64)
                            A_te_ct = torch.from_numpy(A_te_c).to(device=svd_dev, dtype=torch.float64)
                            Y_te_Vct = torch.from_numpy(Y_te_Vc).to(device=svd_dev, dtype=torch.float64)
                            for perm in perms:
                                perm_t = torch.from_numpy(perm).to(device=svd_dev, dtype=torch.long)
                                M_ct = A_tr_ct.T @ (A_tr_ct + D_tr_ct.index_select(0, perm_t))
                                Q_ct, _ = _solve_subspace_q_sub_torch(M_ct)
                                diff_ct = Y_te_Vct - A_te_ct @ Q_ct
                                e_null_c = e_perp_c + float((diff_ct * diff_ct).sum().item())
                                r_nc = _r_rot(ho_c_e_raw, e_null_c, zero_diff_tol)
                                assert r_nc is not None
                                null_c.append(r_nc)
                    else:

                        def _solve_perm_c(perm: np.ndarray) -> float:
                            M_c = A_tr_c.T @ (A_tr_c + D_tr_c[perm])
                            Q_c, _ = _solve_subspace_q_sub_np(M_c)
                            e_null_c = e_perp_c + _sq_err(Y_te_Vc, A_te_c @ Q_c)
                            r_nc = _r_rot(ho_c_e_raw, e_null_c, zero_diff_tol)
                            assert r_nc is not None
                            return r_nc

                        if pool is not None and pool_c:
                            null_c = list(pool.map(_solve_perm_c, perms))
                        else:
                            null_c = [_solve_perm_c(perm) for perm in perms]
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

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


@dataclass
class LayerProcrustes:
    """Per-layer Procrustes alignment result with Holm-Bonferroni adjusted held-out p-values."""

    layer: int
    eval: ProcrustesEval
    p_heldout_r_rot_holm: float | None = None
    p_heldout_centered_r_rot_holm: float | None = None


@dataclass
class ProcrustesProfile:
    """Layerwise Base -> Target residual-stream orthogonal Procrustes geometry profile."""

    model_base: str
    model_target: str
    family: str
    n_layers: int
    d_model: int
    n_train_passages: int
    n_test_passages: int
    n_train_tokens: int
    n_test_tokens: int
    skip_bos: bool
    n_permutations: int
    seed: int
    layers: list[LayerProcrustes]
    min_attainable_p_holm: float | None = None
    power_sufficient: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def layerwise_procrustes_profile(
    h_base,
    h_target,
    *,
    train_texts: Sequence[str] | None = None,
    test_texts: Sequence[str] | None = None,
    layers: Sequence[int] | None = None,
    skip_bos: bool = True,
    n_permutations: int = 19,
    batch_size: int | None = None,
    ut_step: int | None = None,
    seed: int = 0,
    check_budget: Callable[[str], None] | None = None,
) -> ProcrustesProfile:
    """Run :func:`~assay.core.hooks.record_residual` on disjoint train/test passages and compute per-layer
    minimum-norm orthogonal Procrustes geometry (in-sample & held-out, uncentered & centered, with drift-permutation
    nulls and Holm-Bonferroni adjustment across layers).
    """
    if check_budget is not None and not callable(check_budget):
        raise TypeError(f"check_budget must be callable or None, got {type(check_budget).__name__}")
    if h_base.n_layers != h_target.n_layers or h_base.d_model != h_target.d_model:
        raise ValueError(
            f"models must share n_layers and d_model: base=({h_base.n_layers}, {h_base.d_model}) vs "
            f"target=({h_target.n_layers}, {h_target.d_model})"
        )
    tr_txts = calibration_passages(12) if train_texts is None else [t for t in train_texts if isinstance(t, str) and t.strip()]
    te_txts = evaluation_passages(12) if test_texts is None else [t for t in test_texts if isinstance(t, str) and t.strip()]
    if not tr_txts:
        raise ValueError("train_texts holds no text")
    if not te_txts:
        raise ValueError("test_texts holds no text")
    if layers is None:
        layer_list = list(range(h_base.n_layers))
    else:
        if isinstance(layers, (str, bytes)):
            raise TypeError("layers must be a sequence of integer layer indices, not a string or bytes")
        layer_list = []
        for raw_l in layers:
            if isinstance(raw_l, bool) or not isinstance(raw_l, (int, np.integer)):
                raise ValueError(f"layer index must be an integer, got {raw_l!r}")
            li = int(raw_l)
            if not 0 <= li < h_base.n_layers:
                raise ValueError(f"layer index {li} out of range [0, {h_base.n_layers})")
            if li not in layer_list:
                layer_list.append(li)
    if not layer_list:
        raise ValueError("layers is empty")

    # Tokenize once with Base tokenizer so both models see exact same token sequences
    tr_batch = h_base.model_inputs(tr_txts)
    te_batch = h_base.model_inputs(te_txts)
    rec_kw = dict(layers=layer_list, skip_bos=False, batch_size=batch_size, ut_step=ut_step)
    rb_tr = record_residual(h_base, tr_batch, **rec_kw)
    rt_tr = record_residual(h_target, tr_batch, **rec_kw)
    rb_te = record_residual(h_base, te_batch, **rec_kw)
    rt_te = record_residual(h_target, te_batch, **rec_kw)

    raw_bos = getattr(h_base.tokenizer, "bos_token_id", None)
    bos_id = (
        int(raw_bos)
        if (raw_bos is not None and not isinstance(raw_bos, bool) and isinstance(raw_bos, (int, np.integer)))
        else None
    )

    def _apply_bos_mask(batch_inputs: dict[str, torch.Tensor], mask_raw: torch.Tensor) -> torch.Tensor:
        m = mask_raw.bool().clone()
        if not skip_bos or bos_id is None:
            return m
        ids = batch_inputs["input_ids"].detach().cpu()
        for b in range(m.shape[0]):
            real_idx = torch.nonzero(m[b], as_tuple=False).reshape(-1)
            if real_idx.numel() > 1 and int(ids[b, int(real_idx[0])]) == bos_id:
                m[b, int(real_idx[0])] = False
        return m

    m_tr = _apply_bos_mask(tr_batch, rb_tr["mask"])
    m_te = _apply_bos_mask(te_batch, rb_te["mask"])
    if not bool(m_tr.any()) or not bool(m_te.any()):
        raise ValueError("no non-masked tokens remain after skip_bos; supply longer passages or set skip_bos=False")

    rows: list[LayerProcrustes] = []
    for L in layer_list:
        if check_budget is not None:
            check_budget(f"procrustes.L{int(L)}")
        ev = evaluate_procrustes(
            rb_tr[L][m_tr].double().numpy(),
            rt_tr[L][m_tr].double().numpy(),
            rb_te[L][m_te].double().numpy(),
            rt_te[L][m_te].double().numpy(),
            n_permutations=n_permutations,
            seed=int(seed) + int(L),
        )
        rows.append(LayerProcrustes(layer=int(L), eval=ev))

    # Apply Holm-Bonferroni across all layers with defined held-out p-values
    u_idx = [i for i, r in enumerate(rows) if r.eval.p_heldout_r_rot is not None]
    if u_idx:
        adj_u = holm_bonferroni([rows[i].eval.p_heldout_r_rot for i in u_idx])  # type: ignore[misc]
        for i, q in zip(u_idx, adj_u):
            rows[i].p_heldout_r_rot_holm = q
    c_idx = [i for i, r in enumerate(rows) if r.eval.p_heldout_centered_r_rot is not None]
    if c_idx:
        adj_c = holm_bonferroni([rows[i].eval.p_heldout_centered_r_rot for i in c_idx])  # type: ignore[misc]
        for i, q in zip(c_idx, adj_c):
            rows[i].p_heldout_centered_r_rot_holm = q

    m_proc = max(len(u_idx), len(c_idx)) or len(rows)
    proc_power = assess_holm_power(m_proc, int(n_permutations), alpha=0.05) if m_proc >= 1 else None

    return ProcrustesProfile(
        model_base=h_base.name,
        model_target=h_target.name,
        family=h_base.family,
        n_layers=h_base.n_layers,
        d_model=h_base.d_model,
        n_train_passages=len(tr_txts),
        n_test_passages=len(te_txts),
        n_train_tokens=int(m_tr.sum()),
        n_test_tokens=int(m_te.sum()),
        skip_bos=skip_bos,
        n_permutations=int(n_permutations),
        seed=int(seed),
        layers=rows,
        min_attainable_p_holm=None if proc_power is None else proc_power["min_attainable_p_holm"],
        power_sufficient=None if proc_power is None else proc_power["power_sufficient"],
    )
