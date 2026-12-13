"""Deterministic pure-NumPy float64 symmetric FastICA with SVD whitening."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["FastICAResult", "fit_fastica"]


@dataclass(frozen=True)
class FastICAResult:
    """Deterministic pure-NumPy float64 FastICA decomposition (``logcosh`` / ``tanh`` contrast)."""

    components: np.ndarray  # [m, d] unit-norm mixing directions in original feature space
    unmixing: np.ndarray  # [m, d] unmixing matrix W @ K mapping centered X -> unit-variance sources
    unmixing_directions: np.ndarray  # [m, d] unit-norm rows of unmixing
    mean: np.ndarray  # [d] training column mean
    n_components: int
    n_components_requested: int
    effective_rank: int
    n_iter: int
    converged: bool
    final_tol: float
    seed: int

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project ``X[N, d]`` into the ``n_components`` independent source coordinates."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.mean.shape[0]:
            raise ValueError(f"X must be 2-D with width {self.mean.shape[0]}, got shape {arr.shape}")
        if not bool(np.isfinite(arr).all()):
            raise FloatingPointError("X contains NaN or Inf values")
        return (arr - self.mean[None, :]) @ self.unmixing.T


def fit_fastica(
    X: np.ndarray,
    n_components: int,
    *,
    max_iter: int = 200,
    tol: float = 1e-5,
    seed: int = 0,
) -> FastICAResult:
    """Deterministic pure-NumPy float64 symmetric FastICA with SVD whitening (safe for ``N < d``).

    Centers ``X[N, d]``, whitens via truncated thin SVD over active singular values (handling rank-deficient
    ``N < d`` without NaN/Inf), and runs symmetric fixed-point FastICA with ``g(u) = tanh(u)``,
    ``g'(u) = 1 - tanh^2(u)`` and exact SVD polar decorrelation.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"fit_fastica expects a 2-D array with N >= 2 and d >= 1, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise FloatingPointError("fit_fastica input X contains NaN or Inf values")
    if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)) or int(n_components) < 1:
        raise ValueError(f"n_components must be an integer >= 1, got {n_components!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}")
    if isinstance(tol, bool) or not (isinstance(tol, (int, float)) and math.isfinite(tol) and float(tol) > 0.0):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    n_samples, d = arr.shape
    nc_req = int(n_components)
    max_it = int(max_iter)
    tol_f = float(tol)
    seed_i = int(seed)

    mean = arr.mean(axis=0)
    xc = arr - mean[None, :]
    u_svd, s_svd, vt_svd = np.linalg.svd(xc, full_matrices=False)
    if s_svd.size == 0 or float(s_svd[0]) <= 1e-15:
        raise ValueError("fit_fastica input X has near-zero variance")

    eps = np.finfo(np.float64).eps
    thresh = max(n_samples, d) * eps * float(s_svd[0])
    eff_rank = int(np.sum(s_svd > thresh))
    if eff_rank < 1:
        raise ValueError("fit_fastica input X has zero effective rank")

    m = min(nc_req, eff_rank)
    sqrt_n = math.sqrt(float(n_samples))
    u_m = u_svd[:, :m]  # [N, m]
    s_m = s_svd[:m]  # [m]
    vt_m = vt_svd[:m, :]  # [m, d]

    # Exact unit-variance whitened matrix Z[N, m]: Z^T Z / N = I_m
    Z = u_m * sqrt_n  # [N, m]
    K = (sqrt_n / s_m)[:, None] * vt_m  # [m, d]
    K_pinv = vt_m.T * (s_m / sqrt_n)[None, :]  # [d, m]

    rng = np.random.default_rng(seed_i)
    w_init = rng.standard_normal((m, m))
    u0, _, vt0 = np.linalg.svd(w_init, full_matrices=False)
    W = u0 @ vt0  # exact orthogonal [m, m]

    converged = False
    final_lim = math.inf
    n_iter = 0
    for it in range(1, max_it + 1):
        n_iter = it
        wx = W @ Z.T  # [m, N]
        g_wx = np.tanh(wx)
        gp_wx = 1.0 - g_wx * g_wx
        W_new = (g_wx @ Z) / float(n_samples) - gp_wx.mean(axis=1, keepdims=True) * W
        uw, _, vtw = np.linalg.svd(W_new, full_matrices=False)
        W_orth = uw @ vtw
        lim = float(np.max(np.abs(np.abs(np.sum(W_orth * W, axis=1)) - 1.0)))
        W = W_orth
        final_lim = lim
        if lim < tol_f:
            converged = True
            break

    # Mixing matrix A[d, m] = K_pinv @ W.T -> mixing directions are columns of A (rows of A.T)
    unmixing = W @ K  # [m, d]
    mixing_rows = (K_pinv @ W.T).T  # [m, d]

    mix_norms = np.linalg.norm(mixing_rows, axis=1, keepdims=True)
    mix_norms = np.where(mix_norms > 1e-12, mix_norms, 1.0)
    components = mixing_rows / mix_norms

    unmix_norms = np.linalg.norm(unmixing, axis=1, keepdims=True)
    unmix_norms = np.where(unmix_norms > 1e-12, unmix_norms, 1.0)
    unmix_dirs = unmixing / unmix_norms

    if not (bool(np.isfinite(components).all()) and bool(np.isfinite(unmixing).all())):
        raise FloatingPointError("fit_fastica produced non-finite components")

    return FastICAResult(
        components=components,
        unmixing=unmixing,
        unmixing_directions=unmix_dirs,
        mean=mean,
        n_components=m,
        n_components_requested=nc_req,
        effective_rank=eff_rank,
        n_iter=n_iter,
        converged=converged,
        final_tol=float(final_lim),
        seed=seed_i,
    )
