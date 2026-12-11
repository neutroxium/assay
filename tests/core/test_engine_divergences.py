"""Unit tests for probability divergences and logit distribution metrics in :mod:`assay.core.engine`."""

from __future__ import annotations

import math

import pytest
import torch

from assay.core.engine import jensen_shannon_rows, kl_rows, tv_distance_rows


def _lp(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits, dim=-1)


def test_jensen_shannon_and_tv_exact_bounds_symmetry_and_inequalities():
    g = torch.Generator().manual_seed(0)
    lp_p = _lp(torch.randn(8, 32, generator=g, dtype=torch.float64))
    lp_q = _lp(torch.randn(8, 32, generator=g, dtype=torch.float64))
    lp_r = _lp(torch.randn(8, 32, generator=g, dtype=torch.float64))

    # Identity -> 0
    torch.testing.assert_close(jensen_shannon_rows(lp_p, lp_p), torch.zeros(8, dtype=torch.float64), atol=1e-15, rtol=0)
    torch.testing.assert_close(tv_distance_rows(lp_p, lp_p), torch.zeros(8, dtype=torch.float64), atol=1e-15, rtol=0)

    # Symmetry
    js_pq = jensen_shannon_rows(lp_p, lp_q)
    js_qp = jensen_shannon_rows(lp_q, lp_p)
    torch.testing.assert_close(js_pq, js_qp, atol=1e-15, rtol=0)

    tv_pq = tv_distance_rows(lp_p, lp_q)
    tv_qp = tv_distance_rows(lp_q, lp_p)
    torch.testing.assert_close(tv_pq, tv_qp, atol=1e-15, rtol=0)

    # Exact range and information-theoretic inequalities:
    # Pinsker: TV(P, Q) <= sqrt(0.5 * KL(P || Q)); JS(P, Q) <= ln(2) * TV(P, Q)
    kl_pq = kl_rows(lp_p, lp_q)
    assert bool(((js_pq >= 0.0) & (js_pq <= math.log(2.0))).all())
    assert bool(((tv_pq >= 0.0) & (tv_pq <= 1.0)).all())
    assert bool((tv_pq <= torch.sqrt(0.5 * kl_pq) + 1e-12).all())
    assert bool((js_pq <= math.log(2.0) * tv_pq + 1e-12).all())

    # Triangle inequality for TV and sqrt(JS) (JS distance)
    tv_pr = tv_distance_rows(lp_p, lp_r)
    tv_qr = tv_distance_rows(lp_q, lp_r)
    assert bool((tv_pr <= tv_pq + tv_qr + 1e-12).all())
    js_pr = jensen_shannon_rows(lp_p, lp_r)
    js_qr = jensen_shannon_rows(lp_q, lp_r)
    assert bool((torch.sqrt(js_pr) <= torch.sqrt(js_pq) + torch.sqrt(js_qr) + 1e-12).all())

    # Disjoint one-hot supports with -inf log-probs: JS == ln 2, TV == 1, no NaNs
    a = torch.tensor([[0.0, float("-inf"), float("-inf")]], dtype=torch.float64)
    b = torch.tensor([[float("-inf"), 0.0, float("-inf")]], dtype=torch.float64)
    assert float(jensen_shannon_rows(a, b)[0]) == pytest.approx(math.log(2.0), rel=0, abs=1e-15)
    assert float(tv_distance_rows(a, b)[0]) == pytest.approx(1.0, rel=0, abs=1e-15)
    # 3-D leading shape support
    lp3_p = _lp(torch.randn(2, 3, 16, generator=g, dtype=torch.float64))
    lp3_q = _lp(torch.randn(2, 3, 16, generator=g, dtype=torch.float64))
    assert jensen_shannon_rows(lp3_p, lp3_q).shape == (2, 3)
    assert tv_distance_rows(lp3_p, lp3_q).shape == (2, 3)

    with pytest.raises(ValueError, match="shapes differ"):
        jensen_shannon_rows(lp_p, lp_q[:, :4])
    with pytest.raises(ValueError, match="shapes differ"):
        tv_distance_rows(lp_p, lp_q[:, :4])
