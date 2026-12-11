"""Unit tests for probability divergences and logit distribution metrics in :mod:`assay.core.engine`."""

from __future__ import annotations

import math

import pytest
import torch

from assay.core.engine import (
    jensen_shannon_rows,
    kl_rows,
    rank_shift_rows,
    top1_flip_rows,
    topk_overlap_rows,
    tv_distance_rows,
)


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


def test_topk_overlap_exact_jaccard_and_large_k_path():
    # Row 0: identical top-3 -> Jaccard = 1.0
    # Row 1: disjoint top-2 (indices {0,1} vs {2,3}) -> Jaccard = 0.0
    # Row 2: 2 of 3 overlap (indices {0,1,2} vs {1,2,3}) -> 2 / 4 = 0.5
    lp_p = _lp(torch.tensor([
        [10.0, 9.0, 8.0, 1.0, 0.0],
        [10.0, 9.0, 1.0, 0.0, -1.0],
        [10.0, 9.0, 8.0, 1.0, 0.0],
    ], dtype=torch.float64))
    lp_q = _lp(torch.tensor([
        [8.0, 9.0, 10.0, 0.0, 1.0],
        [0.0, -1.0, 10.0, 9.0, 1.0],
        [1.0, 9.0, 8.0, 10.0, 0.0],
    ], dtype=torch.float64))
    torch.testing.assert_close(
        topk_overlap_rows(lp_p, lp_q, k=3),
        torch.tensor([1.0, 1.0 / 5.0, 0.5], dtype=torch.float64),
        atol=1e-15,
        rtol=0,
    )
    torch.testing.assert_close(
        topk_overlap_rows(lp_p[1:2], lp_q[1:2], k=2),
        torch.tensor([0.0], dtype=torch.float64),
        atol=1e-15,
        rtol=0,
    )
    # Full vocab k == V -> always 1.0
    torch.testing.assert_close(topk_overlap_rows(lp_p, lp_q, k=5), torch.ones(3, dtype=torch.float64))
    # Symmetry and k > 128 scatter path parity
    g = torch.Generator().manual_seed(5)
    a = _lp(torch.randn(4, 200, generator=g, dtype=torch.float64))
    b = _lp(torch.randn(4, 200, generator=g, dtype=torch.float64))
    ov = topk_overlap_rows(a, b, k=150)
    torch.testing.assert_close(ov, topk_overlap_rows(b, a, k=150), atol=1e-15, rtol=0)
    assert bool(((ov >= 0.0) & (ov <= 1.0)).all())
    for row in range(4):
        sa = set(a[row].topk(150).indices.tolist())
        sb = set(b[row].topk(150).indices.tolist())
        assert float(ov[row]) == pytest.approx(len(sa & sb) / len(sa | sb), rel=0, abs=1e-15)

    for bad_k in (0, -1, 6, True):
        with pytest.raises(ValueError, match="k must be"):
            topk_overlap_rows(lp_p, lp_q, k=bad_k)  # type: ignore[arg-type]


def test_rank_shift_and_top1_flip_exact_including_ties():
    # Row 0: P top-1 is idx 0 -> still top-1 in Q (shift 0, flip False)
    # Row 1: P top-1 is idx 0 -> 2nd in Q (shift 1, flip True)
    # Row 2: P top-1 is idx 0 -> last (4th) in Q (shift 3, flip True)
    # Row 3: P top-1 is idx 2 -> tied with idx 0 in Q (idx 0 wins argmax -> shift 1, flip True)
    # Row 4: P top-1 is idx 1 -> tied with idx 3 in Q (idx 1 still wins argmax -> shift 0, flip False)
    lp_p = _lp(torch.tensor([
        [5.0, 2.0, 1.0, 0.0],
        [5.0, 2.0, 1.0, 0.0],
        [5.0, 2.0, 1.0, 0.0],
        [0.0, 1.0, 5.0, 2.0],
        [0.0, 5.0, 1.0, 2.0],
    ], dtype=torch.float64))
    lp_q = _lp(torch.tensor([
        [4.0, 3.0, 2.0, 1.0],
        [3.0, 4.0, 2.0, 1.0],
        [0.0, 1.0, 2.0, 3.0],
        [4.0, 1.0, 4.0, 0.0],
        [0.0, 4.0, 1.0, 4.0],
    ], dtype=torch.float64))
    shifts = rank_shift_rows(lp_p, lp_q)
    flips = top1_flip_rows(lp_p, lp_q)
    assert shifts.tolist() == [0, 1, 3, 1, 0]
    assert flips.tolist() == [False, True, True, True, False]
    assert torch.equal(shifts > 0, flips)
    assert float(flips.double().mean()) == pytest.approx(0.6)
    # Identical uniform rows -> shift 0, flip False
    uni = _lp(torch.zeros(3, 5, dtype=torch.float64))
    assert rank_shift_rows(uni, uni).tolist() == [0, 0, 0]
    assert top1_flip_rows(uni, uni).tolist() == [False, False, False]
