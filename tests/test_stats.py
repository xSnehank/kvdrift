import random

import pytest
from scipy import stats as sp

from kvdrift.stats import (
    INCONCLUSIVE, NO_SIGNAL, OK, REGRESSION, beta_ppf, binom_lower, binom_upper,
    mean_drop, paired_drop, t_ppf, verdict,
)


@pytest.mark.parametrize("q", [0.0025, 0.3, 0.9, 0.99999])
@pytest.mark.parametrize("a,b", [(1, 200), (3.5, 0.5), (50, 7), (900, 1100)])
def test_beta_quantile_matches_scipy(q, a, b):
    assert beta_ppf(q, a, b) == pytest.approx(sp.beta.ppf(q, a, b), rel=1e-6)


@pytest.mark.parametrize("df", [1, 4, 19, 300])
def test_t_quantile_matches_scipy(df):
    for q in (0.6, 0.975, 0.9999):
        assert t_ppf(q, df) == pytest.approx(sp.t.ppf(q, df), rel=1e-6)


def test_binomial_bounds_match_scipy():
    ci = sp.binomtest(7, 90).proportion_ci(0.95, "exact")
    assert binom_lower(7, 90, 0.025) == pytest.approx(ci.low, rel=1e-6)
    assert binom_upper(7, 90, 0.025) == pytest.approx(ci.high, rel=1e-6)


def pairs(docs, per_doc, f):
    return [(d, *f(d, i)) for d in range(docs) for i in range(per_doc)]


def test_identical_runs_still_have_uncertainty():
    few = paired_drop(pairs(2, 5, lambda d, i: (True, True)), 0.05)
    many = paired_drop(pairs(20, 10, lambda d, i: (True, True)), 0.05)
    assert verdict(few, 0.05, 0.3) == INCONCLUSIVE
    assert verdict(many, 0.05, 0.3) == OK


def test_one_bad_document_is_not_a_regression():
    # 10 lost answers, all from a single document: one event, not ten.
    d = paired_drop(pairs(10, 10, lambda d, i: (True, d != 0)), 0.05)
    assert d.point == pytest.approx(0.10)
    assert verdict(d, 0.05, 0.3) == INCONCLUSIVE


def test_clear_loss_is_a_regression():
    d = paired_drop(pairs(20, 10, lambda d, i: (True, i >= 3)), 0.05)
    assert verdict(d, 0.05, 0.3) == REGRESSION


def test_weak_baseline_cannot_pass():
    d = paired_drop(pairs(20, 10, lambda d, i: (i == 0, i == 0)), 0.05)
    assert verdict(d, 0.05, 0.3) == NO_SIGNAL


def simulate(rng, loss, docs=20, per_doc=10):
    """Answers in the same document share difficulty, so errors cluster."""
    out = []
    for d in range(docs):
        ease = rng.betavariate(8, 2)
        for _ in range(per_doc):
            a = rng.random() < ease
            b = (rng.random() >= loss) if a else (rng.random() < loss * 0.3)
            out.append((d, a, b))
    return out


def test_false_alarms_and_detection():
    rng = random.Random(1)
    calls = {loss: [verdict(paired_drop(simulate(rng, loss), 0.05), 0.05, 0.3)
                    for _ in range(300)] for loss in (0.02, 0.35)}
    # A true loss well inside the margin must almost never be flagged,
    # and a large one must almost always be.
    assert calls[0.02].count(REGRESSION) <= 3
    assert calls[0.35].count(REGRESSION) >= 290
    assert calls[0.35].count(OK) == 0


def test_probability_interval_stays_possible():
    point, low, high = mean_drop([(0, 1.0, 0.1), (1, 1.0, 0.8)], 0.01)
    assert point == pytest.approx(0.55)
    assert (low, high) == (-1.0, 1.0)
