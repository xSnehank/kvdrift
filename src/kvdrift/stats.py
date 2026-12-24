"""Paired statistics, standard library only.

Every question is asked of both servers, so we compare question by question.
Questions about the same document are not independent, so the interval is the
wider of two:

* a t interval over per-document means, which respects that dependence, and
* an exact (Clopper-Pearson) interval over questions, which stays honest when
  every document agrees and the t interval would collapse to zero width.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        for num in (
            m * (b - m) * x / ((a + m2 - 1.0) * (a + m2)),
            -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0)),
        ):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            return h
    raise ArithmeticError("incomplete beta did not converge")


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _bisect(f, target: float, lo: float, hi: float) -> float:
    """Solve f(x) = target for increasing f."""
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def beta_ppf(q: float, a: float, b: float) -> float:
    return _bisect(lambda x: betainc(a, b, x), q, 0.0, 1.0)


def t_ppf(q: float, df: int) -> float:
    """Student t quantile for q > 0.5."""

    def cdf(t: float) -> float:
        return 1.0 - 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))

    hi = 1.0
    while cdf(hi) < q:
        hi *= 2.0
    return _bisect(cdf, q, 0.0, hi)


def binom_lower(k: int, n: int, alpha: float) -> float:
    return 0.0 if k == 0 else beta_ppf(alpha, k, n - k + 1)


def binom_upper(k: int, n: int, alpha: float) -> float:
    return 1.0 if k == n else beta_ppf(1.0 - alpha, k + 1, n - k)


@dataclass(frozen=True)
class Drop:
    """Accuracy lost by the candidate (baseline minus candidate)."""

    n: int
    docs: int
    baseline: float
    candidate: float
    worse: int  # baseline right, candidate wrong
    better: int  # baseline wrong, candidate right
    low: float
    high: float

    @property
    def point(self) -> float:
        return self.baseline - self.candidate


def mean_drop(pairs: list[tuple[int, float, float]], alpha: float
              ) -> tuple[float, float, float]:
    """Drop in a per-question probability, with a t interval over documents."""
    by_doc: dict[int, list[float]] = {}
    for doc, base, cand in pairs:
        by_doc.setdefault(doc, []).append(base - cand)
    means = [sum(v) / len(v) for v in by_doc.values()]
    m = len(means)
    if m < 2:
        raise ValueError("need at least 2 documents to estimate uncertainty")
    center = sum(means) / m
    var = sum((x - center) ** 2 for x in means) / (m - 1)
    half = t_ppf(1.0 - alpha / 2.0, m - 1) * math.sqrt(var / m)
    # Probabilities differ by at most 1 either way.
    return center, max(-1.0, center - half), min(1.0, center + half)


def paired_drop(pairs: list[tuple[int, bool, bool]], alpha: float) -> Drop:
    """pairs holds (document id, baseline correct, candidate correct)."""
    n = len(pairs)
    by_doc: dict[int, list[int]] = {}
    for doc, base, cand in pairs:
        by_doc.setdefault(doc, []).append(int(base) - int(cand))
    if len(by_doc) < 2:
        raise ValueError("need at least 2 documents to estimate uncertainty")

    worse = sum(1 for _, b, c in pairs if b and not c)
    better = sum(1 for _, b, c in pairs if c and not b)
    point = (worse - better) / n

    # The difference of two rates; a quarter of alpha covers each of 4 bounds.
    quarter = alpha / 4.0
    low = binom_lower(worse, n, quarter) - binom_upper(better, n, quarter)
    high = binom_upper(worse, n, quarter) - binom_lower(better, n, quarter)

    # Every document asks the same number of questions, so this mean == point.
    means = [sum(v) / len(v) for v in by_doc.values()]
    m = len(means)
    center = sum(means) / m
    var = sum((x - center) ** 2 for x in means) / (m - 1)
    half = t_ppf(1.0 - alpha / 2.0, m - 1) * math.sqrt(var / m)

    return Drop(
        n=n, docs=m,
        baseline=sum(b for _, b, _ in pairs) / n,
        candidate=sum(c for _, _, c in pairs) / n,
        worse=worse, better=better,
        low=max(-1.0, min(low, point - half)),
        high=min(1.0, max(high, point + half)),
    )


REGRESSION = "REGRESSION"
SMALL_LOSS = "SMALL LOSS"
OK = "OK"
INCONCLUSIVE = "INCONCLUSIVE"
NO_SIGNAL = "NO SIGNAL"


def verdict(drop: Drop, max_drop: float, min_baseline: float) -> str:
    """OK needs evidence too: too little data is INCONCLUSIVE, never a pass."""
    if drop.baseline < min_baseline:
        return NO_SIGNAL
    if drop.low > 0.0 and drop.point > max_drop:
        return REGRESSION
    if drop.high <= max_drop:
        return SMALL_LOSS if drop.low > 0.0 else OK
    return INCONCLUSIVE
