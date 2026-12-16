"""Paired comparisons for the acceptance gate, and for reporting.

v0's gate compared two accuracy point estimates on 20 tasks and demanded a
strict improvement. With the incumbent at 90 % that meant 19/20 to accept
anything, so it rejected three rounds without being able to say whether any of
them helped. The fix is not a looser threshold, it is a *paired* test: the two
arms run the same tasks, so the only informative quantity is which tasks
changed, not the difference of two means computed as if the samples were
independent.

`mcnemar_exact` is the two-sided exact binomial test on the discordant pairs.
Exact rather than chi-squared because the counts here are small.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass
class Paired:
    """The result of comparing two arms over the same items."""

    n: int
    gains: int  # items the candidate got right and the incumbent did not
    losses: int  # items the incumbent got right and the candidate did not
    acc_a: float
    acc_b: float
    p_value: float

    @property
    def delta(self) -> float:
        return self.acc_b - self.acc_a

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "gains": self.gains,
            "losses": self.losses,
            "acc_incumbent": round(self.acc_a, 4),
            "acc_candidate": round(self.acc_b, 4),
            "delta": round(self.delta, 4),
            "p_value": round(self.p_value, 4),
        }


def mcnemar_exact(gains: int, losses: int) -> float:
    """Two-sided exact binomial p on the discordant pairs (1.0 when none)."""
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(gains, losses) + 1))
    return min(1.0, 2.0 * tail / (2.0**n))


def paired(a: Sequence[bool], b: Sequence[bool]) -> Paired:
    """Compare two equal-length outcome sequences over the same items, in order.

    With k rollouts per task each rollout is one item, paired by (task, rollout
    index): the incumbent's j-th rollout of a task is compared against the
    candidate's j-th. Rollouts are not independent within a task, so this is
    mildly anti-conservative; it is reported alongside the raw gain/loss counts
    so a reader can judge for themselves.
    """
    if len(a) != len(b):
        raise ValueError(f"unequal lengths: {len(a)} vs {len(b)}")
    gains = sum(1 for x, y in zip(a, b) if (not x) and y)
    losses = sum(1 for x, y in zip(a, b) if x and (not y))
    n = len(a)
    return Paired(
        n=n,
        gains=gains,
        losses=losses,
        acc_a=(sum(1 for x in a if x) / n) if n else 0.0,
        acc_b=(sum(1 for x in b if x) / n) if n else 0.0,
        p_value=mcnemar_exact(gains, losses),
    )


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (sd is 0.0 for a single value)."""
    vals = list(values)
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return m, math.sqrt(var)
