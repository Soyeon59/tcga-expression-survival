"""Kaplan-Meier, log-rank test and top-vs-bottom expression group comparison."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

#: survival levels (fraction still alive) at which the two groups are compared, in order
SURVIVAL_LEVELS = (0.50, 0.75, 0.85)


def kaplan_meier(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate. Returns (event_times, survival) as a step function.

    `event` is 1 for an observed death and 0 for a censored observation.
    The first point is (0, 1).
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    death_times = np.unique(time[event == 1])
    surv = 1.0
    times, values = [0.0], [1.0]
    for t in death_times:
        at_risk = np.sum(time >= t)
        deaths = np.sum((time == t) & (event == 1))
        surv *= 1 - deaths / at_risk
        times.append(t)
        values.append(surv)
    return np.array(times), np.array(values)


def survival_time_at(time: np.ndarray, event: np.ndarray, level: float, max_time: float = 1825.0) -> float:
    """First time at which Kaplan-Meier survival falls below `level`.

    Returns `max_time` if survival never drops below `level` within follow-up
    (e.g. median survival not reached).
    """
    times, surv = kaplan_meier(time, event)
    below = times[surv < level]
    return float(below[0]) if below.size else float(max_time)


def logrank_test(time1, event1, time2, event2, continuity_correction: bool = False) -> float:
    """Two-sided log-rank test p-value for two groups.

    By default this is the standard log-rank test (identical to lifelines'
    ``logrank_test``). With `continuity_correction=True` the statistic becomes
    ``z = (|O1 - E1| - 0.5) / sqrt(V)`` (Yates correction), which is more
    conservative for small groups.
    """
    t = np.concatenate([time1, time2]).astype(float)
    e = np.concatenate([event1, event2]).astype(int)
    g = np.concatenate([np.zeros(len(time1), int), np.ones(len(time2), int)])

    o_minus_e, var = 0.0, 0.0
    for ti in np.unique(t[e == 1]):
        at_risk = t >= ti
        n = at_risk.sum()
        n1 = (at_risk & (g == 0)).sum()
        dead = (t == ti) & (e == 1)
        d = dead.sum()
        d1 = (dead & (g == 0)).sum()
        o_minus_e += d1 - d * n1 / n
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)

    if var == 0:
        return float("nan")
    stat = abs(o_minus_e) - (0.5 if continuity_correction else 0.0)
    z = max(stat, 0.0) / np.sqrt(var)
    return float(2 * norm.sf(z))


def survival_direction(top_times: list[float], bottom_times: list[float]) -> float:
    """+1 if the high-expression group survives longer, -1 if shorter, NaN if tied.

    Groups are compared at the first survival level where they differ
    (50%, then 75%, then 85% survival).
    """
    for top, bottom in zip(top_times, bottom_times):
        if top > bottom:
            return 1.0
        if bottom > top:
            return -1.0
    return float("nan")


@dataclass
class SurvivalResult:
    gene: str
    status: str                     # "tested", "small_difference", "not_expressed"
    p_value: float = float("nan")
    n_top: int = 0
    n_bottom: int = 0
    median_diff: float = float("nan")
    top_times: list[float] = field(default_factory=list)     # survival time at 50/75/85% for the top group
    bottom_times: list[float] = field(default_factory=list)
    direction: float = 0.0          # +1 favourable, -1 unfavourable, 0 not significant, NaN tied

    @property
    def risk_score(self) -> float:
        """-log10(p) signed so that positive = high expression with worse survival."""
        if self.status != "tested" or not np.isfinite(self.direction) or self.direction == 0:
            return 0.0
        return float(-self.direction * -np.log10(self.p_value))


def split_groups(expression: np.ndarray, percent: float = 25) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks for the top and bottom `percent`% of samples by expression.

    Percentiles use the midpoint ('hazen') rule, as in MATLAB's ``prctile``.
    """
    hi = np.percentile(expression, 100 - percent, method="hazen")
    lo = np.percentile(expression, percent, method="hazen")
    return expression >= hi, expression <= lo


def analyze_gene(
    gene: str,
    expression: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    percent: float = 25,
    min_log2_diff: float = 0.58,
    alpha: float = 0.05,
    max_time: float = 1825.0,
    continuity_correction: bool = False,
) -> SurvivalResult:
    """Compare survival of the top and bottom `percent`% expression groups for one gene.

    The test is run only if the median log2 expression of the top group exceeds
    that of the bottom group by more than `min_log2_diff` (0.58 = 1.5-fold).
    """
    expression = np.asarray(expression, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    top, bottom = split_groups(expression, percent)
    diff = float(np.median(expression[top]) - np.median(expression[bottom]))
    top &= ~np.isnan(time)       # patients without follow-up are dropped after grouping
    bottom &= ~np.isnan(time)
    result = SurvivalResult(gene, "small_difference", n_top=int(top.sum()), n_bottom=int(bottom.sum()),
                            median_diff=diff)
    if not diff > min_log2_diff:
        return result

    result.status = "tested"
    result.p_value = logrank_test(time[top], event[top], time[bottom], event[bottom], continuity_correction)
    result.top_times = [survival_time_at(time[top], event[top], lv, max_time) for lv in SURVIVAL_LEVELS]
    result.bottom_times = [survival_time_at(time[bottom], event[bottom], lv, max_time) for lv in SURVIVAL_LEVELS]
    if result.p_value < alpha:
        result.direction = survival_direction(result.top_times, result.bottom_times)
    return result
