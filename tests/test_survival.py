import numpy as np
import pandas as pd
import pytest
from lifelines.statistics import logrank_test as lifelines_logrank

from expression_survival import (
    kaplan_meier,
    logrank_test,
    quantile_normalize,
    screen_genes,
    survival_direction,
    survival_time_at,
    analyze_gene,
)
from expression_survival.survival import split_groups


@pytest.fixture
def cohort():
    rng = np.random.default_rng(0)
    n = 160
    expression = rng.normal(5, 1.5, n)
    hazard = np.exp(0.6 * (expression - 5))           # high expression -> shorter survival
    time = np.minimum(np.ceil(rng.exponential(800 / hazard)), 1825)
    event = ((rng.random(n) > 0.3) & (time < 1825)).astype(int)
    return expression, time, event


def test_logrank_matches_lifelines(cohort):
    expression, time, event = cohort
    top, bottom = split_groups(expression)
    ours = logrank_test(time[top], event[top], time[bottom], event[bottom])
    ref = lifelines_logrank(time[top], time[bottom], event[top], event[bottom]).p_value
    assert ours == pytest.approx(ref, rel=1e-10)


def test_continuity_correction_is_more_conservative(cohort):
    expression, time, event = cohort
    top, bottom = split_groups(expression)
    args = (time[top], event[top], time[bottom], event[bottom])
    assert logrank_test(*args, continuity_correction=True) > logrank_test(*args)


def test_kaplan_meier_hand_example():
    # deaths at 2 and 4, censored at 3 and 5
    times, surv = kaplan_meier(np.array([2, 3, 4, 5]), np.array([1, 0, 1, 0]))
    assert times.tolist() == [0, 2, 4]
    assert surv == pytest.approx([1, 0.75, 0.375])


def test_survival_time_at():
    time, event = np.array([2, 3, 4, 5]), np.array([1, 0, 1, 0])
    assert survival_time_at(time, event, 0.5) == 4        # survival 0.375 < 0.5 at day 4
    assert survival_time_at(time, event, 0.85) == 2
    assert survival_time_at(time, event, 0.3, max_time=1825) == 1825   # never below 0.3


def test_percentiles_follow_matlab_prctile():
    top, bottom = split_groups(np.arange(1, 11, dtype=float), 25)
    # MATLAB: prctile(1:10, 25) = 3, prctile(1:10, 75) = 8
    assert np.flatnonzero(bottom).tolist() == [0, 1, 2]
    assert np.flatnonzero(top).tolist() == [7, 8, 9]


@pytest.mark.parametrize("top, bottom, expected", [
    ([900, 400, 200], [600, 400, 200], 1.0),     # decided at 50% survival
    ([500, 300, 200], [500, 450, 200], -1.0),    # tie at 50%, decided at 75%
    ([500, 300, 250], [500, 300, 100], 1.0),     # decided at 85%
])
def test_survival_direction(top, bottom, expected):
    assert survival_direction(top, bottom) == expected


def test_survival_direction_tie_is_nan():
    assert np.isnan(survival_direction([1, 2, 3], [1, 2, 3]))


def test_high_risk_gene_is_unfavourable(cohort):
    expression, time, event = cohort
    res = analyze_gene("G", expression, time, event)
    assert res.status == "tested"
    assert res.p_value < 0.05
    assert res.direction == -1
    assert res.risk_score > 0


def test_small_expression_difference_is_not_tested(cohort):
    _, time, event = cohort
    flat = np.random.default_rng(1).normal(5, 0.05, time.size)
    res = analyze_gene("flat", flat, time, event)
    assert res.status == "small_difference"
    assert np.isnan(res.p_value)


def test_quantile_normalize_without_missing_values():
    x = np.random.default_rng(2).gamma(2, 2, (50, 4))
    q = quantile_normalize(x)
    sorted_cols = np.sort(q, axis=0)
    assert np.allclose(sorted_cols, sorted_cols[:, [0]])   # identical distributions
    assert (np.argsort(q, axis=0) == np.argsort(x, axis=0)).all()   # ranks preserved


def test_quantile_normalize_keeps_nans():
    x = np.random.default_rng(3).gamma(2, 2, (30, 3))
    x[[1, 5, 9], 0] = np.nan
    q = quantile_normalize(x)
    assert np.array_equal(np.isnan(q), np.isnan(x))


def test_screen_genes(cohort):
    expression, time, event = cohort
    samples = [f"S{i}" for i in range(time.size)]
    expr = pd.DataFrame([expression, expression[::-1]], index=["A", "B"], columns=samples)
    surv = pd.DataFrame({"time": time, "event": event}, index=samples)
    out = screen_genes(expr, surv, ["A", "B", "MISSING"])
    assert out["gene"].tolist() == ["A", "B", "MISSING"]
    assert out.set_index("gene").loc["MISSING", "status"] == "not_expressed"
    assert {"days_to_50pct_top", "days_to_85pct_bottom", "risk_score"} <= set(out.columns)
