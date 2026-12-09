import numpy as np
import pandas as pd
import pytest
from lifelines.statistics import logrank_test

from expression_survival import (analyze_gene, get_corr_dir, kaplan_meier, logrank, quantilenorm,
                                 split_top_bottom, surv_time, survival_screen)


@pytest.fixture
def cohort():
    # high expression -> shorter survival
    rng = np.random.default_rng(0)
    exp = rng.normal(5, 1.5, 160)
    time = np.minimum(np.ceil(rng.exponential(800 / np.exp(0.6 * (exp - 5)))), 1825)
    event = ((rng.random(160) > 0.3) & (time < 1825)).astype(int)
    return exp, time, event


def test_logrank_vs_lifelines(cohort):
    exp, time, event = cohort
    a, b = split_top_bottom(exp)
    p = logrank(time[a], event[a], time[b], event[b])
    assert p == pytest.approx(logrank_test(time[a], time[b], event[a], event[b]).p_value, rel=1e-10)


def test_yates_is_more_conservative(cohort):
    exp, time, event = cohort
    a, b = split_top_bottom(exp)
    assert logrank(time[a], event[a], time[b], event[b], yates=True) > logrank(time[a], event[a], time[b], event[b])


def test_kaplan_meier():
    # death at 2, 4 / censored at 3, 5
    t_km, s_km = kaplan_meier([2, 3, 4, 5], [1, 0, 1, 0])
    assert t_km.tolist() == [0, 2, 4]
    assert s_km == pytest.approx([1, 0.75, 0.375])


def test_surv_time():
    time, event = np.array([2, 3, 4, 5]), np.array([1, 0, 1, 0])
    assert surv_time(time, event, 0.5) == 4
    assert surv_time(time, event, 0.85) == 2
    assert surv_time(time, event, 0.3) == 1825      # never below 0.3


def test_prctile_like_matlab():
    # MATLAB prctile(1:10, 25) = 3, prctile(1:10, 75) = 8
    a, b = split_top_bottom(np.arange(1, 11, dtype=float), 25)
    assert np.flatnonzero(b).tolist() == [0, 1, 2]
    assert np.flatnonzero(a).tolist() == [7, 8, 9]


@pytest.mark.parametrize("top, bot, expected", [
    ([900, 400, 200], [600, 400, 200], 1),      # 50%
    ([500, 300, 200], [500, 450, 200], -1),     # tie at 50% -> 75%
    ([500, 300, 250], [500, 300, 100], 1),      # 85%
])
def test_corr_dir(top, bot, expected):
    assert get_corr_dir(top, bot) == expected


def test_corr_dir_tie():
    assert np.isnan(get_corr_dir([1, 2, 3], [1, 2, 3]))


def test_risk_gene(cohort):
    res = analyze_gene(*cohort)
    assert res["status"] == "tested"
    assert res["p_value"] < 0.05
    assert res["corr_dir"] == -1


def test_small_difference_not_tested(cohort):
    _, time, event = cohort
    flat = np.random.default_rng(1).normal(5, 0.05, len(time))
    res = analyze_gene(flat, time, event)
    assert res["status"] == "small_difference"
    assert np.isnan(res["p_value"])


def test_quantilenorm():
    x = np.random.default_rng(2).gamma(2, 2, (50, 4))
    q = quantilenorm(x)
    assert np.allclose(np.sort(q, axis=0), np.sort(q, axis=0)[:, [0]])
    assert (np.argsort(q, axis=0) == np.argsort(x, axis=0)).all()


def test_quantilenorm_nan():
    x = np.random.default_rng(3).gamma(2, 2, (30, 3))
    x[[1, 5, 9], 0] = np.nan
    assert np.array_equal(np.isnan(quantilenorm(x)), np.isnan(x))


def test_survival_screen(cohort):
    exp, time, event = cohort
    samples = [f"S{i}" for i in range(len(time))]
    exp_df = pd.DataFrame([exp, exp[::-1]], index=["A", "B"], columns=samples)
    surv_df = pd.DataFrame({"time": time, "event": event}, index=samples)
    out = survival_screen(exp_df, surv_df, ["A", "B", "MISSING"]).set_index("gene")
    assert out.loc["MISSING", "status"] == "not_expressed"
    assert out.loc["A", "risk_score"] > 0
