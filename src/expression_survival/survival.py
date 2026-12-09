import numpy as np
from scipy.stats import norm

# survival levels compared in order (50% -> 75% -> 85% still alive)
SURV_LEVELS = (0.50, 0.75, 0.85)


def kaplan_meier(time, event):
    # event: 1 = death, 0 = censored
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    t_km, s_km = [0.0], [1.0]
    s = 1.0
    for ti in np.unique(time[event == 1]):
        n_risk = np.sum(time >= ti)
        n_death = np.sum((time == ti) & (event == 1))
        s *= 1 - n_death / n_risk
        t_km.append(ti)
        s_km.append(s)
    return np.array(t_km), np.array(s_km)


def surv_time(time, event, level, max_day=1825):
    # first day survival drops below `level`; max_day if never (e.g. median not reached)
    t_km, s_km = kaplan_meier(time, event)
    below = t_km[s_km < level]
    return float(below[0]) if len(below) else float(max_day)


def logrank(time1, event1, time2, event2, yates=False):
    # two-sided log-rank p-value. yates=True subtracts 0.5 from |O-E|
    t = np.concatenate([time1, time2]).astype(float)
    e = np.concatenate([event1, event2]).astype(int)
    g = np.r_[np.zeros(len(time1)), np.ones(len(time2))]

    o_e, v = 0.0, 0.0
    for ti in np.unique(t[e == 1]):
        risk = t >= ti
        n, n1 = risk.sum(), (risk & (g == 0)).sum()
        dead = (t == ti) & (e == 1)
        d, d1 = dead.sum(), (dead & (g == 0)).sum()
        o_e += d1 - d * n1 / n
        if n > 1:
            v += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)

    if v == 0:
        return np.nan
    z = max(abs(o_e) - (0.5 if yates else 0), 0) / np.sqrt(v)
    return float(2 * norm.sf(z))


def split_top_bottom(exp, prc=25):
    # same as MATLAB prctile (midpoint rule)
    a = exp >= np.percentile(exp, 100 - prc, method="hazen")
    b = exp <= np.percentile(exp, prc, method="hazen")
    return a, b


def get_corr_dir(surv_top, surv_bot):
    # +1: top group survives longer, -1: shorter, NaN: no difference at 50/75/85%
    for st, sb in zip(surv_top, surv_bot):
        if st > sb:
            return 1.0
        if sb > st:
            return -1.0
    return np.nan


def analyze_gene(exp, time, event, prc=25, fold=0.58, p_cut=0.05, max_day=1825, yates=False):
    """Top vs bottom prc% survival comparison for one gene.

    Test only if median log2 exp differs by more than `fold` (0.58 = 1.5-fold).
    corr_dir is set only for p < p_cut (0 otherwise).
    """
    exp = np.asarray(exp, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)

    a, b = split_top_bottom(exp, prc)
    diff = np.median(exp[a]) - np.median(exp[b])
    a = a & ~np.isnan(time)
    b = b & ~np.isnan(time)

    res = {"status": "small_difference", "p_value": np.nan, "n_top": int(a.sum()), "n_bottom": int(b.sum()),
           "median_log2_diff": float(diff), "corr_dir": 0.0,
           "surv_top": [np.nan] * 3, "surv_bottom": [np.nan] * 3}
    if not diff > fold:
        return res

    res["status"] = "tested"
    res["p_value"] = logrank(time[a], event[a], time[b], event[b], yates)
    res["surv_top"] = [surv_time(time[a], event[a], lv, max_day) for lv in SURV_LEVELS]
    res["surv_bottom"] = [surv_time(time[b], event[b], lv, max_day) for lv in SURV_LEVELS]
    if res["p_value"] < p_cut:
        res["corr_dir"] = get_corr_dir(res["surv_top"], res["surv_bottom"])
    return res


def risk_score(p_value, corr_dir):
    # signed -log10(p); positive = high expression with worse survival
    if not np.isfinite(corr_dir) or corr_dir == 0:
        return 0.0
    return float(corr_dir * np.log10(p_value))
