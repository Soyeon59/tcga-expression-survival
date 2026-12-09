"""Run the expression-survival test over a list of genes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .survival import SURVIVAL_LEVELS, SurvivalResult, analyze_gene


def screen_genes(
    expression: pd.DataFrame,
    survival: pd.DataFrame,
    genes: list[str],
    **kwargs,
) -> pd.DataFrame:
    """Test each gene in `genes`.

    expression : genes x samples (preprocessed, log2 scale)
    survival   : indexed by sample, with columns `time` (days) and `event` (1 = death)
    kwargs     : passed to :func:`analyze_gene` (percent, min_log2_diff, alpha, ...)

    Returns one row per gene with p-value, group sizes, survival times at
    50/75/85% survival, direction and a signed risk score.
    """
    samples = expression.columns.intersection(survival.index)
    expr = expression[samples]
    time = survival.loc[samples, "time"].to_numpy(dtype=float)
    event = survival.loc[samples, "event"].to_numpy(dtype=int)

    rows = []
    for gene in genes:
        if gene not in expr.index:
            res = SurvivalResult(gene, "not_expressed")
        else:
            res = analyze_gene(gene, expr.loc[gene].to_numpy(dtype=float), time, event, **kwargs)
        row = {
            "gene": res.gene,
            "status": res.status,
            "p_value": res.p_value,
            "n_top": res.n_top,
            "n_bottom": res.n_bottom,
            "median_log2_diff": res.median_diff,
            "direction": res.direction,
            "risk_score": res.risk_score,
        }
        for lv, top, bottom in zip(SURVIVAL_LEVELS, res.top_times or [np.nan] * 3, res.bottom_times or [np.nan] * 3):
            row[f"days_to_{int(lv * 100)}pct_top"] = top
            row[f"days_to_{int(lv * 100)}pct_bottom"] = bottom
        rows.append(row)
    return pd.DataFrame(rows)
