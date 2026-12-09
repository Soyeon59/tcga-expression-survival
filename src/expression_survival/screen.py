import numpy as np
import pandas as pd

from .survival import SURV_LEVELS, analyze_gene, risk_score


def survival_screen(exp_df, surv_df, genes, **kwargs):
    """Run analyze_gene for each gene.

    exp_df  : genes x samples (log2, preprocessed)
    surv_df : samples x [time, event]
    kwargs  : prc, fold, p_cut, ...
    """
    samples = exp_df.columns.intersection(surv_df.index)
    exp_df = exp_df[samples]
    time = surv_df.loc[samples, "time"].to_numpy(dtype=float)
    event = surv_df.loc[samples, "event"].to_numpy(dtype=int)

    rows = []
    for gene in genes:
        if gene in exp_df.index:
            res = analyze_gene(exp_df.loc[gene].to_numpy(dtype=float), time, event, **kwargs)
        else:
            res = {"status": "not_expressed", "p_value": np.nan, "n_top": 0, "n_bottom": 0,
                   "median_log2_diff": np.nan, "corr_dir": 0.0, "surv_top": [np.nan] * 3, "surv_bottom": [np.nan] * 3}

        row = {"gene": gene}
        row.update({k: res[k] for k in ["status", "p_value", "n_top", "n_bottom", "median_log2_diff", "corr_dir"]})
        row["risk_score"] = risk_score(res["p_value"], res["corr_dir"]) if res["status"] == "tested" else 0.0
        for lv, st, sb in zip(SURV_LEVELS, res["surv_top"], res["surv_bottom"]):
            row[f"days_{int(lv * 100)}pct_top"] = st
            row[f"days_{int(lv * 100)}pct_bottom"] = sb
        rows.append(row)
    return pd.DataFrame(rows)
