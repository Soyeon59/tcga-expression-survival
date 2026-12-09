import numpy as np
import pandas as pd
from scipy.stats import rankdata


def quantilenorm(x):
    # same as MATLAB quantilenorm (mean reference). NaN is ignored and kept as NaN
    x = np.asarray(x, dtype=float)
    m, n = x.shape
    grid = np.arange(1, m + 1)

    sorted_x = np.empty_like(x)
    for j in range(n):
        col = np.sort(x[~np.isnan(x[:, j]), j])
        k = len(col)
        sorted_x[:, j] = col if k == m else np.interp(np.linspace(1, k, m), np.arange(1, k + 1), col)
    ref = sorted_x.mean(axis=1)

    x_norm = np.full_like(x, np.nan)
    for j in range(n):
        ok = ~np.isnan(x[:, j])
        k = ok.sum()
        r = rankdata(x[ok, j])
        pos = 1 + (m - 1) * (r - 1) / (k - 1) if k > 1 else np.ones(k)
        x_norm[ok, j] = np.interp(pos, grid, ref)
    return x_norm


def preprocess(fpkm, min_fpkm=1, min_frac=0.5):
    """FPKM (genes x samples) -> filtered, log2, quantile normalized.

    keep genes with FPKM > 1 in more than half of the samples.
    zeros are set to NaN before qnorm and back to 0 after.
    """
    ind_exp = (fpkm > min_fpkm).sum(axis=1) > fpkm.shape[1] * min_frac
    fpkm_exp = np.log2(fpkm[ind_exp].to_numpy(dtype=float) + 1)
    fpkm_exp[fpkm_exp == 0] = np.nan
    fpkm_qnorm = quantilenorm(fpkm_exp)
    fpkm_qnorm[np.isnan(fpkm_qnorm)] = 0
    return pd.DataFrame(fpkm_qnorm, index=fpkm.index[ind_exp], columns=fpkm.columns)
