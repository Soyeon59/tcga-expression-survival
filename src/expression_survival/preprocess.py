"""Expression preprocessing: expression filter, log transform and quantile normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def filter_expressed(fpkm: pd.DataFrame, min_fpkm: float = 1.0, min_fraction: float = 0.5) -> pd.DataFrame:
    """Keep genes with FPKM > `min_fpkm` in more than `min_fraction` of samples.

    `fpkm` is genes x samples on the linear (not log) scale.
    """
    keep = (fpkm > min_fpkm).sum(axis=1) > fpkm.shape[1] * min_fraction
    return fpkm.loc[keep]


def quantile_normalize(x: np.ndarray) -> np.ndarray:
    """Quantile-normalize the columns of `x`, ignoring NaNs.

    Matches MATLAB's ``quantilenorm`` (default mean reference):
    each column's sorted non-NaN values are interpolated onto a common grid,
    the reference distribution is the row mean of those sorted columns, and
    every value is replaced by the reference value at its (tie-averaged)
    rank. NaNs stay NaN.
    """
    x = np.asarray(x, dtype=float)
    n_rows, n_cols = x.shape
    grid = np.arange(1, n_rows + 1)

    sorted_cols = np.empty_like(x)
    for j in range(n_cols):
        col = np.sort(x[~np.isnan(x[:, j]), j])
        n = col.size
        if n == n_rows:
            sorted_cols[:, j] = col
        else:
            sorted_cols[:, j] = np.interp(np.linspace(1, n, n_rows), np.arange(1, n + 1), col)
    reference = sorted_cols.mean(axis=1)

    out = np.full_like(x, np.nan)
    for j in range(n_cols):
        ok = ~np.isnan(x[:, j])
        n = ok.sum()
        ranks = rankdata(x[ok, j], method="average")
        positions = 1 + (n_rows - 1) * (ranks - 1) / (n - 1) if n > 1 else np.ones(n)
        out[ok, j] = np.interp(positions, grid, reference)
    return out


def preprocess_expression(fpkm: pd.DataFrame, min_fpkm: float = 1.0, min_fraction: float = 0.5) -> pd.DataFrame:
    """Filter, log2(FPKM + 1), quantile-normalize; zeros are excluded from normalization.

    Returns genes x samples. This is the preprocessing used before the
    survival screen: genes expressed in at least half of the tumours are kept,
    zero values are treated as missing during normalization and set back to 0
    afterwards.
    """
    expressed = filter_expressed(fpkm, min_fpkm, min_fraction)
    logged = np.log2(expressed.to_numpy(dtype=float) + 1)
    logged[logged == 0] = np.nan
    normalized = quantile_normalize(logged)
    normalized[np.isnan(normalized)] = 0
    return pd.DataFrame(normalized, index=expressed.index, columns=expressed.columns)
