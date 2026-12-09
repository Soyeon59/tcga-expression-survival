"""Download and load TCGA cohorts from the UCSC Xena GDC hub."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

XENA_HUB = "https://gdc.xenahubs.net/download"
PROBEMAP = "gencode.v36.annotation.gtf.gene.probemap"


def xena_files(project: str) -> dict[str, str]:
    return {
        "expression": f"{project}.star_fpkm.tsv.gz",
        "survival": f"{project}.survival.tsv.gz",
        "probemap": PROBEMAP,
    }


def download(project: str, data_dir: Path) -> dict[str, Path]:
    """Download expression, survival and gene annotation files if they are missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, name in xena_files(project).items():
        path = data_dir / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(f"{XENA_HUB}/{name}", path)
        paths[key] = path
    return paths


def load_cohort(paths: dict[str, Path], max_days: float = 1825.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one TCGA cohort.

    Returns
    -------
    fpkm : genes (symbols) x primary-tumour samples, linear FPKM
    survival : indexed by sample, columns `time` (days, capped at `max_days`)
               and `event` (1 = death within follow-up)
    """
    log_fpkm = pd.read_csv(paths["expression"], sep="\t", index_col=0)
    probemap = pd.read_csv(paths["probemap"], sep="\t", index_col=0)

    # primary tumours only (sample type 01), one sample per patient
    tumour = [s for s in log_fpkm.columns if s[13:15] == "01"]
    tumour = pd.Series(tumour, index=[s[:12] for s in tumour])
    tumour = tumour[~tumour.index.duplicated()].to_list()
    log_fpkm = log_fpkm[tumour]

    # Ensembl IDs -> gene symbols; keep the most highly expressed ID per symbol
    symbols = probemap["gene"].reindex(log_fpkm.index)
    log_fpkm = log_fpkm[symbols.notna().to_numpy()]
    log_fpkm.index = symbols.dropna().to_numpy()
    order = log_fpkm.mean(axis=1).sort_values(ascending=False).index
    log_fpkm = log_fpkm.loc[order]
    log_fpkm = log_fpkm[~log_fpkm.index.duplicated()].sort_index()

    fpkm = np.power(2.0, log_fpkm) - 1          # Xena stores log2(FPKM + 1)

    surv = pd.read_csv(paths["survival"], sep="\t", index_col=0)
    surv = surv.reindex(tumour).dropna(subset=["OS.time", "OS"])
    survival = pd.DataFrame({
        "time": np.minimum(surv["OS.time"], max_days),
        "event": ((surv["OS"] == 1) & (surv["OS.time"] <= max_days)).astype(int),
    }, index=surv.index)
    return fpkm, survival
