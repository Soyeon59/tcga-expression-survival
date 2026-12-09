import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# UCSC Xena GDC hub
XENA = "https://gdc.xenahubs.net/download"
PROBEMAP = "gencode.v36.annotation.gtf.gene.probemap"


def download(project, data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    files = {"exp": f"{project}.star_fpkm.tsv.gz", "surv": f"{project}.survival.tsv.gz", "probemap": PROBEMAP}
    paths = {}
    for key, name in files.items():
        paths[key] = data_dir / name
        if not paths[key].exists():
            print("downloading", name)
            urllib.request.urlretrieve(f"{XENA}/{name}", paths[key])
    return paths


def load_tcga(paths, max_day=1825):
    """Returns fpkm (gene symbols x primary tumors, linear scale) and survival (time, event).

    survival is cut at max_day (5 years); deaths after that are censored.
    """
    log_fpkm = pd.read_csv(paths["exp"], sep="\t", index_col=0)    # log2(FPKM+1)
    probemap = pd.read_csv(paths["probemap"], sep="\t", index_col=0)

    # primary tumor (-01) only, one sample per patient
    tumor = pd.Series([s for s in log_fpkm.columns if s[13:15] == "01"])
    tumor = tumor[~tumor.str[:12].duplicated()].tolist()
    log_fpkm = log_fpkm[tumor]

    # ensembl -> symbol, keep the highest expressed id for duplicated symbols
    symbol = probemap["gene"].reindex(log_fpkm.index)
    log_fpkm = log_fpkm[symbol.notna().to_numpy()]
    log_fpkm.index = symbol.dropna().to_numpy()
    log_fpkm = log_fpkm.loc[log_fpkm.mean(axis=1).sort_values(ascending=False).index]
    log_fpkm = log_fpkm[~log_fpkm.index.duplicated()].sort_index()
    fpkm = 2 ** log_fpkm - 1

    surv = pd.read_csv(paths["surv"], sep="\t", index_col=0).reindex(tumor).dropna(subset=["OS.time", "OS"])
    survival = pd.DataFrame({
        "time": np.minimum(surv["OS.time"], max_day),
        "event": ((surv["OS"] == 1) & (surv["OS.time"] <= max_day)).astype(int),
    }, index=surv.index)
    return fpkm, survival
