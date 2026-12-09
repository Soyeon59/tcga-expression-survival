# TCGA-PAAD example: top vs bottom 25% survival for PDAC-related genes
#   python scripts/run_tcga_example.py
#   python scripts/run_tcga_example.py --project TCGA-LIHC --genes AFP GPC3 MKI67

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from expression_survival import preprocess, survival_screen
from expression_survival.data import download, load_tcga
from expression_survival.plot import km_grid

GENES = ["KRAS", "TP53", "SMAD4", "CDKN2A",    # drivers
         "GATA6",                               # classical subtype
         "KRT6A", "KRT81", "S100A2",            # basal-like
         "MET", "LAMC2",                        # invasion
         "MKI67", "CDK1"]                       # proliferation

parser = argparse.ArgumentParser()
parser.add_argument("--project", default="TCGA-PAAD")
parser.add_argument("--genes", nargs="+", default=GENES)
parser.add_argument("--data-dir", default="data")
parser.add_argument("--out-dir", default="results")
parser.add_argument("--prc", type=float, default=25)
parser.add_argument("--fold", type=float, default=0.58)
args = parser.parse_args()

fpkm, survival = load_tcga(download(args.project, args.data_dir))
exp_df = preprocess(fpkm)
print(f"{args.project}: {exp_df.shape[1]} tumors, {exp_df.shape[0]} expressed genes, "
      f"{survival['event'].sum()} deaths in 5 years")

result = survival_screen(exp_df, survival, args.genes, prc=args.prc, fold=args.fold)
print(result[["gene", "status", "p_value", "corr_dir", "risk_score"]].to_string(index=False))

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
result.to_csv(out / f"{args.project}_survival_screen.csv", index=False)
km_grid(args.genes, exp_df, survival, result, prc=args.prc).savefig(out / f"{args.project}_km_grid.png", dpi=150)
