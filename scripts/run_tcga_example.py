"""Example: expression-survival screen on TCGA pancreatic adenocarcinoma (PAAD).

Downloads public TCGA data from the UCSC Xena GDC hub, preprocesses it, tests a
list of genes and writes a results table and Kaplan-Meier plots.

    python scripts/run_tcga_example.py
    python scripts/run_tcga_example.py --project TCGA-LIHC --genes AFP GPC3 MKI67
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from expression_survival import preprocess_expression, screen_genes
from expression_survival.data import download, load_cohort
from expression_survival.plot import km_grid

# Genes with well-described roles in pancreatic cancer biology or subtypes
DEFAULT_GENES = [
    "KRAS", "TP53", "SMAD4", "CDKN2A",      # driver genes
    "GATA6",                                 # classical subtype marker
    "KRT6A", "KRT81", "S100A2",              # basal-like / quasi-mesenchymal markers
    "MET", "LAMC2",                          # invasion
    "MKI67", "CDK1",                         # proliferation
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default="TCGA-PAAD")
    parser.add_argument("--genes", nargs="+", default=DEFAULT_GENES)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--percent", type=float, default=25)
    parser.add_argument("--min-log2-diff", type=float, default=0.58)
    args = parser.parse_args()

    paths = download(args.project, args.data_dir)
    fpkm, survival = load_cohort(paths)
    expression = preprocess_expression(fpkm)
    print(f"{args.project}: {expression.shape[1]} tumours, {expression.shape[0]} expressed genes, "
          f"{int(survival['event'].sum())} deaths within 5 years")

    results = screen_genes(expression, survival, args.genes,
                           percent=args.percent, min_log2_diff=args.min_log2_diff)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = args.out_dir / f"{args.project}_survival_screen.csv"
    results.to_csv(table, index=False)
    print(results[["gene", "status", "p_value", "direction", "risk_score"]].to_string(index=False))

    fig = km_grid(args.genes, expression, survival, results, percent=args.percent)
    figure = args.out_dir / f"{args.project}_km_grid.png"
    fig.savefig(figure, dpi=150)
    print(f"saved {table} and {figure}")


if __name__ == "__main__":
    main()
