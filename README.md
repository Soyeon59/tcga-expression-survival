# tcga-expression-survival

Survival analysis of TCGA patients split by gene expression (top 25% vs bottom 25%).

I originally did this in MATLAB to check the prognostic value of candidate target genes in a pancreatic cancer (PDAC) project. This is a Python version of that workflow, with an example on public TCGA-PAAD data.

![TCGA-PAAD KM curves](results/TCGA-PAAD_km_grid.png)

## What it does

For each gene:

1. Keep genes with FPKM > 1 in more than half of the tumors, log2(FPKM+1), quantile normalization
2. Split patients into top / bottom 25% by expression
3. Test only if the median expression differs by > 0.58 (log2, 1.5-fold)
4. Log-rank test on overall survival (cut at 5 years)
5. If p < 0.05, decide the direction (`corr_dir`) from the day survival drops below 50% in each group (if tied, 75% and then 85%)
   - +1: high expression → longer survival
   - −1: high expression → shorter survival
6. `risk_score` = signed −log10(p), positive when high expression goes with worse survival

## TCGA-PAAD example

178 primary tumors, 91 deaths within 5 years (UCSC Xena GDC hub).

```
  gene   p_value  corr_dir  risk_score
   MET   9.7e-07      -1        6.01
  CDK1   1.5e-04      -1        3.84
 LAMC2   1.8e-04      -1        3.74
S100A2   1.7e-03      -1        2.77
 KRT6A   3.1e-03      -1        2.51
  KRAS   3.8e-03      -1        2.42
 MKI67   5.8e-03      -1        2.23
 SMAD4   0.047         1       -1.33
  TP53   0.15          0        0
CDKN2A   0.70          0        0
 GATA6   0.96          0        0
 KRT81   not expressed
```

Basal-like (KRT6A, S100A2), invasion (MET, LAMC2) and proliferation (MKI67, CDK1) genes go with shorter survival, which fits the more aggressive basal-like subtype of PDAC. These are single-gene, unadjusted tests, so I use them for screening, not as prognostic claims.

## Usage

```
pip install -e ".[test]"
python scripts/run_tcga_example.py
python scripts/run_tcga_example.py --project TCGA-LIHC --genes AFP GPC3 MKI67
```

```python
from expression_survival import preprocess, survival_screen
from expression_survival.data import download, load_tcga

fpkm, survival = load_tcga(download("TCGA-PAAD", "data"))
result = survival_screen(preprocess(fpkm), survival, ["MET", "CDK1"], prc=25, fold=0.58)
```

`survival_screen` works with any genes x samples table and a survival table with `time`, `event` columns.

## Notes

- Tests (`pytest`) check KM, log-rank (against lifelines), percentile split (same as MATLAB `prctile`), the direction rule and quantile normalization (same as MATLAB `quantilenorm`).
- I compared this with my original MATLAB code on simulated data. Grouping, quantile normalization and the days used for `corr_dir` are identical. Log-rank p-values are not: the MATLAB version used a File Exchange log-rank function with a Yates correction, and its p-values differ from the standard test. Here I use the standard log-rank test. `yates=True` adds the correction.

## License

Copyright (c) 2026 Soyeon Chun. All rights reserved.
