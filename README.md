# tcga-expression-survival

**Does high expression of a gene go with better or worse patient survival?**
This package answers that for TCGA tumour cohorts. It splits patients into high- and low-expression groups, compares their overall survival with Kaplan–Meier curves and the log-rank test, and calls the direction of the effect.

I used this analysis in a pancreatic cancer (PDAC) project to screen candidate target genes for prognostic value. This repository is a clean Python reimplementation of that MATLAB workflow, with tests and a fully public example.

![Kaplan-Meier curves for 11 genes in TCGA-PAAD](results/TCGA-PAAD_km_grid.png)

## Method

For each gene:

1. **Preprocess** (whole cohort): keep genes with FPKM > 1 in more than half of the tumours, take log2(FPKM + 1), and quantile-normalize across samples (zeros are treated as missing during normalization).
2. **Group** patients into the top 25% and bottom 25% by expression. Percentiles use the midpoint rule, as in MATLAB `prctile`.
3. **Filter** genes with too little spread: the test runs only if the median log2 expression differs between groups by more than 0.58 (1.5-fold).
4. **Test** overall survival, truncated at 5 years, with the log-rank test.
5. **Call the direction** for genes with p < 0.05. Compare the days until survival drops below 50% in each group. If tied, compare at 75%, then 85%.
   - **+1 (favourable):** the high-expression group survives longer.
   - **−1 (unfavourable):** the high-expression group survives shorter.
6. **Risk score** = signed −log10(p). It is positive when high expression goes with worse survival, which makes it easy to rank candidates.

## Example: TCGA pancreatic adenocarcinoma

`scripts/run_tcga_example.py` downloads TCGA-PAAD from the [UCSC Xena GDC hub](https://gdc.xenahubs.net). The cohort has 178 primary tumours, 12,973 expressed genes and 91 deaths within 5 years. The script then tests genes with known roles in PDAC.

| Gene | Role | log-rank p | High expression | Risk score |
|---|---|---:|---|---:|
| MET | invasion | 9.7e-07 | worse survival | 6.01 |
| CDK1 | proliferation | 1.5e-04 | worse survival | 3.84 |
| LAMC2 | invasion | 1.8e-04 | worse survival | 3.74 |
| S100A2 | basal-like marker | 1.7e-03 | worse survival | 2.77 |
| KRT6A | basal-like marker | 3.1e-03 | worse survival | 2.51 |
| KRAS | driver | 3.8e-03 | worse survival | 2.42 |
| MKI67 | proliferation | 5.8e-03 | worse survival | 2.23 |
| SMAD4 | tumour suppressor | 0.047 | better survival | −1.33 |
| TP53 | tumour suppressor | 0.15 | n.s. | 0 |
| CDKN2A | tumour suppressor | 0.70 | n.s. | 0 |
| GATA6 | classical-subtype marker | 0.96 | n.s. | 0 |
| KRT81 | basal-like marker | — | below expression filter | — |

Basal-like, invasion and proliferation genes are associated with shorter survival, which is consistent with the more aggressive basal-like PDAC subtype. Full table: [`results/TCGA-PAAD_survival_screen.csv`](results/TCGA-PAAD_survival_screen.csv).

These are single-gene, unadjusted comparisons on one cohort. They are meant for screening and prioritization, not as independent prognostic claims.

## Usage

```bash
pip install -e ".[test]"
python scripts/run_tcga_example.py                         # TCGA-PAAD, default genes
python scripts/run_tcga_example.py --project TCGA-LIHC --genes AFP GPC3 MKI67
```

As a library:

```python
from expression_survival import preprocess_expression, screen_genes
from expression_survival.data import download, load_cohort

fpkm, survival = load_cohort(download("TCGA-PAAD", Path("data")))
expression = preprocess_expression(fpkm)
results = screen_genes(expression, survival, ["MET", "CDK1"], percent=25, min_log2_diff=0.58)
```

`screen_genes` takes any genes × samples expression table and a survival table with `time` and `event` columns, so it also works on non-TCGA cohorts.

## Validation

- **Unit tests** (`pytest`, run on every push via GitHub Actions) check the Kaplan–Meier estimator on hand-computed examples, the log-rank test against [lifelines](https://lifelines.readthedocs.io), percentile grouping against MATLAB `prctile`, the direction rule, quantile normalization and the end-to-end screen.
- **Against the original MATLAB pipeline** (synthetic cohort, 40 genes):
  - Quantile normalization matches MATLAB `quantilenorm` to within 1e-14.
  - Group assignment and the days-to-50/75/85%-survival values used for the direction call are identical.
- **Log-rank p-values differ by design.** The original pipeline used a third-party MATLAB log-rank routine with a Yates continuity correction and its own at-risk bookkeeping. Its p-values differ from the textbook log-rank test on the same data. This package uses the standard test (identical to lifelines). `continuity_correction=True` adds the Yates correction.

## Project layout

```
src/expression_survival/
    preprocess.py   expression filter, log transform, quantile normalization
    survival.py     Kaplan-Meier, log-rank, group split, direction call
    screen.py       run the test over a gene list
    data.py         download / load TCGA cohorts from UCSC Xena
    plot.py         Kaplan-Meier figures
scripts/run_tcga_example.py
tests/test_survival.py
results/            example output on TCGA-PAAD
```

## License

Copyright (c) 2026 Soyeon Chun. All rights reserved.
