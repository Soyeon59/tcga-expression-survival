"""Kaplan-Meier plots for top vs bottom expression groups."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .survival import kaplan_meier, split_groups

TOP_COLOR = "#c0392b"
BOTTOM_COLOR = "#2463a6"


def _step(ax, time, event, color, label):
    times, surv = kaplan_meier(time, event)
    end = max(time.max(), times[-1])
    ax.step(np.append(times, end), np.append(surv, surv[-1]), where="post", color=color, lw=1.8, label=label)
    # censoring marks on the curve
    cens = time[event == 0]
    level = np.array([surv[np.searchsorted(times, c, side="right") - 1] for c in cens])
    ax.plot(cens, level, "|", color=color, ms=7, mew=1.2)


def km_plot(ax, gene, expression, time, event, p_value=None, percent=25):
    """Draw Kaplan-Meier curves for the top and bottom `percent`% expression groups."""
    expression, time, event = (np.asarray(a, dtype=float) for a in (expression, time, event))
    top, bottom = split_groups(expression, percent)
    _step(ax, time[top], event[top], TOP_COLOR, f"High (top {percent}%, n={top.sum()})")
    _step(ax, time[bottom], event[bottom], BOTTOM_COLOR, f"Low (bottom {percent}%, n={bottom.sum()})")
    title = gene if p_value is None or not np.isfinite(p_value) else f"{gene}   log-rank p = {p_value:.3g}"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Days")
    ax.set_ylabel("Overall survival")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(left=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    return ax


def km_grid(genes, expression, survival, results, percent=25, ncols=4):
    """Grid of Kaplan-Meier plots; `results` is the output of screen_genes()."""
    samples = expression.columns.intersection(survival.index)
    pvals = results.set_index("gene")["p_value"]
    genes = [g for g in genes if g in expression.index]
    nrows = int(np.ceil(len(genes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows), squeeze=False)
    for ax, gene in zip(axes.flat, genes):
        km_plot(ax, gene, expression.loc[gene, samples], survival.loc[samples, "time"],
                survival.loc[samples, "event"], pvals.get(gene), percent)
    for ax in axes.flat[len(genes):]:
        ax.axis("off")
    fig.tight_layout()
    return fig
