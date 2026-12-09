import matplotlib.pyplot as plt
import numpy as np

from .survival import kaplan_meier, split_top_bottom


def km_step(ax, time, event, color, label):
    t_km, s_km = kaplan_meier(time, event)
    end = max(time.max(), t_km[-1])
    ax.step(np.append(t_km, end), np.append(s_km, s_km[-1]), where="post", color=color, lw=1.8, label=label)
    # censored marks
    cen = time[event == 0]
    ax.plot(cen, [s_km[np.searchsorted(t_km, c, side="right") - 1] for c in cen], "|", color=color, ms=7)


def km_plot(ax, gene, exp, time, event, p_value=None, prc=25):
    exp, time, event = (np.asarray(v, dtype=float) for v in (exp, time, event))
    a, b = split_top_bottom(exp, prc)
    km_step(ax, time[a], event[a], "#c0392b", f"Top {prc}% (n={a.sum()})")
    km_step(ax, time[b], event[b], "#2463a6", f"Bottom {prc}% (n={b.sum()})")
    title = gene if p_value is None or np.isnan(p_value) else f"{gene}   log-rank p = {p_value:.3g}"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Days")
    ax.set_ylabel("Overall survival")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(left=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def km_grid(genes, exp_df, surv_df, result, prc=25, ncol=4):
    samples = exp_df.columns.intersection(surv_df.index)
    pval = result.set_index("gene")["p_value"]
    genes = [g for g in genes if g in exp_df.index]
    nrow = int(np.ceil(len(genes) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow), squeeze=False)
    for ax, g in zip(axes.flat, genes):
        km_plot(ax, g, exp_df.loc[g, samples], surv_df.loc[samples, "time"], surv_df.loc[samples, "event"], pval.get(g), prc)
    for ax in axes.flat[len(genes):]:
        ax.axis("off")
    fig.tight_layout()
    return fig
