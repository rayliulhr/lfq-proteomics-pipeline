"""Figures: volcano plot and a four-panel QC summary."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

UP, DOWN, NS, HIGHLIGHT = "#c0392b", "#2c6fbb", "#b0b0b0", "#e08e0b"


def volcano(results: pd.DataFrame, path, fdr: float = 0.05, min_abs_log2fc: float = 0.0,
            highlight: pd.Series | None = None, title: str | None = None):
    """Volcano plot of log2 fold change against -log10 p. Calls are by adjusted p-value."""
    r = results.dropna(subset=["p_value"])
    x, y = r["log2fc"], -np.log10(r["p_value"])
    sig = (r["adj_p_value"] <= fdr) & (x.abs() >= min_abs_log2fc)
    colors = np.where(~sig, NS, np.where(x > 0, UP, DOWN))
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.scatter(x, y, c=colors, s=14, linewidths=0, alpha=0.85)
    if highlight is not None:
        h = highlight.reindex(r.index).fillna(False).astype(bool)
        ax.scatter(x[h], y[h], facecolors="none", edgecolors=HIGHLIGHT, s=46, linewidths=1.1,
                   label="known spike-in proteins")
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    if sig.any() and (~sig).any():
        p_cut = r.loc[~sig & (r["adj_p_value"] > fdr), "p_value"].min() if (r["adj_p_value"] > fdr).any() else None
        if p_cut is not None and np.isfinite(p_cut):
            ax.axhline(-np.log10(p_cut), color="k", lw=0.6, ls="--")
    if min_abs_log2fc > 0:
        for s in (-1, 1):
            ax.axvline(s * min_abs_log2fc, color="k", lw=0.6, ls=":")
    m = r.attrs
    ax.set_xlabel(f"log2 fold change ({m.get('treatment', 'treatment')} / {m.get('control', 'control')})")
    ax.set_ylabel("-log10 p")
    ax.set_title(title or f"{int(sig.sum())} of {len(r)} proteins at FDR {fdr:g}", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _pca(mat: pd.DataFrame):
    x = mat.to_numpy(dtype=float).T
    x = x - x.mean(0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    var = s**2 / np.sum(s**2)
    return u[:, :2] * s[:2], var[:2]


def qc_figure(raw_log: pd.DataFrame, normalized: pd.DataFrame, final: pd.DataFrame,
              imputed_mask: pd.DataFrame, design: pd.DataFrame, path):
    """Four panels: proteins per sample, intensities before/after normalization,
    PCA of the final matrix, and observed against imputed value distributions."""
    groups = list(dict.fromkeys(design["group"]))
    palette = dict(zip(groups, plt.get_cmap("tab10").colors))
    sample_group = dict(zip(design["sample"], design["group"]))
    samples = list(raw_log.columns)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))

    ax = axs[0, 0]
    ax.bar(range(len(samples)), raw_log.notna().sum().to_numpy(), color=[palette[sample_group[s]] for s in samples])
    ax.set_xticks(range(len(samples)), samples, rotation=90, fontsize=7)
    ax.set_ylabel("proteins quantified")
    ax.set_title("Proteins per sample (after filtering)", fontsize=10)

    ax = axs[0, 1]
    pos = np.arange(len(samples))
    b1 = ax.boxplot([raw_log[s].dropna() for s in samples], positions=pos - 0.18, widths=0.3, patch_artist=True,
                    showfliers=False)
    b2 = ax.boxplot([normalized[s].dropna() for s in samples], positions=pos + 0.18, widths=0.3, patch_artist=True,
                    showfliers=False)
    for box in b1["boxes"]:
        box.set(facecolor="#d9d9d9")
    for box in b2["boxes"]:
        box.set(facecolor="#6fa8dc")
    ax.set_xticks(pos, samples, rotation=90, fontsize=7)
    ax.set_ylabel("log2 LFQ intensity")
    ax.set_title("Before (grey) and after (blue) normalization", fontsize=10)

    ax = axs[1, 0]
    scores, var = _pca(final)
    for g in groups:
        idx = [i for i, s in enumerate(samples) if sample_group[s] == g]
        ax.scatter(scores[idx, 0], scores[idx, 1], color=palette[g], label=g, s=40)
    ax.set_xlabel(f"PC1 ({var[0]:.0%})")
    ax.set_ylabel(f"PC2 ({var[1]:.0%})")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("PCA of normalized, imputed matrix", fontsize=10)

    ax = axs[1, 1]
    obs = final.where(~imputed_mask).to_numpy().ravel()
    imp = final.where(imputed_mask).to_numpy().ravel()
    obs, imp = obs[~np.isnan(obs)], imp[~np.isnan(imp)]
    bins = np.linspace(np.nanmin(final.to_numpy()), np.nanmax(final.to_numpy()), 60)
    ax.hist(obs, bins=bins, color="#6fa8dc", label=f"observed ({len(obs)})")
    if len(imp):
        ax.hist(imp, bins=bins, color=HIGHLIGHT, label=f"imputed ({len(imp)})")
    ax.set_xlabel("log2 intensity")
    ax.set_ylabel("values")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Observed and imputed values", fontsize=10)

    for a in axs.ravel():
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
