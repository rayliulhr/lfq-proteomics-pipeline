"""Imputation of missing log2 intensities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def impute_downshift(log_mat: pd.DataFrame, width: float = 0.3, shift: float = 1.8, seed: int = 0):
    """Replace missing values with draws from a down-shifted normal distribution.

    This is the approach popularised by Perseus. Low-abundance proteins tend to be missing
    because they fall below the detection limit (missing not at random), so values are drawn
    from a normal with mean = (sample mean - shift * sample SD) and SD = width * sample SD,
    separately for each sample. Returns (imputed matrix, boolean mask of imputed cells).
    """
    rng = np.random.default_rng(seed)
    mask = log_mat.isna()
    out = log_mat.copy()
    for c in log_mat.columns:
        obs = log_mat[c].dropna()
        if len(obs) < 2:
            raise ValueError(f"sample {c!r} has fewer than 2 quantified proteins")
        mu, sd = obs.mean(), obs.std(ddof=1)
        n_missing = int(mask[c].sum())
        if n_missing:
            out.loc[mask[c], c] = rng.normal(mu - shift * sd, width * sd, size=n_missing)
    return out, mask
