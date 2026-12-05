"""Log transformation and between-sample normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd


def log2_transform(mat: pd.DataFrame) -> pd.DataFrame:
    """log2 of linear intensities; non-positive values become NaN."""
    return np.log2(mat.where(mat > 0))


def median_center(log_mat: pd.DataFrame) -> pd.DataFrame:
    """Shift each sample by the median of its log-ratios to a per-protein reference.

    The reference for each protein is its median across samples, so only proteins seen in the
    sample contribute to its shift. This matters with missing values: centering raw column
    medians would let a sample that happens to miss many low-abundance proteins look brighter
    than it is. Shifts are centred to mean zero, so the overall intensity level is kept.
    Assumes most proteins do not change between samples.
    """
    ref = log_mat.median(axis=1, skipna=True)
    shift = log_mat.sub(ref, axis=0).median(axis=0, skipna=True)
    return log_mat - (shift - shift.mean())


def quantile_normalize(log_mat: pd.DataFrame) -> pd.DataFrame:
    """Quantile normalization that tolerates missing values.

    Each column's observed values are mapped to the mean quantile profile; columns with
    fewer observed values use the profile interpolated to their length.
    """
    cols = log_mat.columns
    sorted_vals = {c: np.sort(log_mat[c].dropna().to_numpy()) for c in cols}
    n_max = max(len(v) for v in sorted_vals.values())
    grid = np.linspace(0, 1, n_max)
    profile = np.mean(
        [np.interp(grid, np.linspace(0, 1, len(v)), v) for v in sorted_vals.values()], axis=0)
    out = log_mat.copy()
    for c in cols:
        obs = log_mat[c].notna().to_numpy()
        n = obs.sum()
        if n == 0:
            continue
        ranks = log_mat.loc[obs, c].rank(method="first").to_numpy() - 1
        pos = ranks / max(n - 1, 1)
        out.loc[obs, c] = np.interp(pos, grid, profile)
    return out
