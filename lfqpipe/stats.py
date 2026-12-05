"""Two-group differential abundance with moderated or Welch t-statistics and BH FDR."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import special, stats


def benjamini_hochberg(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaNs are ignored and stay NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def _trigamma_inverse(x: float) -> float:
    """Solve trigamma(y) = x for y by Newton's method on 1/sqrt(trigamma) (as in limma)."""
    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if -dif / y < 1e-8:
            break
    return float(y)


def moderate_variances(s2: np.ndarray, df: np.ndarray):
    """Empirical Bayes moderation of per-protein variances (Smyth 2004; limma's squeezeVar).

    Fits a scaled inverse chi-square prior (s0^2, d0) to the observed variances by the method
    of moments on the log scale and returns (posterior variances, prior variance, prior df).
    """
    s2 = np.asarray(s2, dtype=float)
    df = np.asarray(df, dtype=float)
    ok = np.isfinite(s2) & (df > 0)
    if ok.sum() < 3:
        return s2.copy(), np.nan, 0.0
    s2c = np.maximum(s2[ok], 1e-12 * max(np.median(s2[ok]), 1e-12))
    d = df[ok]
    z = np.log(s2c)
    e = z - special.digamma(d / 2) + np.log(d / 2)
    emean = e.mean()
    evar = e.var(ddof=1) - np.mean(special.polygamma(1, d / 2))
    if evar > 0:
        d0 = 2 * _trigamma_inverse(evar)
        s02 = float(np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2)))
    else:
        d0, s02 = np.inf, float(np.exp(emean))
    post = np.full(s2.shape, np.nan)
    if np.isinf(d0):
        post[ok] = s02
    else:
        post[ok] = (d0 * s02 + d * s2[ok]) / (d0 + d)
    return post, s02, d0


def differential_abundance(log_mat: pd.DataFrame, design: pd.DataFrame, treatment: str, control: str,
                           method: str = "moderated", min_per_group: int = 2,
                           mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compare two groups of samples protein by protein.

    log2FC is mean(treatment) - mean(control). `method` is "moderated" (empirical Bayes,
    pooled variance), "welch" or "student". If `mask` (True = imputed) is given, imputed
    cells are excluded from the test and a protein needs `min_per_group` real values in each
    group; otherwise every non-NaN value is used.
    """
    groups = design.groupby("group")["sample"].apply(list)
    for g in (treatment, control):
        if g not in groups.index:
            raise ValueError(f"group {g!r} not in design; groups are {list(groups.index)}")
    data = log_mat.where(~mask) if mask is not None else log_mat
    a = data[groups[control]].to_numpy(dtype=float)
    b = data[groups[treatment]].to_numpy(dtype=float)
    na, nb = (~np.isnan(a)).sum(1), (~np.isnan(b)).sum(1)
    testable = (na >= min_per_group) & (nb >= min_per_group)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN or single-value rows are handled by `testable`
        ma, mb = np.nanmean(a, 1), np.nanmean(b, 1)
        va, vb = np.nanvar(a, 1, ddof=1), np.nanvar(b, 1, ddof=1)
    diff = mb - ma
    if method == "welch":
        se2 = va / na + vb / nb
        t = diff / np.sqrt(se2)
        dfree = se2**2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        prior = {}
    elif method in ("student", "moderated"):
        with np.errstate(invalid="ignore", divide="ignore"):
            dres = (na - 1) + (nb - 1)
            s2 = ((na - 1) * va + (nb - 1) * vb) / dres
            unscaled = 1.0 / na + 1.0 / nb
        prior = {}
        if method == "moderated":
            s2m, s02, d0 = moderate_variances(np.where(testable, s2, np.nan), np.where(testable, dres, 0))
            prior = {"prior_variance": s02, "prior_df": d0}
            s2_use, dfree = s2m, dres + d0
        else:
            s2_use, dfree = s2, dres.astype(float)
        t = diff / np.sqrt(s2_use * unscaled)
    else:
        raise ValueError("method must be 'moderated', 'welch' or 'student'")
    t = np.where(testable, t, np.nan)
    with np.errstate(invalid="ignore"):
        p = 2 * stats.t.sf(np.abs(t), dfree)
    p = np.where(testable, p, np.nan)
    res = pd.DataFrame({
        "log2fc": np.where(testable, diff, np.nan), "mean_control": ma, "mean_treatment": mb,
        "n_control": na, "n_treatment": nb, "t": t, "p_value": p,
        "adj_p_value": benjamini_hochberg(p),
    }, index=log_mat.index)
    res.attrs.update({"method": method, "treatment": treatment, "control": control, **prior})
    return res
