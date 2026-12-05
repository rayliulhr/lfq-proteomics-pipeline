import numpy as np
import pandas as pd
import pytest

from lfqpipe import impute_downshift, log2_transform, median_center, quantile_normalize


def test_log2_transform_masks_non_positive():
    out = log2_transform(pd.DataFrame({"s": [8.0, 0.0, np.nan, -1.0]}))
    assert out["s"].iloc[0] == 3 and out["s"].iloc[1:].isna().all()


def _matrix_with_loading_shift(seed=0, n=600):
    rng = np.random.default_rng(seed)
    base = rng.normal(24, 2, n)
    shifts = np.array([0.0, 0.0, 0.5, -0.4])
    m = pd.DataFrame({f"s{i}": base + s + rng.normal(0, 0.1, n) for i, s in enumerate(shifts)})
    return m, shifts


def test_median_center_removes_loading_differences():
    m, shifts = _matrix_with_loading_shift()
    out = median_center(m)
    # truth: s2 sits 0.5 above s0 before centering; after centering the paired difference is gone
    assert abs((out["s2"] - out["s0"]).median()) < 0.03
    assert abs((out["s3"] - out["s0"]).median()) < 0.03
    assert np.isclose(out.mean().mean(), m.mean().mean(), atol=0.1)  # overall level preserved


def test_median_center_is_not_fooled_by_missing_dim_proteins():
    """A sample that lost its dimmest proteins has a higher raw median but the same loading."""
    m, _ = _matrix_with_loading_shift()
    m["s0"] = m["s0"].mask(m["s0"] < m["s0"].quantile(0.35))
    naive = m - m.median() + m.median().mean()
    robust = median_center(m)
    # truth: s1 and s0 have identical loading, so after centering their paired differences vanish
    d_naive = (naive["s0"] - naive["s1"]).median()
    d_robust = (robust["s0"] - robust["s1"]).median()
    assert abs(d_robust) < 0.03 < abs(d_naive)


def test_quantile_normalize_equalizes_distributions_and_keeps_missing():
    m, _ = _matrix_with_loading_shift()
    m.iloc[:20, 1] = np.nan
    q = quantile_normalize(m)
    assert q.isna().equals(m.isna())
    qs = [q[c].dropna().quantile([0.1, 0.5, 0.9]).to_numpy() for c in q]
    assert np.ptp(np.array(qs), axis=0).max() < 0.05
    # ranks inside a column are preserved
    assert q["s2"].rank().equals(m["s2"].rank())


def test_impute_fills_only_missing_cells_deterministically():
    rng = np.random.default_rng(3)
    m = pd.DataFrame(rng.normal(24, 2, (300, 4)), columns=list("abcd"))
    m = m.mask(rng.random(m.shape) < 0.1)
    out, mask = impute_downshift(m, seed=7)
    assert not out.isna().any().any()
    assert (out.where(~mask) .fillna(-1) == m.fillna(-1)).all().all()
    assert mask.equals(m.isna())
    out2, _ = impute_downshift(m, seed=7)
    out3, _ = impute_downshift(m, seed=8)
    assert out.equals(out2) and not out.equals(out3)


def test_impute_draws_from_a_shifted_narrow_distribution():
    rng = np.random.default_rng(4)
    m = pd.DataFrame({"a": rng.normal(24, 2, 5000)})
    m.loc[:1999, "a"] = np.nan
    out, mask = impute_downshift(m, width=0.3, shift=1.8, seed=1)
    obs = m["a"].dropna()
    imp = out.loc[mask["a"], "a"]
    assert imp.mean() == pytest.approx(obs.mean() - 1.8 * obs.std(), abs=0.05)
    assert imp.std() == pytest.approx(0.3 * obs.std(), rel=0.1)


def test_impute_needs_observed_values():
    with pytest.raises(ValueError):
        impute_downshift(pd.DataFrame({"a": [1.0, np.nan, np.nan]}))
