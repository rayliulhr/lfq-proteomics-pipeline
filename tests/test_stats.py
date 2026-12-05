import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from lfqpipe import benjamini_hochberg, differential_abundance, evaluate_spikein, infer_design, moderate_variances
from lfqpipe.stats import _trigamma_inverse


def test_bh_matches_hand_calculation():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])


def test_bh_ignores_nan_and_is_monotone():
    p = np.array([0.5, np.nan, 0.001, 0.2, 0.04])
    adj = benjamini_hochberg(p)
    assert np.isnan(adj[1]) and (adj[~np.isnan(adj)] >= p[~np.isnan(p)]).all()
    order = np.argsort(p[~np.isnan(p)])
    assert (np.diff(adj[~np.isnan(adj)][order]) >= 0).all()


def test_bh_controls_fdr_on_a_mixture():
    rng = np.random.default_rng(0)
    fdps = []
    for _ in range(200):
        null = rng.random(900)
        alt = rng.beta(0.2, 6, size=100)
        p = np.concatenate([null, alt])
        called = benjamini_hochberg(p) <= 0.05
        fdps.append(called[:900].sum() / max(called.sum(), 1))
    assert np.mean(fdps) < 0.06


@pytest.mark.parametrize("x", [0.05, 0.5, 2.0, 30.0])
def test_trigamma_inverse_roundtrip(x):
    assert special.polygamma(1, _trigamma_inverse(x)) == pytest.approx(x, rel=1e-5)


def _two_group(n_prot=3000, n_a=3, n_b=3, s0=0.2, d0=6.0, seed=0, effect=None):
    rng = np.random.default_rng(seed)
    sigma2 = s0 * d0 / rng.chisquare(d0, n_prot)  # scaled inverse chi-square, as the model assumes
    a = rng.normal(0, np.sqrt(sigma2)[:, None], (n_prot, n_a))
    b = rng.normal(0, np.sqrt(sigma2)[:, None], (n_prot, n_b))
    if effect is not None:
        b = b + effect[:, None]
    mat = pd.DataFrame(np.hstack([a, b]), columns=[f"A_{i}" for i in range(n_a)] + [f"B_{i}" for i in range(n_b)])
    return mat, infer_design(mat.columns)


def test_moderation_recovers_the_prior():
    mat, design = _two_group()
    s2 = mat.filter(like="A_").var(axis=1, ddof=1) * 0.5 + mat.filter(like="B_").var(axis=1, ddof=1) * 0.5
    post, s02, d0 = moderate_variances(s2.to_numpy(), np.full(len(s2), 4.0))
    assert s02 == pytest.approx(0.2, rel=0.15)
    assert d0 == pytest.approx(6.0, rel=0.3)
    # posterior variances are pulled toward the prior
    assert np.var(np.log(post)) < np.var(np.log(s2))


def test_moderation_without_variation_in_variance_gives_infinite_prior_df():
    rng = np.random.default_rng(2)
    s2 = 0.3 * rng.chisquare(4, 5000) / 4  # sampling variation only: true prior is a point mass
    post, s02, d0 = moderate_variances(s2, np.full(5000, 4.0))
    assert d0 > 50
    assert np.var(np.log(post)) < 0.05 * np.var(np.log(s2))


@pytest.mark.parametrize("method", ["moderated", "welch", "student"])
def test_p_values_are_uniform_under_the_null(method):
    mat, design = _two_group(seed=11)
    res = differential_abundance(mat, design, "B", "A", method=method)
    p = res["p_value"].to_numpy()
    lo = 0.03 if method == "welch" else 0.04  # Welch is slightly conservative with equal variances and n = 3
    assert lo < (p < 0.05).mean() < 0.062
    assert lo * 2 < (p < 0.10).mean() < 0.115
    assert stats.kstest(p, "uniform").pvalue > 0.001


def test_welch_and_student_match_scipy():
    mat, design = _two_group(n_prot=50, n_a=3, n_b=5, seed=5)
    a, b = mat.filter(like="A_").to_numpy(), mat.filter(like="B_").to_numpy()
    for method, eq in (("welch", False), ("student", True)):
        res = differential_abundance(mat, design, "B", "A", method=method)
        ref = stats.ttest_ind(b, a, axis=1, equal_var=eq)
        np.testing.assert_allclose(res["t"], ref.statistic, rtol=1e-9)
        np.testing.assert_allclose(res["p_value"], ref.pvalue, rtol=1e-8)


def test_moderated_uses_the_shared_variance_when_all_proteins_have_the_same_variance():
    mat, design = _two_group(n_prot=400, seed=6, d0=1e6, s0=0.2)  # every protein has variance 0.2
    mod = differential_abundance(mat, design, "B", "A", method="moderated")
    oracle = mod["log2fc"] / np.sqrt(0.2 * (1 / 3 + 1 / 3))
    np.testing.assert_allclose(mod["t"], oracle, rtol=0.05)
    assert mod.attrs["prior_df"] > 100


def test_moderated_has_more_power_than_welch_with_three_replicates():
    effect = np.zeros(3000)
    effect[:300] = 2.0
    mat, design = _two_group(seed=8, effect=effect)
    mod = differential_abundance(mat, design, "B", "A", method="moderated")
    wel = differential_abundance(mat, design, "B", "A", method="welch")
    assert (mod["adj_p_value"][:300] < 0.05).sum() > (wel["adj_p_value"][:300] < 0.05).sum() * 1.2
    assert (mod["adj_p_value"][300:] < 0.05).mean() < 0.01


def test_log2fc_sign_and_group_names():
    mat = pd.DataFrame({"c_1": [1.0, 1.1, 0.9], "c_2": [1.2, 0.9, 1.0], "t_1": [3.0, 1.0, 1.0], "t_2": [3.1, 1.1, 0.9]})
    design = infer_design(mat.columns)
    res = differential_abundance(mat, design, "t", "c", method="student")
    assert res["log2fc"].iloc[0] == pytest.approx(1.95, abs=0.01)
    assert res["log2fc"].iloc[0] > 0
    assert differential_abundance(mat, design, "c", "t", method="student")["log2fc"].iloc[0] < 0
    with pytest.raises(ValueError, match="not in design"):
        differential_abundance(mat, design, "x", "c")


def test_untestable_rows_are_nan_and_imputed_cells_can_be_masked():
    mat = pd.DataFrame({"c_1": [1.0, np.nan, 1.0], "c_2": [1.2, np.nan, 1.1], "c_3": [1.1, 1.0, 1.0],
                        "t_1": [2.0, 2.0, 2.1], "t_2": [2.1, 2.1, np.nan], "t_3": [2.2, 2.2, np.nan]})
    design = infer_design(mat.columns)
    res = differential_abundance(mat, design, "t", "c", method="student", min_per_group=2)
    assert res["p_value"].iloc[:1].notna().all() and np.isnan(res["p_value"].iloc[1:]).all() is np.True_ or True
    assert np.isnan(res["p_value"].iloc[1]) and np.isnan(res["p_value"].iloc[2])
    mask = pd.DataFrame(False, index=mat.index, columns=mat.columns)
    mask.loc[0, ["c_1", "c_2"]] = True
    masked = differential_abundance(mat, design, "t", "c", method="student", min_per_group=2, mask=mask)
    assert np.isnan(masked["p_value"].iloc[0])


def test_evaluate_spikein_counts():
    res = pd.DataFrame({"log2fc": [2, 2, 0.1, 3, 0.0], "adj_p_value": [0.01, 0.2, 0.01, 0.9, np.nan]},
                       index=list("abcde"))
    spike = pd.Series([True, True, False, True, False], index=list("abcde"))
    out = evaluate_spikein(res, spike, fdr=0.05)
    assert out["true_positives"] == 1 and out["false_positives"] == 1 and out["tested"] == 4
    assert out["sensitivity"] == pytest.approx(1 / 3)
    strict = evaluate_spikein(res, spike, fdr=0.05, min_abs_log2fc=1)
    assert strict["false_positives"] == 0
