"""Checks on the real PXD001819 data (yeast background with UPS1 spike-in).

Skipped unless the example file is present (`lfqpipe fetch-example`); CI fetches it.
"""
from pathlib import Path

import pytest

from lfqpipe import read_protein_groups, run_pipeline
from lfqpipe.pipeline import SPIKEIN_PATTERN

DATA = Path("data/PXD001819_proteinGroups.txt.gz")
pytestmark = pytest.mark.realdata


@pytest.fixture(scope="module")
def raw():
    if not DATA.exists():
        pytest.skip("example data not downloaded")
    return read_protein_groups(DATA)


def test_filter_counts_on_the_real_file(raw):
    out = run_pipeline(raw, "50000amol", "5000amol", make_plots=False)
    rep = out["filter_report"]
    assert rep["input"] == 1115
    assert (rep["removed_reverse"], rep["removed_contaminant"], rep["removed_only_identified_by_site"]) == (11, 10, 20)
    assert rep["kept"] == 1074


def test_large_spike_change_is_detected_with_background_mostly_quiet(raw):
    out = run_pipeline(raw, "50000amol", "5000amol", spikein_pattern=SPIKEIN_PATTERN, min_abs_log2fc=1,
                       make_plots=False)
    s = out["spikein"]
    assert s["spiked_tested"] >= 44
    assert s["sensitivity"] >= 0.9
    assert s["background_false_positive_rate"] < 0.03


def test_welch_is_more_conservative_than_moderated(raw):
    kw = dict(spikein_pattern=SPIKEIN_PATTERN, min_abs_log2fc=1, make_plots=False)
    mod = run_pipeline(raw, "50000amol", "5000amol", method="moderated", **kw)["spikein"]
    wel = run_pipeline(raw, "50000amol", "5000amol", method="welch", **kw)["spikein"]
    assert wel["false_positives"] < mod["false_positives"]
    assert wel["true_positives"] < mod["true_positives"]


def test_median_ratio_normalization_keeps_background_centered(raw):
    res = run_pipeline(raw, "50000amol", "5000amol", make_plots=False)["results"]
    assert abs(res["log2fc"].median()) < 0.1
