import json

import numpy as np
import pandas as pd
import pytest

from lfqpipe import run_pipeline
from lfqpipe.cli import main
from tests.conftest import make_protein_groups


def _score(res, truth, fdr=0.05):
    called = set(res.index[res["adj_p_value"] <= fdr])
    tp = len(called & truth)
    return tp, len(called - truth), len(called)


def test_pipeline_finds_the_true_changes_and_controls_false_discoveries(synthetic):
    raw, truth = synthetic
    out = run_pipeline(raw, "trt", "ctrl", make_plots=False)
    res = out["results"]
    tp, fp, n_called = _score(res, truth)
    assert tp >= 0.8 * len(truth)
    assert fp <= 0.1 * n_called + 1
    assert out["filter_report"]["removed_reverse"] == 3
    assert out["filter_report"]["removed_contaminant"] == 2
    assert not res.index.isin(["P100000", "P100001", "P100002"]).any()


def test_estimated_effect_is_close_to_truth(synthetic):
    raw, truth = synthetic
    res = run_pipeline(raw, "trt", "ctrl", make_plots=False, imputation="none")["results"]
    est = res.loc[res.index.isin(truth), "log2fc"].median()
    assert est == pytest.approx(2.0, abs=0.25)
    assert abs(res.loc[~res.index.isin(truth), "log2fc"].median()) < 0.1


def test_results_are_reproducible_given_seed(synthetic):
    raw, _ = synthetic
    a = run_pipeline(raw, "trt", "ctrl", make_plots=False, seed=3)["results"]
    b = run_pipeline(raw, "trt", "ctrl", make_plots=False, seed=3)["results"]
    c = run_pipeline(raw, "trt", "ctrl", make_plots=False, seed=4)["results"]
    pd.testing.assert_frame_equal(a, b)
    assert not a["p_value"].equals(c["p_value"])


def test_missing_values_are_not_silently_dropped(synthetic):
    raw, _ = synthetic
    out = run_pipeline(raw, "trt", "ctrl", make_plots=False)
    assert out["filter_report"]["missing_fraction"] > 0
    assert out["results"]["n_imputed"].sum() > 0
    none = run_pipeline(raw, "trt", "ctrl", make_plots=False, imputation="none")["results"]
    assert (none["n_imputed"] == 0).all()


def test_sample_with_a_loading_shift_does_not_create_false_hits():
    raw, truth = make_protein_groups(seed=9, n=500, n_true=0)
    raw["LFQ intensity trt_1"] = raw["LFQ intensity trt_1"] * 2**0.8
    shifted = run_pipeline(raw, "trt", "ctrl", make_plots=False)["results"]
    unnorm = run_pipeline(raw, "trt", "ctrl", make_plots=False, normalization="none")["results"]
    assert (shifted["adj_p_value"] <= 0.05).sum() < (unnorm["adj_p_value"] <= 0.05).sum()
    assert (shifted["adj_p_value"] <= 0.05).sum() <= 5


def test_spikein_evaluation_is_reported(synthetic):
    raw, truth = synthetic
    raw = raw.copy()
    raw["Fasta headers"] = [("spike|" if i in truth else "bg|") + i for i in raw["Protein IDs"]]
    out = run_pipeline(raw, "trt", "ctrl", make_plots=False, spikein_pattern=r"^spike\|")
    assert out["spikein"]["spiked_tested"] > 20 and out["spikein"]["sensitivity"] > 0.7


def test_bad_inputs(synthetic):
    raw, _ = synthetic
    with pytest.raises(ValueError, match="both"):
        run_pipeline(raw, "trt", "nope", make_plots=False)
    with pytest.raises(ValueError):
        run_pipeline(raw, "trt", "ctrl", make_plots=False, normalization="magic")
    with pytest.raises(ValueError):
        run_pipeline(raw, "trt", "ctrl", make_plots=False, imputation="magic")
    bad = pd.DataFrame({"sample": ["trt_1", "ctrl_1", "ctrl_9"], "group": ["trt", "ctrl", "ctrl"]})
    with pytest.raises(ValueError, match="not in the intensity table"):
        run_pipeline(raw, "trt", "ctrl", design=bad, make_plots=False)


def test_duplicate_protein_ids_get_unique_index():
    raw, _ = make_protein_groups(seed=2, n=60, n_true=5, with_flags=False)
    raw.loc[10, "Majority protein IDs"] = raw.loc[11, "Majority protein IDs"]
    res = run_pipeline(raw, "trt", "ctrl", make_plots=False)["results"]
    assert res.index.is_unique


def test_outputs_written(tmp_path, synthetic):
    raw, _ = synthetic
    run_pipeline(raw, "trt", "ctrl", outdir=tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert {"differential_trt_vs_ctrl.tsv", "log2_matrix_trt_vs_ctrl.tsv", "summary_trt_vs_ctrl.json",
            "volcano_trt_vs_ctrl.png", "qc_trt_vs_ctrl.png"} <= names
    summary = json.loads((tmp_path / "summary_trt_vs_ctrl.json").read_text())
    assert summary["filter_report"]["input"] == len(raw)
    table = pd.read_csv(tmp_path / "differential_trt_vs_ctrl.tsv", sep="\t", index_col=0)
    assert table["p_value"].is_monotonic_increasing and table["adj_p_value"].between(0, 1).all()
    assert (tmp_path / "volcano_trt_vs_ctrl.png").stat().st_size > 5000


def test_cli_run_on_a_file(tmp_path, synthetic, capsys):
    raw, _ = synthetic
    f = tmp_path / "proteinGroups.txt"
    raw.to_csv(f, sep="\t", index=False)
    design = tmp_path / "design.csv"
    design.write_text("sample,group\n" + "\n".join(f"{c[len('LFQ intensity '):]},{c.split(' ')[-1].split('_')[0]}"
                                                  for c in raw.columns if c.startswith("LFQ")))
    rc = main(["run", str(f), "--treatment", "trt", "--control", "ctrl", "--out", str(tmp_path / "o"),
               "--design", str(design), "--min-log2fc", "1"])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["significant_count"] > 10
    assert (tmp_path / "o" / "differential_trt_vs_ctrl.tsv").exists()
