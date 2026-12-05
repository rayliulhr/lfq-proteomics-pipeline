import numpy as np
import pandas as pd
import pytest

from lfqpipe import filter_annotations, filter_valid_values, infer_design, read_design, split_table
from tests.conftest import make_protein_groups


def test_split_table_turns_zero_into_nan_and_strips_prefix(synthetic):
    raw, _ = synthetic
    ann, mat = split_table(raw)
    assert list(mat.columns)[:2] == ["ctrl_1", "ctrl_2"]
    assert mat.isna().to_numpy().sum() == (raw.filter(like="LFQ intensity") == 0).to_numpy().sum()
    assert np.nanmin(mat.to_numpy()) > 0


def test_split_table_flags_are_booleans(synthetic):
    raw, _ = synthetic
    ann, _ = split_table(raw)
    assert ann["reverse"].sum() == 3 and ann["contaminant"].sum() == 2 and ann["only_by_site"].sum() == 1
    assert ann["reverse"].dtype == bool


def test_split_table_requires_lfq_columns():
    with pytest.raises(ValueError, match="LFQ"):
        split_table(pd.DataFrame({"Protein IDs": ["a"], "Intensity x_1": [1.0]}))


def test_protein_id_is_first_majority_id():
    raw = pd.DataFrame({"Protein IDs": ["A;B"], "Majority protein IDs": ["B;A"], "LFQ intensity s_1": [5.0]})
    ann, _ = split_table(raw)
    assert ann["protein_id"].tolist() == ["B"]


def test_infer_design():
    d = infer_design(["50amol_1", "50amol_2", "WT-3", "KO 1"])
    assert d["group"].tolist() == ["50amol", "50amol", "WT", "KO"]
    assert d["replicate"].tolist() == [1, 2, 3, 1]


def test_infer_design_rejects_unparseable_names():
    with pytest.raises(ValueError, match="design file"):
        infer_design(["sampleA"])


def test_read_design_checks_columns(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("sample,condition\na,x\n")
    with pytest.raises(ValueError, match="group"):
        read_design(p)
    p.write_text("sample,group\na,x\nb,y\n")
    assert read_design(p)["group"].tolist() == ["x", "y"]


def test_filter_annotations_counts_each_protein_once(synthetic):
    ann, _ = split_table(synthetic[0])
    ann.loc[0, "contaminant"] = True  # protein 0 is already reverse: counted under reverse only
    keep, rep = filter_annotations(ann)
    assert rep["removed_reverse"] == 3 and rep["removed_contaminant"] == 2
    assert rep["removed_only_identified_by_site"] == 1
    assert rep["kept"] == len(ann) - 6 == keep.sum()


def test_filter_annotations_can_keep_contaminants(synthetic):
    ann, _ = split_table(synthetic[0])
    keep, rep = filter_annotations(ann, remove_contaminants=False)
    assert "removed_contaminant" not in rep and keep.sum() == len(ann) - 4


def test_min_unique_peptides(synthetic):
    ann, _ = split_table(synthetic[0])
    keep, rep = filter_annotations(ann, min_unique_peptides=3)
    flagged = ann["reverse"] | ann["contaminant"] | ann["only_by_site"]
    expected = (~flagged & (ann["unique_peptides"] >= 3))
    assert keep.equals(expected)
    assert rep["removed_too_few_unique_peptides"] == int((~flagged & (ann["unique_peptides"] < 3)).sum())


def test_valid_value_filter_any_and_all():
    mat = pd.DataFrame({"a_1": [1, np.nan, 1, np.nan], "a_2": [1, np.nan, 1, np.nan],
                        "b_1": [1, 1, np.nan, np.nan], "b_2": [1, 1, np.nan, np.nan]}, dtype=float)
    design = infer_design(mat.columns)
    assert filter_valid_values(mat, design, 2, "any").tolist() == [True, True, True, False]
    assert filter_valid_values(mat, design, 2, "all").tolist() == [True, False, False, False]
    with pytest.raises(ValueError):
        filter_valid_values(mat, design, 2, "some")
