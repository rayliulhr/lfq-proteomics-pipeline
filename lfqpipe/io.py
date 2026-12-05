"""Reading MaxQuant proteinGroups.txt and describing the experimental design."""

from __future__ import annotations

import re

import pandas as pd

LFQ_PREFIX = "LFQ intensity "

ANNOTATION_COLUMNS = {
    "Protein IDs": "protein_ids",
    "Majority protein IDs": "majority_protein_ids",
    "Protein names": "protein_names",
    "Gene names": "gene_names",
    "Fasta headers": "fasta_headers",
    "Number of proteins": "n_proteins",
    "Unique peptides": "unique_peptides",
    "Razor + unique peptides": "razor_unique_peptides",
    "Q-value": "q_value",
    "Score": "score",
    "Reverse": "reverse",
    "Potential contaminant": "contaminant",
    "Only identified by site": "only_by_site",
}


def read_protein_groups(path) -> pd.DataFrame:
    """Read a MaxQuant proteinGroups.txt (plain or .gz) as a table of strings and numbers."""
    return pd.read_csv(path, sep="\t", low_memory=False)


def _flag(series: pd.Series) -> pd.Series:
    """MaxQuant marks a flag with '+' and leaves it empty otherwise."""
    return series.fillna("").astype(str).str.strip().eq("+")


def split_table(raw: pd.DataFrame, prefix: str = LFQ_PREFIX):
    """Split a proteinGroups table into annotations and an intensity matrix.

    Returns (annotations, intensities). Intensities are linear scale, one column per
    sample (the prefix is removed), and MaxQuant's 0 for "not quantified" becomes NaN.
    """
    sample_cols = [c for c in raw.columns if c.startswith(prefix)]
    if not sample_cols:
        raise ValueError(f"no columns start with {prefix!r}; is this a proteinGroups.txt with LFQ enabled?")
    ann = pd.DataFrame(index=raw.index)
    for src, dst in ANNOTATION_COLUMNS.items():
        if src in raw.columns:
            ann[dst] = raw[src]
    for flag in ("reverse", "contaminant", "only_by_site"):
        ann[flag] = _flag(ann[flag]) if flag in ann else False
    ann["protein_id"] = raw["Majority protein IDs"].fillna(raw.get("Protein IDs")).astype(str).str.split(";").str[0]
    mat = raw[sample_cols].apply(pd.to_numeric, errors="coerce")
    mat.columns = [c[len(prefix):] for c in sample_cols]
    mat = mat.mask(mat <= 0)
    return ann, mat


_SAMPLE = re.compile(r"^(?P<group>.*?)[_\-. ]?(?P<rep>\d+)$")


def infer_design(sample_names) -> pd.DataFrame:
    """Guess groups from sample names like '50amol_1' (group '50amol', replicate 1)."""
    rows = []
    for name in sample_names:
        m = _SAMPLE.match(name)
        if not m or not m.group("group"):
            raise ValueError(f"cannot infer a group from sample name {name!r}; supply a design file")
        rows.append({"sample": name, "group": m.group("group"), "replicate": int(m.group("rep"))})
    return pd.DataFrame(rows)


def read_design(path) -> pd.DataFrame:
    """Read a design CSV/TSV with columns 'sample' and 'group'."""
    d = pd.read_csv(path, sep=None, engine="python")
    missing = {"sample", "group"} - set(d.columns)
    if missing:
        raise ValueError(f"design file lacks column(s): {sorted(missing)}")
    return d
