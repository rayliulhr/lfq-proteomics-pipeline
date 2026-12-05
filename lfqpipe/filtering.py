"""Protein-level filters applied before any statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def filter_annotations(ann: pd.DataFrame, remove_reverse=True, remove_contaminants=True,
                       remove_only_by_site=True, min_unique_peptides: int = 1):
    """Return (keep_mask, report). Filters are applied in a fixed order and each
    protein group is counted once, under the first filter that removes it."""
    keep = pd.Series(True, index=ann.index)
    report = {"input": int(len(ann))}
    steps = [
        ("reverse", remove_reverse, ann.get("reverse", pd.Series(False, index=ann.index))),
        ("contaminant", remove_contaminants, ann.get("contaminant", pd.Series(False, index=ann.index))),
        ("only_identified_by_site", remove_only_by_site, ann.get("only_by_site", pd.Series(False, index=ann.index))),
    ]
    for name, active, flag in steps:
        if active:
            drop = keep & flag.astype(bool)
            report[f"removed_{name}"] = int(drop.sum())
            keep &= ~drop
    if min_unique_peptides > 1 and "unique_peptides" in ann:
        drop = keep & (pd.to_numeric(ann["unique_peptides"], errors="coerce").fillna(0) < min_unique_peptides)
        report["removed_too_few_unique_peptides"] = int(drop.sum())
        keep &= ~drop
    report["kept"] = int(keep.sum())
    return keep, report


def filter_valid_values(mat: pd.DataFrame, design: pd.DataFrame, min_valid: int = 2, mode: str = "any"):
    """Keep proteins quantified in enough replicates.

    mode "any": at least `min_valid` values in at least one group (the usual choice
    when proteins can be switched on or off between conditions);
    mode "all": at least `min_valid` values in every group.
    """
    groups = design.groupby("group")["sample"].apply(list)
    counts = pd.DataFrame({g: mat[cols].notna().sum(axis=1) for g, cols in groups.items()})
    ok = counts >= min_valid
    if mode == "any":
        return ok.any(axis=1)
    if mode == "all":
        return ok.all(axis=1)
    raise ValueError("mode must be 'any' or 'all'")
