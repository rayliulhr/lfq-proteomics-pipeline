"""End-to-end pipeline: proteinGroups.txt to a differential abundance table and figures."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import plots
from .benchmark import evaluate_spikein, spike_log2fc_error
from .filtering import filter_annotations, filter_valid_values
from .impute import impute_downshift
from .io import infer_design, read_design, read_protein_groups, split_table
from .normalize import log2_transform, median_center, quantile_normalize
from .stats import differential_abundance

SPIKEIN_PATTERN = r"generic_ups\|"


def _unique_index(ann: pd.DataFrame) -> pd.Index:
    ids = ann["protein_id"].astype(str)
    dup = ids.groupby(ids).cumcount()
    return pd.Index(ids.where(dup == 0, ids + "_" + dup.astype(str)))


def run_pipeline(proteingroups, treatment: str, control: str, outdir=None, design=None,
                 normalization: str = "median", imputation: str = "downshift",
                 method: str = "moderated", min_valid: int = 2, valid_mode: str = "any",
                 min_unique_peptides: int = 1, fdr: float = 0.05, min_abs_log2fc: float = 0.0,
                 seed: int = 0, spikein_pattern: str | None = None, make_plots: bool = True) -> dict:
    """Run the whole analysis for one two-group comparison.

    proteingroups: path to proteinGroups.txt, or an already loaded DataFrame.
    design: None (infer groups from sample names), a path, or a DataFrame with sample/group.
    Returns a dict with the results table, the filtering report and (if requested) a
    spike-in evaluation. If outdir is given, tables, a JSON summary and figures are written there.
    """
    raw = proteingroups if isinstance(proteingroups, pd.DataFrame) else read_protein_groups(proteingroups)
    ann, mat = split_table(raw)
    if design is None:
        design = infer_design(mat.columns)
    elif not isinstance(design, pd.DataFrame):
        design = read_design(design)
    design = design[design["group"].isin([treatment, control])].reset_index(drop=True)
    if design["group"].nunique() != 2:
        raise ValueError(f"design must contain both {treatment!r} and {control!r}")
    absent = set(design["sample"]) - set(mat.columns)
    if absent:
        raise ValueError(f"design samples not in the intensity table: {sorted(absent)}")
    mat = mat[list(design["sample"])]
    ann.index = mat.index = _unique_index(ann)

    keep, report = filter_annotations(ann, min_unique_peptides=min_unique_peptides)
    ann, mat = ann[keep], mat[keep]
    valid = filter_valid_values(mat, design, min_valid=min_valid, mode=valid_mode)
    report["removed_too_few_valid_values"] = int((~valid).sum())
    ann, mat = ann[valid], mat[valid]
    report["quantified_proteins"] = int(len(mat))
    report["missing_fraction"] = float(mat.isna().to_numpy().mean())

    raw_log = log2_transform(mat)
    if normalization == "median":
        norm = median_center(raw_log)
    elif normalization == "quantile":
        norm = quantile_normalize(raw_log)
    elif normalization == "none":
        norm = raw_log
    else:
        raise ValueError("normalization must be 'median', 'quantile' or 'none'")

    if imputation == "downshift":
        final, imputed = impute_downshift(norm, seed=seed)
        res = differential_abundance(final, design, treatment, control, method=method, min_per_group=min_valid)
    elif imputation == "none":
        final, imputed = norm, pd.DataFrame(False, index=norm.index, columns=norm.columns)
        res = differential_abundance(norm, design, treatment, control, method=method, min_per_group=min_valid)
    else:
        raise ValueError("imputation must be 'downshift' or 'none'")

    stat_attrs = dict(res.attrs)
    res = ann[["protein_id", "gene_names", "protein_names", "unique_peptides"]].join(res)
    res["n_imputed"] = imputed.sum(axis=1)
    res["significant"] = (res["adj_p_value"] <= fdr) & (res["log2fc"].abs() >= min_abs_log2fc)
    res.attrs.update(stat_attrs)

    out = {"results": res, "filter_report": report, "prior_df": res.attrs.get("prior_df"), "design": design,
           "parameters": {"normalization": normalization, "imputation": imputation, "method": method,
                          "min_valid": min_valid, "valid_mode": valid_mode, "fdr": fdr,
                          "min_abs_log2fc": min_abs_log2fc, "seed": seed}}
    spike = None
    if spikein_pattern:
        spike = ann["fasta_headers"].fillna("").str.contains(spikein_pattern, regex=True)
        out["spikein"] = evaluate_spikein(res, spike, fdr=fdr, min_abs_log2fc=min_abs_log2fc)
    out["significant_count"] = int(res["significant"].sum())

    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        stem = f"{treatment}_vs_{control}"
        res.sort_values("p_value").to_csv(outdir / f"differential_{stem}.tsv", sep="\t", float_format="%.6g")
        final.to_csv(outdir / f"log2_matrix_{stem}.tsv", sep="\t", float_format="%.5f")
        summary = {k: v for k, v in out.items() if k in ("filter_report", "parameters", "spikein", "significant_count")}
        (outdir / f"summary_{stem}.json").write_text(json.dumps(summary, indent=2))
        if make_plots:
            plots.volcano(res, outdir / f"volcano_{stem}.png", fdr=fdr, min_abs_log2fc=min_abs_log2fc, highlight=spike)
            plots.qc_figure(raw_log, norm, final, imputed, design, outdir / f"qc_{stem}.png")
    return out
