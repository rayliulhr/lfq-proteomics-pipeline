"""Command line interface: lfqpipe run | fetch-example | benchmark."""

from __future__ import annotations

import argparse
import json
import sys

from .data import fetch_example
from .pipeline import SPIKEIN_PATTERN, run_pipeline


def _add_analysis_options(p):
    p.add_argument("--design", help="CSV/TSV with columns sample,group (default: infer from sample names)")
    p.add_argument("--normalization", choices=["median", "quantile", "none"], default="median")
    p.add_argument("--imputation", choices=["downshift", "none"], default="downshift")
    p.add_argument("--method", choices=["moderated", "welch", "student"], default="moderated")
    p.add_argument("--min-valid", type=int, default=2, help="valid values needed per group (default 2)")
    p.add_argument("--fdr", type=float, default=0.05)
    p.add_argument("--min-log2fc", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lfqpipe", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="analyse one two-group comparison")
    run.add_argument("proteingroups")
    run.add_argument("--treatment", required=True)
    run.add_argument("--control", required=True)
    run.add_argument("--out", default="results")
    run.add_argument("--spikein-pattern", help="regex on Fasta headers marking known true positives")
    _add_analysis_options(run)

    fe = sub.add_parser("fetch-example", help="download the PXD001819 example proteinGroups.txt")
    fe.add_argument("--dest", default="data/PXD001819_proteinGroups.txt.gz")

    bm = sub.add_parser("benchmark", help="analyse the PXD001819 example and score it against the UPS1 truth")
    bm.add_argument("--data", default="data/PXD001819_proteinGroups.txt.gz")
    bm.add_argument("--out", default="results/benchmark")
    bm.add_argument("--treatment", default="50000amol")
    bm.add_argument("--control", default="50amol")
    _add_analysis_options(bm)

    a = ap.parse_args(argv)
    if a.cmd == "fetch-example":
        print(fetch_example(a.dest))
        return 0
    if a.cmd == "benchmark":
        path = fetch_example(a.data)
        res = run_pipeline(path, a.treatment, a.control, outdir=a.out, design=a.design,
                           normalization=a.normalization, imputation=a.imputation, method=a.method,
                           min_valid=a.min_valid, fdr=a.fdr, min_abs_log2fc=a.min_log2fc, seed=a.seed,
                           spikein_pattern=SPIKEIN_PATTERN)
    else:
        res = run_pipeline(a.proteingroups, a.treatment, a.control, outdir=a.out, design=a.design,
                           normalization=a.normalization, imputation=a.imputation, method=a.method,
                           min_valid=a.min_valid, fdr=a.fdr, min_abs_log2fc=a.min_log2fc, seed=a.seed,
                           spikein_pattern=a.spikein_pattern)
    print(json.dumps({k: res[k] for k in ("filter_report", "significant_count", "spikein") if k in res}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
