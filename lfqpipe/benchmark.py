"""Scoring a differential abundance table against known truth (spike-in designs)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate_spikein(results: pd.DataFrame, is_spike: pd.Series, fdr: float = 0.05,
                     min_abs_log2fc: float = 0.0) -> dict:
    """Count true and false discoveries when the spiked-in proteins are the only true changes.

    Sensitivity is computed over spiked proteins that were testable; the false discovery
    proportion is the share of called proteins that are background.
    """
    r = results.dropna(subset=["adj_p_value"])
    spike = is_spike.reindex(r.index).fillna(False).astype(bool)
    called = (r["adj_p_value"] <= fdr) & (r["log2fc"].abs() >= min_abs_log2fc)
    tp = int((called & spike).sum())
    fp = int((called & ~spike).sum())
    n_spike, n_bg = int(spike.sum()), int((~spike).sum())
    return {
        "tested": int(len(r)), "spiked_tested": n_spike, "background_tested": n_bg,
        "called": int(called.sum()), "true_positives": tp, "false_positives": fp,
        "sensitivity": tp / n_spike if n_spike else float("nan"),
        "false_discovery_proportion": fp / called.sum() if called.sum() else 0.0,
        "background_false_positive_rate": fp / n_bg if n_bg else float("nan"),
    }


def spike_log2fc_error(results: pd.DataFrame, is_spike: pd.Series, expected_log2fc: float) -> dict:
    """Bias of the estimated fold change for spiked proteins relative to the known ratio."""
    spike = is_spike.reindex(results.index).fillna(False).astype(bool)
    est = results.loc[spike, "log2fc"].dropna()
    bg = results.loc[~spike, "log2fc"].dropna()
    return {
        "expected_log2fc": expected_log2fc,
        "spike_median_log2fc": float(est.median()) if len(est) else float("nan"),
        "background_median_log2fc": float(bg.median()) if len(bg) else float("nan"),
    }
