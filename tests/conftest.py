"""Synthetic proteinGroups.txt-style data with known truth, used by the unit tests."""

import numpy as np
import pandas as pd
import pytest

N_PROTEINS = 400
N_TRUE = 40
LOG2_EFFECT = 2.0  # true changes: treatment is 4-fold higher


def make_protein_groups(seed=1, n=N_PROTEINS, n_true=N_TRUE, effect=LOG2_EFFECT, n_rep=4, noise=0.25,
                        with_flags=True):
    """Return (raw table in MaxQuant layout, set of protein ids that truly change)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(24, 2.2, size=n)  # log2 intensity of each protein
    true_idx = rng.choice(n, size=n_true, replace=False)
    delta = np.zeros(n)
    delta[true_idx] = effect
    cols = {}
    for g, shift in (("ctrl", 0.0), ("trt", 1.0)):
        for r in range(1, n_rep + 1):
            sample_shift = rng.normal(0, 0.15)  # loading differences between runs
            log2 = base + (delta if g == "trt" else 0) + sample_shift + rng.normal(0, noise, size=n)
            lin = 2.0**log2
            # detection limit: dim proteins drop out, more often at random for the dimmest
            p_miss = 1 / (1 + np.exp((log2 - 20.5) * 1.5))
            lin[rng.random(n) < p_miss] = 0.0  # MaxQuant writes 0 for missing
            cols[f"LFQ intensity {g}_{r}"] = lin
    ids = [f"P{100000 + i}" for i in range(n)]
    raw = pd.DataFrame({
        "Protein IDs": ids, "Majority protein IDs": ids,
        "Protein names": [f"Protein {i}" for i in range(n)], "Gene names": [f"G{i}" for i in range(n)],
        "Fasta headers": [f"sp|{i}|X_YEAST protein" for i in ids],
        "Unique peptides": rng.integers(1, 15, size=n),
        "Reverse": "", "Potential contaminant": "", "Only identified by site": "",
    })
    for c, v in cols.items():
        raw[c] = v
    if with_flags:
        raw.loc[[0, 1, 2], "Reverse"] = "+"
        raw.loc[[3, 4], "Potential contaminant"] = "+"
        raw.loc[[5], "Only identified by site"] = "+"
        raw.loc[[3, 4], "Majority protein IDs"] = ["CON__P1", "CON__P2"]
    truth = {ids[i] for i in true_idx}
    return raw, truth


@pytest.fixture(scope="session")
def synthetic():
    return make_protein_groups()
