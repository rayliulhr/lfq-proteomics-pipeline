"""lfqpipe: label-free quantitative proteomics from MaxQuant proteinGroups.txt."""

from .io import read_protein_groups, split_table, infer_design, read_design
from .filtering import filter_annotations, filter_valid_values
from .normalize import log2_transform, median_center, quantile_normalize
from .impute import impute_downshift
from .stats import differential_abundance, benjamini_hochberg, moderate_variances
from .benchmark import evaluate_spikein
from .pipeline import run_pipeline

__all__ = [
    "read_protein_groups", "split_table", "infer_design", "read_design",
    "filter_annotations", "filter_valid_values",
    "log2_transform", "median_center", "quantile_normalize",
    "impute_downshift",
    "differential_abundance", "benjamini_hochberg", "moderate_variances",
    "evaluate_spikein", "run_pipeline",
]
__version__ = "0.1.0"
