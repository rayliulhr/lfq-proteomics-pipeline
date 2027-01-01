# lfqpipe

**[Try the interactive demo on Hugging Face](https://huggingface.co/spaces/rayliulhr/omics-counts?project=lfq-proteomics-pipeline).** Change the denominator to see what three different percentages tell you about the same protein calls. [Project entry on my website](https://hongruiliu.org/code.html#project-lfq-proteomics-pipeline)

Label-free quantitative proteomics in Python: MaxQuant `proteinGroups.txt` in, filtered and normalized protein intensities and a differential abundance table with FDR out, plus volcano and QC figures.

```
proteinGroups.txt
  -> remove reverse hits, potential contaminants, only-identified-by-site groups
  -> keep proteins with enough valid LFQ values per group
  -> log2 transform, median-ratio (or quantile) normalization
  -> impute missing values (down-shifted normal) or test observed values only
  -> two-group test (empirical Bayes moderated t, Welch, or Student), Benjamini-Hochberg FDR
  -> tables, volcano plot, four-panel QC figure, JSON summary
```

The statistics are implemented here with NumPy and SciPy, not wrapped from another tool: the moderated t-statistic follows Smyth (2004), the same empirical Bayes variance shrinkage used by limma, and every step has unit tests, including checks that p-values are uniform under the null and that false discovery control holds on a mixture.

## Quick start

```
pip install -e .
lfqpipe fetch-example        # PXD001819 proteinGroups.txt, checksum verified
lfqpipe run data/PXD001819_proteinGroups.txt.gz \
    --treatment 50000amol --control 5000amol --min-log2fc 1 \
    --spikein-pattern 'generic_ups\|' --out results/demo
```

Groups are read from sample names such as `50000amol_1`; pass `--design design.csv` (columns `sample,group`) for anything else. From Python:

```python
from lfqpipe import run_pipeline
out = run_pipeline("proteinGroups.txt", treatment="KO", control="WT", outdir="results", min_abs_log2fc=1)
out["results"].query("significant")
```

Options: `--normalization median|quantile|none`, `--imputation downshift|none`, `--method moderated|welch|student`, `--min-valid N`, `--fdr`, `--min-log2fc`, `--seed`.

## Worked example: PXD001819, yeast lysate with a UPS1 spike-in

Ramus et al. (J Proteomics 2016;132:51-62) spiked an equimolar mixture of 48 human UPS1 proteins into a constant yeast lysate at nine amounts (50 amol to 50 000 amol), three injections each. That gives ground truth: the UPS1 proteins are the only true changes, and yeast proteins should not move. This repository uses the MaxQuant 1.6.10 `proteinGroups.txt` for that dataset. It is downloaded by `lfqpipe fetch-example` from the example data of the CRAN package [wrProteo](https://cran.r-project.org/package=wrProteo) (GPL-3) and is not copied into this repository.

Filtering on the real file: 1115 protein groups, 11 reverse, 10 potential contaminant and 20 only-identified-by-site removed, 1074 kept; 1019 are quantified in at least two replicates of one group in the 50 000 amol vs 5 000 amol comparison.

![volcano](docs/figures/volcano_50000_vs_5000.png)

50 000 vs 5 000 amol (a 10-fold change), FDR 0.05 and |log2 FC| at least 1: 66 proteins called, 45 of the 46 spiked proteins among them (sensitivity 0.98) and 21 yeast proteins (2.2% of 973 background proteins).

![QC](docs/figures/qc_50000_vs_5000.png)

### What the benchmark shows, and where it is weak

The full table is in [docs/benchmark.md](docs/benchmark.md) and is regenerated with `python scripts/benchmark_table.py`. Findings to keep in mind when using the tool:

- **Moderated versus Welch.** With three replicates the moderated test finds many more of the true changes (for 12 500 vs 2 500 amol: 41 of 45 against 15 of 45 for Welch) and also calls more background proteins. Replicates in this dataset are technical and very tight, so very small systematic shifts reach significance. A fold-change cutoff cuts the false positives sharply (50 000 vs 5 000 amol: 94 to 21), which is why the examples use `--min-log2fc 1`. The cutoff is a choice for the analyst; the default is none.
- **Fold changes are compressed or inflated at the extremes.** For the 1000-fold contrast the median estimated log2 FC of spiked proteins is 5.96 against a true 9.97, because LFQ intensities for proteins near the detection limit are affected by match-between-runs and imputation. Do not read effect sizes off such comparisons.
- **Low spike levels are not recoverable.** At 50 to 500 amol most UPS1 proteins are not quantified in enough replicates, so contrasts among the lowest levels have almost no true positives to find.
- **Normalization matters.** Centering on raw column medians let samples with different missing patterns drift apart, so the pipeline uses the median of log-ratios to a per-protein reference instead (covered by a unit test). Quantile normalization was worse on this data: it forces all samples onto one distribution even though the spike-in shifts part of it.
- **Imputation** is a Perseus-style down-shift, which assumes missing values are mostly low-abundance. It makes the test possible for proteins seen in only one group, at the price of fold changes that depend on the imputation draw (`--seed` fixes it). `--imputation none` tests only observed values and needs at least `--min-valid` of them per group.

## Layout

```
lfqpipe/
  io.py          read proteinGroups.txt, split annotations from LFQ columns, infer or read the design
  filtering.py   contaminant/reverse/site filters with counts; valid-value filter
  normalize.py   log2, median-ratio centering, quantile normalization with missing values
  impute.py      down-shifted normal imputation
  stats.py       Welch/Student/moderated t, empirical Bayes variance prior, Benjamini-Hochberg
  benchmark.py   scoring against spike-in truth
  plots.py       volcano and QC figures
  pipeline.py    run_pipeline(): the whole analysis for one comparison
  data.py        checksum-verified download of the example file
  cli.py         lfqpipe run | fetch-example | benchmark
tests/           pytest suite (synthetic data with known truth, plus real-data checks)
scripts/benchmark_table.py
docs/            figures and benchmark table
```

## Tests

```
pip install -e ".[test]"
lfqpipe fetch-example      # only needed for the four real-data tests
python -m pytest
```

50 tests. The unit tests use synthetic proteinGroups-style tables with known true changes, and cover parsing, filter counts, normalization with missing values, imputation, BH adjustment against hand calculation, recovery of the variance prior, uniform p-values under the null, agreement with `scipy.stats.ttest_ind` for Welch and Student, the pipeline end to end and the command line. Four further tests check the real PXD001819 results against thresholds. GitHub Actions runs everything on Python 3.10, 3.12 and 3.13.

## Scope

- Input is MaxQuant protein-level output with LFQ intensities. Raw files are not processed.
- Two-group comparisons only; no paired designs, covariates or multi-group models.
- Peptide-level analysis, protein inference and ion-level normalization are out of scope.

## References

- Ramus C, et al. Benchmarking quantitative label-free LC-MS data processing workflows using a complex spiked proteomic standard dataset. J Proteomics 2016;132:51-62. PRIDE: PXD001819.
- Cox J, et al. Accurate proteome-wide label-free quantification by delayed normalization and maximal peptide ratio extraction, termed MaxLFQ. Mol Cell Proteomics 2014;13:2513-26.
- Smyth GK. Linear models and empirical Bayes methods for assessing differential expression in microarray experiments. Stat Appl Genet Mol Biol 2004;3:Article 3.
- Benjamini Y, Hochberg Y. Controlling the false discovery rate. J R Stat Soc B 1995;57:289-300.
- Tyanova S, et al. The Perseus computational platform for comprehensive analysis of (prote)omics data. Nat Methods 2016;13:731-40.

## License

MIT
