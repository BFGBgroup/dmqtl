# dmqtl

[![tests](https://github.com/BFGBgroup/dmqtl/actions/workflows/tests.yml/badge.svg)](https://github.com/BFGBgroup/dmqtl/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`dmqtl` is a Dirichlet-Multinomial GLM score test for **composition
QTL mapping** — testing whether genetic variants are associated with
how a fixed total (e.g. gene expression, read counts) is *split*
across several categories for a given gene, such as alternative
polyadenylation site (PAS) usage, exon usage, or isoform ratios.


## Method summary

For each gene with *K* categories (e.g. *K* PAS sites) and *n*
individuals:

1. **Null model**: fit `composition ~ covariates` (no genotype) with a
   Dirichlet-Multinomial GLM, giving a per-individual linear predictor
   and a precision parameter (dispersion). Production runs should use
   the DRIMSeq-backed path (`use_drimseq="auto"`/`"yes"`), which fits
   *all* genes in a batch (or chunk) jointly so DRIMSeq's empirical-Bayes
   precision moderation has other genes to borrow strength from — a
   pure Python MLE fallback (`use_drimseq="no"`) is also included for
   environments without R, at the cost of gene-by-gene independent
   precision estimates.

   Record batch membership and review skipped fits when comparing runs.
   See [precision estimation and gene inclusion](METHODS.md#precision-estimation-and-gene-inclusion).
2. **Score test scan**: for every cis-SNP of that gene, compute a
   Dirichlet-Multinomial score-test statistic (with a Schur-complement
   adjustment for the null-model nuisance parameters), fully vectorized
   across SNPs.
3. **Adaptive permutation + Beta approximation**: GTEx/FastQTL-style
   adaptive early-stopping permutation (minimum 1000, maximum 10,000
   permutations, early stop once ≥15 permuted min-p values beat the
   observed one) followed by a Beta-distribution approximation for the
   gene-level p-value.
4. **Storey q-value** across all gene×group units tested.

Outputs (`<prefix>.egenes.txt`, `<prefix>.cis_qtl_pairs.txt`,
`<prefix>.significant_pairs.txt`) follow the GTEx/tensorQTL convention.

Keep the run log with these files. Genes flagged by a permutation warning
can still contribute to q-values and significant pairs. Review the
[permutation diagnostics](METHODS.md#interpreting-permutation-warnings)
before interpreting flagged associations.

## Installation

Both options require Python 3.9 or later and Git. Run the commands in
your preferred Python environment. pip installs NumPy and SciPy automatically.

### Install from GitHub (recommended)

```bash
python -m pip install git+https://github.com/BFGBgroup/dmqtl.git
```

### Editable installation for developers

Use this option if you plan to modify the Python source.

```bash
git clone https://github.com/BFGBgroup/dmqtl.git
cd dmqtl
python -m pip install -e .
```

To verify either installation, run the following outside the source directory.

```bash
python -c "import dmqtl; print(dmqtl.__version__)"
```

### DRIMSeq (recommended for production use)

The null-model fitting step calls out to R/Bioconductor's `DRIMSeq`
package via `Rscript`. This is **optional but strongly recommended**:
without it, `dmqtl` falls back to an independent per-gene MLE that does
not borrow statistical strength across genes. See
[`INSTALL_R.md`](INSTALL_R.md) for conda/apt/Docker install instructions.

**Before running on real data**, verify the R bridge with the R and
DRIMSeq versions you plan to use. See [R setup](INSTALL_R.md).

```bash
python3 tests/test_r_bridge_smoke.py
```

## Quickstart

### Python API

```python
from dmqtl import run_dmqtl

summary = run_dmqtl(
    genotype_path="genotype.txt",
    phenotype_path="pas_counts.txt",
    pas_gene_map_path="pas_to_gene.txt",
    covariates_path="covariates.txt",
    snp_pos_path="snp_pos.txt",
    gene_pos_path="gene_pos.txt",
    output_prefix="out/apaqtl",
    use_drimseq="auto",
    n_workers=4,
)
print(summary)
```

### Command line

```bash
dmqtl-run \
    --genotype genotype.txt \
    --phenotype pas_counts.txt \
    --pas-gene-map pas_to_gene.txt \
    --covariates covariates.txt \
    --snp-pos snp_pos.txt \
    --gene-pos gene_pos.txt \
    --output-prefix out/apaqtl \
    --use-drimseq auto \
    --n-workers 4
```

Run `dmqtl-run --help` for the full option list (permutation settings,
DRIMSeq batching/chunking, MAF threshold, cis-window size, etc.).

## Fine mapping with dmQTL-FM

After a scan, fine-map the selected genes using their full tested cis panels.
This experimental feature models the joint distribution of PAS counts.
It uses the original donor-level data and refits the null precision.
Interpret posterior inclusion probabilities and credible sets in light
of linkage disequilibrium and statistical power. A second signal may go
undetected even when the first is well resolved.

```python
from dmqtl import run_finemap

fm = run_finemap(summary, pas_order_path="pas_order.tsv", n_workers=4)
print(fm.genes_path, fm.variants_path, fm.credible_sets_path)
```

Supply a TSV with `gene_id`, `pas_id` and `rank` in 5′ to 3′ transcript
order. Use `pas_map_is_ordered=True` only if that ordering is already
verified. Run `python examples/run_finemap.py` for a synthetic example.
See the [guide and model derivation](FINEMAP.md)
for command-line use, QC, posterior probabilities and credible sets.

## Input file formats

| File | Format |
|---|---|
| `--genotype` | variants × individuals, dosage-coded 0–2, tab/space-delimited, header = sample IDs |
| `--phenotype` | PAS/features × individuals, raw counts |
| `--pas-gene-map` | two columns: `pas_id`, `gene_id` |
| `--covariates` | individuals × covariates (no intercept column — added automatically) |
| `--snp-pos` (optional) | `variant_id, chr, pos` |
| `--gene-pos` (optional) | `gene_id, chr, start, end[, strand]` |

See `examples/` for a small synthetic dataset with all of these files
populated, generated by `examples/generate_synthetic_input.py`.

## Reproducing the validation in the manuscript

```bash
cd examples
python3 generate_synthetic_input.py   # regenerate the synthetic dataset
python3 run_synthetic_example.py      # run dmqtl end-to-end on it
```

This synthetic dataset embeds a known causal cis-SNP for 6 of 12 genes
and pure noise for the other 6; the expected result is that all 6
causal genes are recovered as eGenes with the correct lead variant, and
the null genes are (mostly — see the multiple-testing note below) not
significant. `tests/test_score_math.py` additionally validates the
core score-test statistic against brute-force numerical differentiation
and a likelihood-ratio-test alternative.

## Performance notes for large-scale runs

If you are scaling this up to a real cohort (many thousands of genes,
thousands of cis-SNPs per gene), two things matter a lot and are easy
to get wrong:

1. **Pin BLAS threads to 1 before importing numpy when using
   `n_workers > 1`.** `dmqtl-run`/`dmqtl.cli` does this automatically;
   if you call `run_dmqtl` directly from your own script, set
   `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
   **before** the first `import numpy`. Without this, the process-level
   parallelism (`multiprocessing.Pool`) and BLAS's own internal thread
   pool fight over cores — this was measured to cause a >30× slowdown
   in practice, not a minor inefficiency.
2. **Batch (or chunk) the DRIMSeq null-model fit across genes**
   (`null_fit_chunk_size`) rather than fitting one gene per R
   subprocess call — both for the R startup overhead and for DRIMSeq's
   cross-gene precision moderation to actually have other genes to
   borrow from. Two automatic safety checks flag genes whose
   `genewise_precision` estimate is likely a grid-search or
   distributional artifact (`converged=False` in the returned
   `NullFit`) rather than trusting them silently — see
   `nullmodel.fit_null_drimseq_batch`.

3. **Convert the genotype matrix once** with
   `dmqtl-convert-genotype genotype.txt geno` and pass the printed prefix
   to `dmqtl-run --genotype`. Genes then read only their cis columns on
   demand; for 9.2 M variants × 436 individuals this keeps task building
   under 10 GB, where the text reader needs well over 100 GB.
4. Permutations use the fast engine by default (`--perm-engine fast`,
   same results as `loop`, the v1.0.0 path); several DRIMSeq chunks can
   run at once with `--null-fit-parallel-chunks`. See
   [`CHANGES.md`](CHANGES.md) for what changed since v1.0.0 and how to
   reproduce it.
5. `--min-mac N` (default 0 = off) tests a SNP for a gene only if its minor
   allele is carried at least N times among the individuals with reads for
   that gene. Choose the threshold before testing to limit the influence
   of sparse carriers. The Ast benchmark used N = 10. See the
   [QC guide](METHODS.md#interpreting-permutation-warnings).

Before committing to a full-cohort run, benchmark on a small gene
subset with the real per-gene SNP count and sample size to get a
representative throughput estimate. See the [benchmark notes](CHANGES.md).

## Repository layout

```
dmqtl/                  package source
  eqtl.py                  top-level run_dmqtl() orchestration
  io.py                    input file parsing / individual matching
  cis.py                   cis-window candidate SNP selection, MAF filtering
  nullmodel.py             null-model fitting (DRIMSeq bridge + python fallback)
  r_null_fit_batch.R        batched DRIMSeq null-fit R script
  dmglm.py                 Dirichlet-Multinomial GLM core math
  scoretest.py             vectorized score test + permutation
  pvalue.py                adaptive permutation, Beta approximation, Storey q-value
  pipeline.py              per-gene orchestration, batched null-fit + parallel scan
  cli.py                   `dmqtl-run` command-line entry point
tests/                   unit tests and R bridge smoke tests
examples/                synthetic dataset + example scripts
docs/                    known issues / usage limits summary
```

## Contributing

Issues and pull requests are welcome. Please run
`python -m pytest tests/test_score_math.py` before submitting, and
`tests/test_r_bridge_smoke.py` if your change touches the DRIMSeq
bridge (requires R + Bioconductor::DRIMSeq installed locally).

## License

MIT — see [`LICENSE`](LICENSE).
