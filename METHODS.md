# dmQTL methods and quality control

## Interpreting permutation warnings

dmQTL warns when more than 1% of a gene's permutation minimum P values
are at or below `1e-12`. A few informative carriers among donors with
reads can drive extreme scores. The fitted Beta distribution can then
underestimate the gene-level P value.

**A warning does not exclude the gene.** A successful Beta fit still
contributes to the q-value calculation and the thresholds used to call
significant SNP–gene pairs. If no valid Beta fit is available, the
software uses the empirical P value for the gene. Without fitted shape
parameters, it cannot derive a pair threshold for that gene.

1. Retain the run log. For flagged genes, compare the reported Beta P
   value with the empirical estimate `(n_hits + 1) / (n_perm_used + 1)`.
   Its resolution depends on the permutation count. With adaptive stopping,
   use this comparison as a diagnostic. A discrepancy alone does not establish
   which associations are false positives.
2. Inspect carrier counts among donors with reads for the gene.
   A prespecified `--min-mac` filter can reduce sparse-carrier artifacts.
   It changes the tested panel and may leave some warnings unresolved.
3. Report how many discoveries carry warnings. For sensitivity analyses,
   recompute q-values across the full tested gene set. If the calibration
   changes, reassess pair thresholds before reporting revised pairs.

## Precision estimation and gene inclusion

The batched DRIMSeq bridge flags upper-grid-boundary estimates and
precision outliers as nonconverged. The scan skips those fits. Check the
logs and report the number of tested and skipped genes by cell type.
Cross-gene moderation and outlier detection depend on which genes share
a batch. Record the gene order, chunk size, DRIMSeq version and settings
when reproducing a scan. The Python fallback fits each gene independently.

## Fine-mapping uncertainty

dmQTL-FM can miss a second signal even when the reported credible set
contains a true variant. A stable fit can return no set. Review the
gene-level QC status alongside PIPs and set membership. See the
[fine-mapping guide](FINEMAP.md) for validation results and scope.
