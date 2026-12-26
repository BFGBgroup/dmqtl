# dmQTL-FM

Use this experimental analysis for multi-PAS cis loci with donor-level data.
A scalar omnibus P value loses the direction of the PAS shift. It cannot
supply the joint score covariance or resolve two linked SNPs by itself.
Here the original scan defines the candidate set. Fine mapping refits a
null model without repeating the association permutation scan.

## Reproduce the example

Install the wheel in an isolated environment and run
`python examples/run_finemap.py` from the source directory. The example
uses simulated inputs, prints the gene and set tables and cleans up its
temporary files. The expected lead is GENE0_snp_causal in a singleton set.
The small permutation counts in the demo are for testing only.

For an existing scan, retain the original full cis table and eGenes file.

~~~bash
dmqtl-finemap --dmqtl-prefix out/apaqtl \
  --genotype genotype.txt --phenotype pas_counts.txt \
  --pas-gene-map pas_to_gene.txt --covariates covariates.txt \
  --gene-pos gene_pos.txt --pas-order pas_order.tsv \
  --output-prefix out/fm --n-workers 4 --q-threshold 0.05
~~~

The equivalent in-memory call after run_dmqtl is

~~~python
from dmqtl import run_finemap
fm = run_finemap(summary, pas_order_path="pas_order.tsv",
                 output_prefix="out/fm", n_workers=4, q_threshold=0.05)
print(fm.genes_path, fm.variants_path, fm.credible_sets_path)
~~~

Supply unique positive ranks per gene in a tab-separated table with
gene_id, pas_id and rank in transcript order (5′ to 3′, reverse genomic
order on the minus strand). Use --pas-map-is-ordered only for verified
ordered maps. Supply gene positions for autosomal leave-one-chromosome-out
priors. Without chromosome information the global prior is used.
A missing historical beta_warning is NA. Only interpret status=ok.
The CLI returns 1 for withheld fits. Set ID 0 means unassigned.

## Model and calculation

For donor i and K PAS, condition on the observed depth nᵢ. The count
vector follows DM(nᵢ, φπᵢ) with πᵢ obtained by softmax of covariate
effects in K−1 orthonormal contrasts. Exclude zero-depth donors and
constant variants. Fit precision φ under the null. Up to constants,
the donor log likelihood is

    log Γ(φ) − log Γ(nᵢ+φ) + Σₖ [log Γ(yᵢₖ+φπᵢₖ) − log Γ(φπᵢₖ)].

Differentiate with respect to contrast coefficients. For configuration S,
project nuisance scores out using the fitted covariate design X. With
regularized nuisance block A, the efficient score and information are

    U = U_S − I_SX A⁻¹ U_X
    J = I_SS − I_SX A⁻¹ I_XS.

This retains cross-SNP information from the same donors. Approximate the
log likelihood ratio by bᵀU − bᵀJb/2. For b=Lz and z standard Gaussian,
completing the square and integrating z gives

    H = I + LᵀJL
    log BF = [(LᵀU)ᵀH⁻¹(LᵀU) − log det H]/2.

Average evidence on the BF scale over the fitted effect mixture, including
site, adjacent-site, endpoint and trend directions. For m eligible SNPs
and k distinct signals, k=0,…,3, reweight the frozen count probabilities
by (1,4,16,12) and normalize to obtain π*. An unordered configuration
has posterior weight proportional to π*ₖ BF(S) / choose(m,k), BF(∅)=1.
PIP is the sum of normalized weights over configurations containing a SNP.
Numerical integration approximates these sums. Withhold estimates if
the PIP gap exceeds 0.05 or the log-evidence gap exceeds 0.15.
Construct disjoint sets greedily in descending PIP order, requiring
pairwise absolute genotype correlation ≥0.5 and posterior probability
of at least one active member ≥0.95. Include perfectly linked alternatives.
A stable locus can have no set. Neither a singleton nor high PIP proves causality.

## Scope of validation

The held-out simulation grid included 11,520 panels across 336 scenarios.
Two-signal recovery required two distinct sets matching two distinct causal
variants. Unstable fits counted as misses. Recovery was 20.92%, below the
study target of 22%. The union of per-site analyses recovered 1.91 percentage
points more (95% paired interval 0.32–3.65), with potentially overlapping sets.
The aggregate calibration error of 0.000704 on stable fits does not establish
accuracy in the high-PIP tail. The initial template QC criterion was missed.
Templates reused donors from the same cohort. External validation remains open.

## Real-data reproducibility check

The server audit selects four originally stable genes in each cell type
at the 10th, 50th, 80th and 95th percentiles of cis SNP count by index.
It reconstructs per-gene scan files from aligned donor inputs and compares
the installed public API with a fresh research fit. Require identical
SNP order and set labels, absolute PIP and null-probability differences
≤10⁻⁶ and agreement with archived set members and their PIPs.
This is a stratified implementation check. It excludes the special rescue
optimizer and does not estimate biological accuracy or test raw donor matching.
A missing result or any mismatch blocks a PASS decision.

The research build passed all 24 comparisons across six cell types.
The largest absolute PIP difference was 6.44 × 10⁻¹⁵. These checks
preceded simplification of the public interface. For an offline check
of the packaged interface, run the bundled example and pytest suite.
