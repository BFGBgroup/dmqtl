"""Offline smoke test. Use only the bundled synthetic matrices."""
from pathlib import Path
from tempfile import TemporaryDirectory
from dmqtl import run_dmqtl, run_finemap

if __name__ == "__main__":
    d = Path(__file__).resolve().parent
    with TemporaryDirectory() as work:
        scan = run_dmqtl(
            genotype_path=d/"genotype.txt", phenotype_path=d/"pas_counts.txt",
            pas_gene_map_path=d/"pas_to_gene.txt", covariates_path=d/"covariates.txt",
            snp_pos_path=d/"snp_pos.txt", gene_pos_path=d/"gene_pos.txt",
            output_prefix=str(Path(work)/"toy"), use_drimseq="no",
            perm_batch_size=100, min_perm=200, max_perm=400,
            min_hits_to_stop=10, seed=5, n_workers=1)
        result = run_finemap(scan, genes=["GENE0"],
                             pas_map_is_ordered=True, n_workers=1)
        print(result.genes_path.read_text())
        print(result.credible_sets_path.read_text())
        if result.n_genes_stable != 1:
            raise SystemExit(1)
