"""Fine-map a completed dmQTL analysis without repeating the permutation scan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._finemap.inputs import loci, select_genes
from .eqtl import RunSummary


@dataclass(frozen=True)
class FineMapSummary:
    """Output paths and completion counts, including unsuccessful fits."""

    n_genes_selected: int
    n_genes_stable: int
    n_genes_unstable: int
    n_genes_failed: int
    n_credible_sets: int
    genes_path: Path
    variants_path: Path
    credible_sets_path: Path


_GENE = [
    "gene_id",
    "celltype",
    "qvalue",
    "beta_warning",
    "mode",
    "prior",
    "precision_source",
    "seed",
    "n_pas",
    "n_donors",
    "n_tested",
    "n_variants",
    "precision",
    "pip_gap",
    "log_evidence_gap",
    "p0",
    "p1",
    "p2",
    "p3",
    "top_variant_id",
    "top_pip",
    "n_cs",
    "status",
    "reason",
]
_SNP = ["gene_id", "celltype", "variant_id", "nominal_pvalue", "pip", "cs"]
_CS = [
    "gene_id",
    "celltype",
    "cs",
    "size",
    "posterior_any",
    "min_abs_r",
    "lead_variant_id",
    "lead_pip",
]


def _analyze(locus, seed):
    from ._finemap.adaptive import load_prior
    from ._finemap.engine import fit

    gene, cell = locus.gene, locus.cell
    # Preserve the reference study seed by default, independent of task order.
    seed = int(hashlib.sha256(gene.encode()).hexdigest()[:8], 16) + seed
    readers = locus.y.sum(axis=1) > 0
    keep = (
        locus.g[readers].std(0) > 1e-8
        if readers.any()
        else np.zeros(len(locus.ids), dtype=bool)
    )
    ids = [v for v, ok in zip(locus.ids, keep) if ok]
    prior = load_prior(locus.chrom)
    count = prior.count * [1, 4, 16, 12]
    prior = prior._replace(count=count / count.sum())
    label = "global" if locus.chrom is None else f"LOCO_{locus.chrom}"
    result = {
        "gene_id": gene,
        "celltype": cell,
        "qvalue": locus.q,
        "beta_warning": locus.beta_warning,
        "mode": "dmQTL-FM",
        "prior": label,
        "precision_source": "refit",
        "seed": seed,
        "n_pas": locus.y.shape[1],
        "n_donors": int(readers.sum()),
        "n_tested": len(keep),
        "n_variants": len(ids),
        "n_cs": 0,
    }
    try:
        y, g, x, precision = locus.y, locus.g[:, keep], locus.x, locus.precision
        # Match the study's preprocessing before Score's own SVD. Even a
        # basis rotation can alter near-ties in the integration proposal.
        if not readers.any():
            raise ValueError("no donors with positive total counts")
        left, s, _ = np.linalg.svd(x[readers], full_matrices=False)
        x = left[:, s > s.max() * 1e-9] * np.sqrt(readers.sum())
        y, g, precision = y[readers], g[readers], None
        m, z, groups = fit(y, g, x, precision, seed=seed, prior=prior)
        result.update(precision=m.f, pip_gap=z["gap"], log_evidence_gap=z["loggap"])
        if not z["stable"]:
            result.update(status="unstable", reason="integration tolerance exceeded")
            return result, [], []
        # Summing configuration weights can overshoot one by a few ulps.
        pip = np.clip(z["pip"], 0.0, 1.0)
        best = int(pip.argmax())
        membership = np.zeros(m.p, dtype=int)
        sets = []
        for number, members in enumerate(groups, 1):
            mass = z["weights"][np.isin(z["states"], members).any(axis=1)].sum()
            v = m.g[:, members]
            v = v / np.linalg.norm(v, axis=0)
            purity = np.min(np.abs(v.T @ v))
            if (
                membership[members].any()
                or not 0.95 - 1e-8 <= mass <= 1 + 1e-8
                or not 0.5 - 1e-8 <= purity <= 1 + 1e-8
            ):
                raise ArithmeticError("invalid credible set")
            membership[members] = number
            lead = members[int(pip[members].argmax())]
            sets.append(
                (
                    gene,
                    cell,
                    number,
                    len(members),
                    min(1.0, mass),
                    min(1.0, purity),
                    ids[lead],
                    pip[lead],
                )
            )
        result.update(
            status="ok",
            top_variant_id=ids[best],
            top_pip=pip[best],
            n_cs=len(sets),
            **dict(zip(("p0", "p1", "p2", "p3"), np.clip(z["pk"], 0.0, 1.0))),
        )
        return result, (ids, locus.nominal[keep], pip, membership), sets
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        result.update(status="failed", reason=str(exc))
        return result, [], []


def _ordered_fit(fn, tasks, workers):
    if workers == 1:
        yield from map(fn, tasks)
        return
    # Don't let executor.map materialize an entire cell type's genotype matrices.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        waiting = deque()
        for task in tasks:
            waiting.append(pool.submit(fn, task))
            if len(waiting) >= 2 * workers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def _write(prefix, rows):
    prefix = Path(prefix)
    prefix.parent.mkdir(exist_ok=True, parents=True)
    paths = [
        Path(f"{prefix}.{kind}.tsv") for kind in ("genes", "variants", "credible_sets")
    ]
    counts = {"ok": 0, "unstable": 0, "failed": 0}
    n_sets = 0
    with TemporaryDirectory(dir=prefix.parent) as directory:
        stage = [Path(directory) / p.name for p in paths]
        with ExitStack() as stack:
            fg, fv, fc = [
                stack.enter_context(p.open("w", newline="", encoding="utf-8"))
                for p in stage
            ]
            genes, variants, sets = [
                csv.writer(f, delimiter="\t", lineterminator="\n") for f in (fg, fv, fc)
            ]
            for writer, header in zip((genes, variants, sets), (_GENE, _SNP, _CS)):
                writer.writerow(header)
            for row, block, cs in rows:
                counts[row["status"]] += 1
                n_sets += len(cs)
                genes.writerow(
                    [
                        row.get(key) if row.get(key) is not None else "NA"
                        for key in _GENE
                    ]
                )
                if block:
                    variants.writerows(
                        (row["gene_id"], row["celltype"], *values)
                        for values in zip(*block)
                    )
                    sets.writerows(cs)
        for src, dst in zip(stage, paths):
            src.replace(dst)
    if counts["unstable"] or counts["failed"]:
        warnings.warn(
            f"Fine mapping withheld {counts['failed']} failed and "
            f"{counts['unstable']} unstable fits. See {paths[0]}.",
            stacklevel=3,
        )
    return FineMapSummary(
        sum(counts.values()),
        counts["ok"],
        counts["unstable"],
        counts["failed"],
        n_sets,
        *paths,
    )


def run_finemap(
    summary: RunSummary | None = None,
    *,
    dmqtl_prefix=None,
    genotype_path=None,
    phenotype_path=None,
    pas_gene_map_path=None,
    covariates_path=None,
    output_prefix=None,
    genes=None,
    q_threshold: float | None = None,
    gene_pos_path=None,
    pas_order_path=None,
    pas_map_is_ordered: bool = False,
    null_fit_cache_dir=None,
    n_workers: int = 1,
    seed: int = 0,
) -> FineMapSummary:
    """Fine-map significant genes from a run summary or existing dmQTL files.

    Pass the return value of run_dmqtl as the first argument, or provide
    dmqtl_prefix and the original four matrix/mapping paths. Reads all tested
    cis pairs for selected genes. Does not repeat the QTL scan or permutations.
    An explicit genes iterable replaces q-value selection. Otherwise, keep the
    original run's eGenes (file mode defaults to q <= 0.05).

    Provide transcript-order ranks or confirm the map is ordered. Precision
    is refitted. An optional cache checks the original scan scores only.
    """
    for name, value, minimum in (("seed", seed, 0), ("n_workers", n_workers, 1)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not isinstance(pas_map_is_ordered, bool):
        raise TypeError("pas_map_is_ordered must be a boolean")
    if (pas_order_path is not None) == pas_map_is_ordered:
        raise ValueError("Specify PAS order with pas_order_path or pas_map_is_ordered=True")
    matrices = (genotype_path, phenotype_path, pas_gene_map_path, covariates_path)
    scan = None
    if summary is not None:
        if (
            not isinstance(summary, RunSummary)
            or getattr(summary, "_finemap", None) is None
        ):
            raise ValueError(
                "Expected a new run_dmqtl summary, or use dmqtl_prefix and original inputs"
            )
        if any(p is not None for p in (*matrices, dmqtl_prefix, null_fit_cache_dir)):
            raise ValueError(
                "Pass either a summary or the original scan files, not both"
            )
        scan = summary._finemap
        scan.verify()
        dmqtl_prefix, matrices = scan.prefix, scan.matrices
        if gene_pos_path is None:
            gene_pos_path = scan.gene_pos
    elif dmqtl_prefix is None or any(p is None for p in matrices):
        raise ValueError(
            "Provide a summary or dmqtl_prefix, genotype_path, phenotype_path, "
            "pas_gene_map_path and covariates_path"
        )
    selected = select_genes(dmqtl_prefix, q_threshold, genes, scan)
    if output_prefix is None:
        output_prefix = f"{dmqtl_prefix}.finemap"
    if selected and not scan and null_fit_cache_dir is None:
        warnings.warn("Estimating precision without checking the original null fit cache.", stacklevel=2)
    tasks = loci(
        dmqtl_prefix,
        matrices,
        selected,
        scan,
        null_fit_cache_dir,
        True,
        pas_order_path,
        gene_pos_path,
    )
    fn = partial(_analyze, seed=int(seed))
    return _write(
        output_prefix,
        _ordered_fit(fn, tasks, min(int(n_workers), max(1, len(selected)))),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="dmqtl-finemap", description="Fine-map existing dmQTL cis results."
    )
    parser.add_argument(
        "--dmqtl-prefix",
        required=True,
        help="Prefix of .egenes.txt and .cis_qtl_pairs.txt",
    )
    for name in ("genotype", "phenotype", "pas-gene-map", "covariates"):
        parser.add_argument(
            "--" + name, dest=name.replace("-", "_") + "_path", required=True
        )
    parser.add_argument("--output-prefix")
    parser.add_argument(
        "--gene-pos",
        dest="gene_pos_path",
        help="Gene positions for chromosome-specific priors",
    )
    order = parser.add_mutually_exclusive_group(required=True)
    order.add_argument(
        "--pas-order", dest="pas_order_path", help="TSV of gene_id, pas_id and rank"
    )
    order.add_argument(
        "--pas-map-is-ordered",
        action="store_true",
        help="PAS map is already in 5' to 3' order",
    )
    select = parser.add_mutually_exclusive_group()
    select.add_argument(
        "--gene", dest="genes", action="append", help="Target a tested gene, repeatable"
    )
    select.add_argument("--q-threshold", type=float)
    parser.add_argument("--null-fit-cache-dir")
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        summary = run_finemap(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(summary)
    return int(bool(summary.n_genes_failed or summary.n_genes_unstable))
