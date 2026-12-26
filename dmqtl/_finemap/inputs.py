"""Read a completed dmQTL scan in bounded, per-gene blocks."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from ..cis import impute_genotype_mean
from ..eqtl import _sample_digest
from ..genostore import is_store, open_store
from ..io import (
    match_individuals,
    read_gene_positions,
    read_matrix_text,
    read_pas_gene_map,
    reindex_matrix,
)
from ..scoretest import GeneNullContext


@dataclass
class Locus:
    gene: str
    cell: str
    q: float
    ids: list[str]
    nominal: np.ndarray
    y: np.ndarray
    g: np.ndarray
    x: np.ndarray
    precision: float | None
    beta_warning: bool | None
    chrom: str | None


def _table(handle, required):
    reader = csv.DictReader(handle, delimiter="\t")
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"{handle.name}: expected columns {sorted(required)}")
    return reader


def select_genes(prefix, q_threshold, genes, scan):
    """An explicit list targets tested genes, even below the discovery cutoff."""
    if isinstance(genes, str):
        genes = [genes]
    wanted = set(genes) if genes is not None else None
    if wanted is not None and q_threshold is not None:
        raise ValueError("Set either genes or q_threshold")
    if q_threshold is not None and not 0 <= q_threshold <= 1:
        raise ValueError("q_threshold must lie between 0 and 1")
    if wanted is None and q_threshold is None and scan is not None:
        wanted = scan.selected
    threshold = 0.05 if q_threshold is None else q_threshold
    selected = {}
    seen = set()
    with open(f"{prefix}.egenes.txt", encoding="utf-8-sig", newline="") as f:
        for row in _table(
            f,
            {
                "gene_id",
                "celltype",
                "qvalue",
                "n_cis_snp",
                "lead_variant_id",
                "obs_min_p",
            },
        ):
            gene = row["gene_id"]
            if not gene or gene in seen:
                raise ValueError(f"Empty or duplicate gene in {f.name}: {gene!r}")
            seen.add(gene)
            q = float(row["qvalue"])
            if not 0 <= q <= 1:
                raise ValueError(f"{gene}: invalid q-value")
            if gene in wanted if wanted is not None else q <= threshold:
                selected[gene] = row
    if wanted is not None and wanted - seen:
        raise ValueError(f"Untested genes: {sorted(wanted - seen)[:5]}")
    if scan is not None and seen != scan.fits.keys():
        raise ValueError("The gene list no longer matches the supplied run summary")
    return selected


def _blocks(prefix, selected):
    # dmQTL writes complete, contiguous blocks. Never infer LD from a list
    # of significant variants and never deserialize the scan's pickle.
    seen = set()
    with open(f"{prefix}.cis_qtl_pairs.txt", encoding="utf-8-sig", newline="") as f:
        if f.readline().rstrip("\r\n") != "gene_id\tvariant_id\tnominal_pvalue":
            raise ValueError(f"{f.name}: expected the full dmQTL cis pair table")
        for gene, lines in groupby(f, key=lambda s: s.partition("\t")[0]):
            if gene not in selected:
                continue
            if gene in seen:
                raise ValueError(f"{gene}: split or repeated cis block")
            seen.add(gene)
            ids, p = [], []
            for line in lines:
                _, vid, value = line.split("\t")
                ids.append(vid)
                p.append(float(value))
            row = selected[gene]
            lead = row["lead_variant_id"]
            if (
                len(ids) != int(row["n_cis_snp"])
                or len(set(ids)) != len(ids)
                or lead not in ids
                or "" in ids
            ):
                raise ValueError(f"{gene}: inconsistent cis SNP list")
            p = np.asarray(p)
            if (
                not np.all((0 <= p) & (p <= 1))
                or p[ids.index(lead)] != p.min()
                or float(row["obs_min_p"]) != p.min()
            ):
                raise ValueError(f"{gene}: nominal p-values disagree with eGenes")
            yield gene, ids, p
    if selected.keys() - seen:
        raise ValueError(f"Missing cis blocks: {sorted(selected.keys() - seen)[:5]}")


def _read_cache(directory, selected):
    """Index scalar posterior precisions by gene and read one chunk at a time."""
    index = {}
    for path in sorted(Path(directory).glob("chunk_*.json")):
        chunk = json.loads(path.read_text(encoding="utf-8"))
        for gene in selected.keys() & chunk.keys():
            if gene in index:
                raise ValueError(f"{gene}: duplicate null fits in {directory}")
            index[gene] = path
    if selected.keys() - index.keys():
        raise ValueError(
            f"Missing null fits: {sorted(selected.keys() - index.keys())[:5]}"
        )
    return index


def _cached_precision(record, gene, y, g, x, p):
    phi = float(record["phi"])
    eta = np.array(record["eta"], float)
    if (
        record.get("error")
        or not record.get("converged", False)
        or not 0 < phi < np.inf
        or not np.isfinite(eta).all()
        or eta.shape != (len(y), y.shape[1] - 1)
        or record["n_categories"] != y.shape[1]
    ):
        raise ValueError(f"{gene}: invalid cached null fit")
    idx = np.unique(np.r_[p.argmin(), np.linspace(0, len(p) - 1, 10).astype(int)])
    ctx = GeneNullContext(y, x, eta, phi)
    controls = g[:, idx]
    reproduced = ctx.score_pvalues(controls - controls.mean(axis=0))
    if not np.allclose(reproduced, p[idx], rtol=2e-4, atol=1e-290):
        raise ValueError(f"{gene}: cache or inputs disagree with the original scores")
    return phi


def _site_ranks(path, selected):
    ranks = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in _table(f, {"gene_id", "pas_id", "rank"}):
            if row["gene_id"] not in selected:
                continue
            key = row["gene_id"], row["pas_id"]
            rank = int(row["rank"])
            if rank < 1 or key in ranks:
                raise ValueError(f"Invalid or duplicate PAS order for {key!r}")
            ranks[key] = rank
    return ranks


def loci(
    prefix, matrices, selected, scan, cache_dir, adaptive, order_path, gene_pos_path
):
    if not selected:
        return
    geno_path, pheno_path, mapping_path, cov_path = matrices
    geno = open_store(geno_path) if is_store(geno_path) else read_matrix_text(geno_path)
    pheno, cov = read_matrix_text(pheno_path), read_matrix_text(cov_path)
    mapping = read_pas_gene_map(mapping_path)
    samples = match_individuals(
        geno.sample_ids, pheno.sample_ids, cov.sample_ids
    ).sample_ids
    if scan and _sample_digest(samples) != scan.sample_digest:
        raise ValueError("Donors no longer match the supplied run summary")
    sample_index = {key: i for i, key in enumerate(geno.sample_ids)}
    if len(sample_index) != len(geno.sample_ids):
        raise ValueError("Duplicate genotype sample IDs")
    columns = np.array([sample_index[s] for s in samples])
    genotypes = {v: i for i, v in enumerate(geno.row_ids)}
    if len(genotypes) != len(geno.row_ids):
        raise ValueError("Duplicate variant IDs")
    pheno = reindex_matrix(pheno, samples)
    pheno_idx = {v: i for i, v in enumerate(pheno.row_ids)}
    x = np.column_stack([np.ones(len(samples)), reindex_matrix(cov, samples).values.T])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite covariates")
    ranks = _site_ranks(order_path, selected) if order_path is not None else None
    chroms = (
        read_gene_positions(gene_pos_path).chrom if adaptive and gene_pos_path else None
    )
    index = _read_cache(cache_dir, selected) if cache_dir is not None else {}
    current_chunk = None
    for gene, ids, p in _blocks(prefix, selected):
        row = selected[gene]
        sites = mapping.get(gene, [])
        if (
            len(sites) < 2
            or len(set(sites)) != len(sites)
            or any(s not in pheno_idx for s in sites)
        ):
            raise ValueError(f"{gene}: expected at least two unique, measured PAS")
        y = pheno.values[[pheno_idx[s] for s in sites]].T
        if not np.isfinite(y).all() or np.any(y < 0) or np.any(y != y.round()):
            raise ValueError(f"{gene}: expected nonnegative integer PAS counts")
        try:
            indices = [genotypes[v] for v in ids]
        except KeyError as exc:
            raise ValueError(f"{gene}: missing genotype variant {exc}") from exc
        raw = geno.values[np.ix_(indices, columns)].T
        if np.any((raw < 0) | (raw > 2)) or np.isnan(raw).all(axis=0).any():
            raise ValueError(f"{gene}: invalid or completely missing dosages")
        g = impute_genotype_mean(raw)
        phi, flag = scan.fits[gene] if scan else (None, None)
        if cache_dir is not None:
            if current_chunk != index[gene]:
                current_chunk = index[gene]
                chunk = json.loads(current_chunk.read_text(encoding="utf-8"))
            phi = _cached_precision(chunk[gene], gene, y, g, x, p)
        # Validate cached scores in the original order, before sorting the PAS.
        if ranks is not None:
            values = [ranks.get((gene, site)) for site in sites]
            if None in values or len(set(values)) != len(values):
                raise ValueError(f"{gene}: incomplete or tied PAS ranks")
            y = y[:, np.argsort(values)]
        if chroms is not None and gene not in chroms:
            raise ValueError(f"{gene}: missing chromosome in gene_pos_path")
        yield Locus(
            gene,
            row["celltype"],
            float(row["qvalue"]),
            ids,
            p,
            y,
            g,
            x,
            phi,
            flag,
            chroms[gene] if chroms else None,
        )
