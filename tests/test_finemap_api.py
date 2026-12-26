"""Integration tests with the synthetic dmQTL example, no R or external data."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from dmqtl import (
    FineMapSummary,
    build_gene_tasks,
    fit_null_python,
    run_dmqtl,
    run_finemap,
)
from dmqtl._finemap import engine
from dmqtl.genostore import convert_genotype_text

from .test_finish import KW

MATRICES = {
    k: KW[k]
    for k in ("genotype_path", "phenotype_path", "pas_gene_map_path", "covariates_path")
}


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    prefix = tmp_path_factory.mktemp("scan") / "study"
    return prefix, run_dmqtl(output_prefix=str(prefix), **KW)


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_scan_then_finemap(scan, monkeypatch):
    prefix, summary = scan
    assert "_finemap" not in asdict(summary)
    originals = {path: path.read_bytes() for path in prefix.parent.glob("study.*.txt")}

    def unexpected(*args, **kwargs):
        pytest.fail("a scan was requested")

    monkeypatch.setattr("dmqtl.eqtl.run_many_genes", unexpected)
    result = run_finemap(summary, pas_map_is_ordered=True)
    assert isinstance(result, FineMapSummary)
    assert result.n_genes_selected == summary.n_egenes > 0
    assert result.n_genes_stable == result.n_genes_selected
    assert all(path.read_bytes() == original for path, original in originals.items())
    genes = read(result.genes_path)
    assert all(g["precision_source"] == "refit" and g["prior"].startswith("LOCO_") for g in genes)
    assert all(g["beta_warning"] in ("True", "False") for g in genes)
    for g in genes:
        assert sum(float(g["p" + str(k)]) for k in range(4)) == pytest.approx(1.0)
    variants = read(result.variants_path)
    assert all(0 <= float(row["pip"]) <= 1 for row in variants)
    selected = {g["gene_id"] for g in genes}
    assert [(r["gene_id"], r["variant_id"]) for r in variants] == [
        (r["gene_id"], r["variant_id"])
        for r in read(f"{prefix}.cis_qtl_pairs.txt")
        if r["gene_id"] in selected
    ]
    sets = read(result.credible_sets_path)
    assert len(sets) == result.n_credible_sets > 0
    assert all(0.95 - 1e-8 <= float(r["posterior_any"]) <= 1 for r in sets)
    assert "GENE0_snp_causal" in {r["lead_variant_id"] for r in sets}


def test_frozen_prior(scan, tmp_path):
    _, summary = scan
    kw = dict(genes=["GENE0"], pas_map_is_ordered=True)
    result = run_finemap(summary, **kw, output_prefix=tmp_path/"frozen")
    row = read(result.genes_path)[0]
    assert row["status"] == "ok" and row["precision_source"] == "refit"
    assert row["mode"] == "dmQTL-FM"
    with pytest.raises(TypeError):
        run_finemap(summary, **kw, validation_path="unused")


def test_adaptive_rank_file_and_parallel(scan, tmp_path):
    _, summary = scan
    with pytest.raises(ValueError, match="PAS order"):
        run_finemap(summary)
    kw = {"genes": ["GENE0", "GENE1"]}
    a = run_finemap(
        summary, **kw, pas_map_is_ordered=True, output_prefix=tmp_path / "map"
    )
    order = tmp_path / "pas_order.tsv"
    entries = ["gene_id\tpas_id\trank"]
    for r in read(KW["pas_gene_map_path"]):
        rank = 1 + int(r["pas_id"].split("_PAS")[-1])
        entries.append(f"{r['gene_id']}\t{r['pas_id']}\t{rank}")
    order.write_text("\n".join(entries) + "\n", encoding="utf-8")
    b = run_finemap(
        summary,
        **kw,
        pas_order_path=order,
        n_workers=2,
        output_prefix=tmp_path / "rank",
    )
    assert b.n_genes_stable == 2
    assert all(r["prior"] == "LOCO_chr1" for r in read(b.genes_path))
    assert a.variants_path.read_bytes() == b.variants_path.read_bytes()
    assert a.credible_sets_path.read_bytes() == b.credible_sets_path.read_bytes()
    order.write_text("\n".join(entries[:2]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete or tied"):
        run_finemap(
            summary, **kw, pas_order_path=order, output_prefix=tmp_path / "rank"
        )
    assert a.variants_path.read_bytes() == b.variants_path.read_bytes()


def test_old_scan_cache_and_binary_store(scan, tmp_path):
    prefix, summary = scan
    paths = {k: v for k, v in KW.items() if k.endswith("_path")}
    t = next(t for t in build_gene_tasks(**paths)[0] if t["gene_id"] == "GENE0")
    fit = fit_null_python(t["y"], t["X"])
    record = {
        "eta": fit.eta.tolist(),
        "phi": float(fit.phi),
        "converged": True,
        "n_categories": fit.n_categories,
    }
    cache = tmp_path / "chunk_000.json"
    cache.write_text(json.dumps({"GENE0": record}), encoding="utf-8")
    inputs = MATRICES.copy()
    inputs["genotype_path"] = convert_genotype_text(
        inputs["genotype_path"], tmp_path / "geno"
    )
    existing = dict(
        dmqtl_prefix=prefix, pas_map_is_ordered=True, gene_pos_path=KW["gene_pos_path"],
        **inputs,
        genes="GENE0",
        null_fit_cache_dir=tmp_path,
        output_prefix=tmp_path / "old",
    )
    a = run_finemap(summary, pas_map_is_ordered=True, genes="GENE0", output_prefix=tmp_path / "new")
    b = run_finemap(**existing)
    assert a.variants_path.read_bytes() == b.variants_path.read_bytes()
    assert read(b.genes_path)[0]["precision_source"] == "refit"
    record["phi"] *= 2
    cache.write_text(json.dumps({"GENE0": record}), encoding="utf-8")
    with pytest.raises(ValueError, match="original scores"):
        run_finemap(**existing)


def test_legacy_refit_and_truncated_cis(scan, tmp_path):
    prefix, _ = scan
    new = tmp_path / "scan"
    for suffix in ("egenes", "cis_qtl_pairs"):
        Path(f"{new}.{suffix}.txt").write_bytes(
            Path(f"{prefix}.{suffix}.txt").read_bytes()
        )
    kw = dict(dmqtl_prefix=new, pas_map_is_ordered=True, **MATRICES, genes="GENE0")
    with pytest.warns(UserWarning, match="Estimating precision"):
        result = run_finemap(**kw)
    assert result.n_genes_stable == 1
    assert read(result.genes_path)[0]["precision_source"] == "refit"
    cis = Path(f"{new}.cis_qtl_pairs.txt")
    cis.write_bytes(b"".join(cis.read_bytes().splitlines(keepends=True)[:3]))
    with (
        pytest.warns(UserWarning, match="Estimating precision"),
        pytest.raises(ValueError, match="cis SNP list"),
    ):
        run_finemap(**kw)


def test_invalid_inputs_and_empty_selection(scan, tmp_path):
    _, summary = scan
    for kw in (
        {"seed": -1},
        {"n_workers": 0},
        {"genes": "untested"},
        {"q_threshold": 2},
        {"genes": "GENE0", "q_threshold": 0.05},
        {"dmqtl_prefix": "other"},
    ):
        with pytest.raises(ValueError):
            run_finemap(summary, pas_map_is_ordered=True, **kw)
    result = run_finemap(summary, pas_map_is_ordered=True, genes=[], output_prefix=tmp_path / "empty")
    assert result.n_genes_selected == 0
    assert not read(result.genes_path) and not read(result.variants_path)


def test_unstable_or_failed_is_withheld(scan, tmp_path, monkeypatch):
    _, summary = scan
    original = engine.fit

    def unstable(*args, **kwargs):
        m, z, sets = original(*args, **kwargs)
        z["stable"] = False
        return m, z, sets

    def fail(*args, **kwargs):
        raise ArithmeticError("numerical failure")

    for fn, status in ((unstable, "unstable"), (fail, "failed")):
        monkeypatch.setattr(engine, "fit", fn)
        with pytest.warns(UserWarning, match="withheld"):
            result = run_finemap(
                summary, pas_map_is_ordered=True, genes="GENE0", output_prefix=tmp_path / status
            )
        row = read(result.genes_path)[0]
        assert row["status"] == status and row["top_pip"] == "NA"
        assert not read(result.variants_path) and not read(result.credible_sets_path)


def test_stale_summary(tmp_path):
    prefix = tmp_path / "stale"
    summary = run_dmqtl(output_prefix=str(prefix), **KW)
    Path(f"{prefix}.egenes.txt").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="File changed"):
        run_finemap(summary, pas_map_is_ordered=True)


def test_command_matches_api(scan, tmp_path):
    from dmqtl.finemap import main
    prefix, summary = scan
    args = ["--gene", "GENE0", "--pas-map-is-ordered",
            "--dmqtl-prefix", str(prefix), "--gene-pos", str(KW["gene_pos_path"]),
            "--output-prefix", str(tmp_path / "cli")]
    for name, value in MATRICES.items():
        args.extend(["--" + name[:-5].replace("_", "-"), str(value)])
    with pytest.warns(UserWarning):
        assert main(args) == 0
    api = run_finemap(summary, genes="GENE0",
                      pas_map_is_ordered=True, output_prefix=tmp_path / "api")
    a, b = read(api.genes_path)[0], read(tmp_path/"cli.genes.tsv")[0]
    # Only the in-memory summary carries the original Beta warning.
    assert a.pop("beta_warning") == "False" and b.pop("beta_warning") == "NA"
    assert a == b
    for path in (api.variants_path, api.credible_sets_path):
        assert path.read_bytes() == path.with_name(path.name.replace("api.", "cli.")).read_bytes()


def test_rank_and_seed_guards(scan, tmp_path):
    _, summary = scan
    opts = dict(genes="GENE0", output_prefix=tmp_path/"guard")
    for invalid in ({}, {"seed": -1, "pas_map_is_ordered": True},
                    {"seed": True, "pas_map_is_ordered": True}):
        with pytest.raises(ValueError):
            run_finemap(summary, **opts, **invalid)
    path = tmp_path/"order.tsv"
    path.write_text("gene_id\tpas_id\trank\nGENE0\tGENE0_PAS0\t1\n")
    with pytest.raises(ValueError, match="incomplete"):
        run_finemap(summary, **opts, pas_order_path=path)
    assert not list(tmp_path.glob("guard.*"))
