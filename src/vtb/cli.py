"""Command-line interface for vax-transfer-bench (`uv run vtb <command>`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from vtb.config import load_config
from vtb.data.genes import fetch_hallmark_ifna_genes, fetch_hgnc_mappings
from vtb.data.geo import fetch_and_parse_all_cohorts
from vtb.data.signatures import (
    build_signatures_from_cohorts,
    load_processed_signatures,
    save_processed_signatures,
)
from vtb.eval.run import run_baselines, run_evaluation
from vtb.report.build import build_report_data

app = typer.Typer(
    name="vtb",
    help="vax-transfer-bench: out-of-domain perturbation-response vaccine benchmark.",
    no_args_is_help=True,
)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c")]


@app.command()
def fetch(config: ConfigOpt = Path("configs/default.yaml")) -> None:
    """Download public GEO cohorts, HGNC map, and MSigDB Hallmark set with checksums."""
    cfg = load_config(config)
    typer.echo("Fetching HGNC protein-coding gene mapping...")
    hgnc, hgnc_sha = fetch_hgnc_mappings(cfg.paths.raw_data_dir)
    typer.echo(
        f"HGNC protein-coding genes: {len(hgnc.protein_coding_symbols)} "
        f"(sha256={hgnc_sha[:12]})"
    )

    typer.echo("Fetching MSigDB Hallmark Interferon Alpha gene set...")
    ifna_genes, ifna_sha = fetch_hallmark_ifna_genes(
        cfg.data.msigdb_hallmark_url, cfg.paths.raw_data_dir, hgnc=hgnc
    )
    typer.echo(f"Hallmark IFN-alpha genes: {len(ifna_genes)} (sha256={ifna_sha[:12]})")

    typer.echo(f"Fetching {len(cfg.data.cohorts)} GEO cohort datasets...")
    cohorts = fetch_and_parse_all_cohorts(cfg, hgnc=hgnc)
    for c in cohorts:
        typer.echo(
            f"  {c.cohort_id} ({c.gse}, {c.vaccine_id}): "
            f"{c.baseline_log2.shape[1]} paired subjects, {c.baseline_log2.shape[0]} genes"
        )


@app.command()
def signatures(config: ConfigOpt = Path("configs/default.yaml")) -> None:
    """Build within-cohort day-1 log2FC signatures and shared gene universe."""
    cfg = load_config(config)
    hgnc, _ = fetch_hgnc_mappings(cfg.paths.raw_data_dir)
    cohorts = fetch_and_parse_all_cohorts(cfg, hgnc=hgnc)
    proc = build_signatures_from_cohorts(
        cohorts, min_paired_subjects=cfg.data.min_paired_subjects
    )
    save_processed_signatures(proc, cfg)
    typer.echo(
        f"Saved signatures across {len(proc.gene_universe)} shared genes "
        f"and {proc.subject_lfc['vaccine_id'].nunique()} vaccines "
        f"({len(proc.subject_lfc)} paired subjects total)."
    )


@app.command()
def baselines(config: ConfigOpt = Path("configs/default.yaml")) -> None:
    """Run all four CPU baselines using leave-one-vaccine-out splits."""
    cfg = load_config(config)
    res = run_baselines(cfg)
    typer.echo(
        f"Evaluated baselines across {res['n_vaccines']} vaccines "
        f"({res['n_genes_universe']} genes)."
    )


@app.command("eval")
def evaluate_cmd(config: ConfigOpt = Path("configs/default.yaml")) -> None:
    """Evaluate baselines and every cached predictor found in results/predictions/."""
    cfg = load_config(config)
    out = run_evaluation(cfg)
    typer.echo(out["headline"])


@app.command()
def report(config: ConfigOpt = Path("configs/default.yaml")) -> None:
    """Build report/data/results.json for the static HTML report."""
    cfg = load_config(config)
    out_path = build_report_data(cfg)
    typer.echo(f"Wrote report data to {out_path}")


@app.command("cellgemma-run")
def cellgemma_run(
    config: ConfigOpt = Path("configs/default.yaml"),
    max_conditions: Annotated[int | None, typer.Option("--max-conditions")] = None,
    n_samples: Annotated[int | None, typer.Option("--n-samples")] = None,
    quantization: Annotated[str | None, typer.Option("--quantization")] = None,
) -> None:
    """Run CellGemma GPU inference (requires `[gpu]` extra and `prereg-v1` git tag)."""
    from vtb.predictors.cellgemma_runner import build_pilot_conditions, run_cellgemma_conditions

    cfg = load_config(config)
    if n_samples is not None:
        cfg.cellgemma.n_samples = n_samples
    if quantization is not None:
        cfg.cellgemma.quantization = quantization  # type: ignore[assignment]

    proc = load_processed_signatures(cfg)
    genes = tuple(proc.gene_universe)

    base_df = proc.cohort_baselines
    pbmc_row = base_df[base_df["id"] == "pbmc_reference"].iloc[0]
    pbmc_ref = {g: float(pbmc_row[g]) for g in genes}

    vac_rows = base_df[base_df["level"] == "vaccine"]
    cohort_baselines = {
        str(row["vaccine_id"]): {g: float(row[g]) for g in genes}
        for _, row in vac_rows.iterrows()
    }

    conditions = build_pilot_conditions(cfg, cohort_baselines, pbmc_ref, genes)
    written = run_cellgemma_conditions(cfg, conditions, max_conditions=max_conditions)
    typer.echo(f"Cached {written} new CellGemma sample predictions.")


@app.command("all")
def run_all(config: ConfigOpt = Path("configs/default.yaml")) -> None:
    """Run the complete CPU pipeline end-to-end (fetch->signatures->baselines->eval->report)."""
    fetch(config=config)
    signatures(config=config)
    baselines(config=config)
    evaluate_cmd(config=config)
    report(config=config)
