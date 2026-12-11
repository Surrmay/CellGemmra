"""End-to-end synthetic pipeline test (baselines -> cached eval -> report JSON)."""

import json
from pathlib import Path

from tests.fixtures.synthetic_data import make_synthetic_cohorts

from vtb.config import (
    BenchmarkConfig,
    DataConfig,
    EvalConfig,
    PathsConfig,
)
from vtb.data.genes import HgncMappings
from vtb.data.signatures import build_signatures_from_cohorts, save_processed_signatures
from vtb.eval.run import run_baselines, run_evaluation
from vtb.predictors.cache import (
    PredictionCacheRecord,
    append_cache_record,
    cache_file_for_condition,
    hash_prompt,
)
from vtb.report.build import build_report_data


def test_end_to_end_synthetic_pipeline(tmp_path: Path, monkeypatch) -> None:
    cohorts = make_synthetic_cohorts()
    proc = build_signatures_from_cohorts(cohorts, min_paired_subjects=3)

    proxy_yaml = tmp_path / "proxy_mappings.yaml"
    proxy_yaml.write_text(
        """version: 1
uniform_primary:
  id: "uniform_test"
  cytokines: ["IFNA1"]
  rationale: "Synthetic test uniform"
vaccines:
  VAX_A:
    pathogen: "P1"
    vaccine_type: "Inactivated"
    adjuvant: "None"
    cohorts: ["SYNTH_A"]
    proxies:
      - id: "vax_a_ifna1"
        is_example: false
        tier: "secondary"
        cytokines: ["IFNA1"]
        rationale: "Synthetic test"
      - id: "vax_a_ifng"
        is_example: false
        tier: "alternative"
        cytokines: ["IFNG"]
        rationale: "Synthetic alt"
""",
        encoding="utf-8",
    )

    cfg = BenchmarkConfig(
        seed=42,
        paths=PathsConfig(
            raw_data_dir=tmp_path / "raw",
            processed_dir=tmp_path / "processed",
            signatures_file=tmp_path / "processed" / "signatures.parquet",
            cohort_baselines_file=tmp_path / "processed" / "cohort_baselines.parquet",
            predictions_dir=tmp_path / "predictions",
            metrics_dir=tmp_path / "metrics",
            report_data_file=tmp_path / "report" / "data" / "results.json",
            proxy_mappings_file=proxy_yaml,
        ),
        data=DataConfig(
            min_paired_subjects=3,
            msigdb_hallmark_url="https://example.invalid/gmt",
            cohorts=[],
        ),
        eval=EvalConfig(top_k=[2, 4], bootstrap_resamples=20, bootstrap_ci=0.95),
    )

    save_processed_signatures(proc, cfg)

    # Mock runtime HGNC + Hallmark fetches so test runs strictly offline
    fake_hgnc = HgncMappings(
        protein_coding_symbols=frozenset(proc.gene_universe),
        alias_to_symbol={},
        ensembl_to_symbol={},
        entrez_to_symbol={},
    )
    monkeypatch.setattr("vtb.eval.run.fetch_hgnc_mappings", lambda _dir: (fake_hgnc, "deadbeef"))
    monkeypatch.setattr(
        "vtb.eval.run.fetch_hallmark_ifna_genes",
        lambda _url, _dir, hgnc=None: (["IFIT1", "MX1", "STAT1"], "cafebabe"),
    )

    base_out = run_baselines(cfg)
    assert base_out["n_vaccines"] == 3
    assert base_out["n_genes_universe"] == 6

    # Add synthetic cached CellGemma predictions for VAX_A across tiers
    for p_id, tier, cyts, quant in [
        ("uniform_test", "primary_uniform", ["IFNA1"], "none"),
        ("vax_a_ifna1", "secondary", ["IFNA1"], "none"),
        ("vax_a_ifng", "alternative", ["IFNG"], "none"),
        ("uniform_test", "primary_uniform", ["IFNA1"], "4bit"),
    ]:
        cond_id = f"VAX_A__{p_id}__cohort_prevax"
        cpath = cache_file_for_condition(cfg.paths.predictions_dir, "google/cellgemma-e4b", cond_id)
        for s_idx in range(2):
            rec = PredictionCacheRecord(
                condition_id=cond_id,
                vaccine_id="VAX_A",
                proxy_id=p_id,
                proxy_tier=tier,
                cytokines=cyts,
                baseline_context="cohort_prevax",
                sample_idx=s_idx,
                prompt_hash=hash_prompt(f"{cond_id}-{quant}"),
                model_id="google/cellgemma-e4b",
                model_revision="synth",
                quantization=quant,
                seed=42 + s_idx,
                raw_output="+IFIT1 +MX1 -ACTB",
                parsed_scores={"IFIT1": 1.0, "MX1": 0.5, "ACTB": -1.0},
                n_up=2,
                n_down=1,
            )
            append_cache_record(cpath, rec)

    eval_out = run_evaluation(cfg)
    assert "CellGemma beat mean_other_vaccines on" in eval_out["headline"]
    assert any(r["proxy_tier"] == "upper_bound_only" for r in eval_out["per_vaccine"])
    assert any(r["quantization"] == "4bit" for r in eval_out["per_vaccine"])

    report_path = build_report_data(cfg)
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["n_vaccines"] == 3
    assert len(loaded["known_limitations"]) == 7
