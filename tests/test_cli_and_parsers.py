"""Unit tests for CLI commands, HGNC/Hallmark parsers, and GEO matrix parsers."""

import gzip
from pathlib import Path

from tests.fixtures.synthetic_data import make_synthetic_cohorts
from typer.testing import CliRunner

from vtb.cli import app
from vtb.config import load_config, load_proxy_mappings
from vtb.data.genes import (
    HgncMappings,
    fetch_hallmark_ifna_genes,
    fetch_hgnc_mappings,
    sha256_file,
)
from vtb.data.geo import (
    _extract_subject_time_arm,
    _parse_series_matrix_metadata,
)


def test_default_config_and_proxy_mappings_validate() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert len(cfg.data.cohorts) == 11
    mappings = load_proxy_mappings(Path("configs/proxy_mappings.yaml"))
    active = mappings.active_vaccines()
    assert "EXAMPLE_VACCINE" not in active
    assert "TIV" in active
    assert len(mappings.uniform_primary.cytokines) == 5


def test_hgnc_and_hallmark_parsers_from_local_files(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    hgnc_tsv = raw_dir / "hgnc_complete_set.tsv"
    hgnc_tsv.write_text(
        "hgnc_id\tsymbol\tstatus\tlocus_group\tensembl_gene_id\tentrez_id\tprev_symbol\talias_symbol\n"
        "HGNC:1\tSTAT1\tApproved\tprotein-coding gene\tENSG00000115415\t6772\tISGF-3\tCANDF7\n"
        "HGNC:2\tMX1\tApproved\tprotein-coding gene\tENSG00000157601\t4599\tIFI78\tMXA\n"
        "HGNC:3\tNONCOD\tApproved\tnon-coding RNA\tENSG00000999999\t9999\t\t\n",
        encoding="utf-8",
    )

    hgnc, digest = fetch_hgnc_mappings(raw_dir)
    assert digest == sha256_file(hgnc_tsv)
    assert "STAT1" in hgnc.protein_coding_symbols
    assert "NONCOD" not in hgnc.protein_coding_symbols
    assert hgnc.ensembl_to_symbol["ENSG00000157601"] == "MX1"
    assert hgnc.entrez_to_symbol["6772"] == "STAT1"
    assert hgnc.alias_to_symbol["MXA"] == "MX1"

    gmt = raw_dir / "MSigDB_Hallmark_2020.gmt"
    gmt.write_text(
        "HALLMARK_OTHER\tGENE1\tGENE2\n"
        "HALLMARK_INTERFERON_ALPHA_RESPONSE\tdesc\tSTAT1,1.0\tMXA\tUNKNOWN_GENE\n",
        encoding="utf-8",
    )
    genes, gmt_sha = fetch_hallmark_ifna_genes("https://unused.invalid", raw_dir, hgnc=hgnc)
    assert genes == ["MX1", "STAT1"]
    assert len(gmt_sha) == 64


def test_parse_series_matrix_and_extract_metadata(tmp_path: Path) -> None:
    matrix_path = tmp_path / "GSE99999_series_matrix.txt.gz"
    content = (
        '!Series_platform_id\t"GPL999"\n'
        '!Series_supplementary_file\t"ftp://example.invalid/counts.tsv.gz"\n'
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"\n'
        '!Sample_title\t"S1_D0"\t"S1_D1"\t"S1_D1_finger"\n'
        '!Sample_characteristics_ch1\t"subject id: S1"\t"subject id: S1"\t"subject id: S1"\n'
        '!Sample_characteristics_ch1\t"day: 0"\t"day: 1"\t"day: 1"\n'
        '!Sample_characteristics_ch1\t"vaccine: TIV"\t"vaccine: TIV"\t"vaccine: TIV"\n'
        '!Sample_characteristics_ch1\t"blood source: Vein"\t'
        '"blood source: Vein"\t"blood source: Finger"\n'
        "!series_matrix_table_begin\n"
        '"ID_REF"\t"GSM1"\t"GSM2"\t"GSM3"\n'
        '"P1"\t5.0\t7.0\t6.5\n'
        '"P2"\t4.0\t4.0\t4.1\n'
        "!series_matrix_table_end\n"
    )
    with gzip.open(matrix_path, "wt", encoding="utf-8") as fh:
        fh.write(content)

    meta_df, expr_df, gpl_id, supp_urls = _parse_series_matrix_metadata(matrix_path)
    assert gpl_id == "GPL999"
    assert supp_urls == ["ftp://example.invalid/counts.tsv.gz"]
    assert expr_df.shape == (2, 3)

    extracted = _extract_subject_time_arm(meta_df, "GSE99999")
    # Finger prick duplicate must be filtered out when blood_source exists
    assert list(extracted["gsm"]) == ["GSM1", "GSM2"]
    assert list(extracted["subject_id"]) == ["S1", "S1"]
    assert list(extracted["time_label"]) == ["0", "1"]


def test_cli_all_synthetic_smoke(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    proxy_path = tmp_path / "proxy.yaml"
    proxy_path.write_text(
        """version: 1
uniform_primary:
  id: "u1"
  cytokines: ["IFNA1"]
  rationale: "test"
vaccines:
  VAX_A:
    pathogen: "P"
    vaccine_type: "Inactivated"
    adjuvant: "None"
    cohorts: ["SYNTH_A"]
    proxies:
      - id: "p1"
        is_example: false
        tier: "secondary"
        cytokines: ["IFNA1"]
        rationale: "test"
""",
        encoding="utf-8",
    )
    cfg_path.write_text(
        f"""seed: 42
paths:
  raw_data_dir: "{(tmp_path / 'raw').as_posix()}"
  processed_dir: "{(tmp_path / 'processed').as_posix()}"
  signatures_file: "{(tmp_path / 'processed' / 'signatures.parquet').as_posix()}"
  cohort_baselines_file: "{(tmp_path / 'processed' / 'cohort_baselines.parquet').as_posix()}"
  predictions_dir: "{(tmp_path / 'predictions').as_posix()}"
  metrics_dir: "{(tmp_path / 'metrics').as_posix()}"
  report_data_file: "{(tmp_path / 'report' / 'data' / 'results.json').as_posix()}"
  proxy_mappings_file: "{proxy_path.as_posix()}"
data:
  min_paired_subjects: 3
  msigdb_hallmark_url: "https://example.invalid/gmt"
  cohorts: []
eval:
  top_k: [2, 4]
  bootstrap_resamples: 10
""",
        encoding="utf-8",
    )

    fake_cohorts = make_synthetic_cohorts()
    fake_hgnc = HgncMappings(
        protein_coding_symbols=frozenset(["ACTB", "GAPDH", "IFIT1", "IL6", "MX1", "STAT1"]),
        alias_to_symbol={},
        ensembl_to_symbol={},
        entrez_to_symbol={},
    )

    monkeypatch.setattr("vtb.cli.fetch_hgnc_mappings", lambda _d: (fake_hgnc, "a" * 64))
    monkeypatch.setattr(
        "vtb.cli.fetch_hallmark_ifna_genes",
        lambda _u, _d, hgnc=None: (["IFIT1", "MX1", "STAT1"], "b" * 64),
    )
    monkeypatch.setattr("vtb.cli.fetch_and_parse_all_cohorts", lambda _c, hgnc=None: fake_cohorts)
    monkeypatch.setattr("vtb.eval.run.fetch_hgnc_mappings", lambda _d: (fake_hgnc, "a" * 64))
    monkeypatch.setattr(
        "vtb.eval.run.fetch_hallmark_ifna_genes",
        lambda _u, _d, hgnc=None: (["IFIT1", "MX1", "STAT1"], "b" * 64),
    )

    runner = CliRunner()
    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0

    res_all = runner.invoke(app, ["all", "--config", str(cfg_path)])
    assert res_all.exit_code == 0, res_all.output
    assert (tmp_path / "report" / "data" / "results.json").exists()
