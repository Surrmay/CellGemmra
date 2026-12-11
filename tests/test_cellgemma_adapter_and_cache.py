"""Golden-file prompt test, output parser, and JSONL prediction cache tests."""

from pathlib import Path

import pytest

from vtb.predictors.cache import (
    PredictionCacheRecord,
    aggregate_sample_scores,
    append_cache_record,
    cache_file_for_condition,
    existing_sample_keys,
    hash_prompt,
    load_all_model_caches,
    load_cache_records,
)
from vtb.predictors.cellgemma_adapter import (
    PREAMBLE,
    build_prompt,
    format_cytokine_perturbation,
    parse_gene_list,
    ranked_genes_to_scores,
    wrap_gemma4_turn,
)

GOLDEN_PROMPT = Path(__file__).parent / "fixtures" / "golden_cellgemma_prompt.txt"


def test_prompt_matches_golden_model_card_format() -> None:
    kg = {
        "IFNA1": "IFNA1\nIFNA1 functional IFNAR1\nIFNA1 functional STAT1",
        "IFNG": "IFNG\nIFNG functional IFNGR1\nIFNG functional JAK2",
    }
    pert_text = format_cytokine_perturbation(["IFNA1", "IFNG"], kg)
    ctrl = {"GAPDH": 5.0, "STAT1": 3.0, "ZERO_GENE": 0.0}
    deltas = {"STAT1": 4.0, "GAPDH": -3.0}

    inner = build_prompt(pert_text, ctrl, mean_delta_global=deltas, top_k=1000)
    wrapped = wrap_gemma4_turn(inner)

    expected = GOLDEN_PROMPT.read_text(encoding="utf-8")
    assert wrapped == expected
    assert PREAMBLE in wrapped


def test_parse_gene_list_and_malformed_outputs() -> None:
    raw = "  +stat1, +MX1; garbage_token -gapdh +STAT1 +UNKNOWN - -123 +ifit1. "
    up, down = parse_gene_list(raw, valid_genes={"STAT1", "MX1", "GAPDH", "IFIT1"})
    assert up == ["STAT1", "MX1", "IFIT1"]
    assert down == ["GAPDH"]

    scores = ranked_genes_to_scores(up, down, ["STAT1", "MX1", "GAPDH", "IFIT1", "ACTB"])
    assert scores["STAT1"] == pytest.approx(1.0)
    assert scores["MX1"] == pytest.approx(0.5)
    assert scores["IFIT1"] == pytest.approx(1.0 / 3.0)
    assert scores["GAPDH"] == pytest.approx(-1.0)
    assert scores["ACTB"] == 0.0


def test_cache_roundtrip_and_aggregation(tmp_path: Path) -> None:
    p_hash = hash_prompt("dummy prompt")
    path = cache_file_for_condition(
        tmp_path, "google/cellgemma-e4b", "TIV__tiv_ifna1__cohort_prevax"
    )

    rec0 = PredictionCacheRecord(
        condition_id="TIV__tiv_ifna1__cohort_prevax",
        vaccine_id="TIV",
        proxy_id="tiv_ifna1",
        proxy_tier="secondary",
        cytokines=["IFNA1"],
        baseline_context="cohort_prevax",
        sample_idx=0,
        prompt_hash=p_hash,
        model_id="google/cellgemma-e4b",
        model_revision="abc123",
        quantization="none",
        seed=42,
        raw_output="+STAT1 -GAPDH",
        parsed_scores={"STAT1": 1.0, "GAPDH": -1.0},
        n_up=1,
        n_down=1,
    )
    rec1 = rec0.model_copy(
        update={
            "sample_idx": 1,
            "seed": 43,
            "raw_output": "+STAT1 +MX1",
            "parsed_scores": {"STAT1": 1.0, "MX1": 0.5},
            "n_up": 2,
            "n_down": 0,
        }
    )

    append_cache_record(path, rec0)
    append_cache_record(path, rec1)

    loaded = load_cache_records(path)
    assert len(loaded) == 2
    assert (p_hash, 0, "none") in existing_sample_keys(loaded)

    grouped = load_all_model_caches(tmp_path)
    assert "google__cellgemma-e4b" in grouped

    mean_scores, per_sample, meta = aggregate_sample_scores(loaded, ["STAT1", "MX1", "GAPDH"])
    assert len(per_sample) == 2
    assert meta["n_samples"] == 2
    assert mean_scores["STAT1"] == pytest.approx(1.0)
    assert mean_scores["MX1"] == pytest.approx(0.25)
    assert mean_scores["GAPDH"] == pytest.approx(-0.5)
