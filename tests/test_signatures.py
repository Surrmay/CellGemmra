"""Tests for signature calculation and paired sample selection on synthetic fixtures."""

import pandas as pd
import pytest
from tests.fixtures.synthetic_data import make_synthetic_cohorts

from vtb.config import CohortSpec
from vtb.data.geo import _select_paired_samples
from vtb.data.signatures import build_signatures_from_cohorts


def test_signature_computation_and_universe_intersection() -> None:
    cohorts = make_synthetic_cohorts()
    proc = build_signatures_from_cohorts(cohorts, min_paired_subjects=3)

    # `EXTRA1` only in SYNTH_B must be excluded by intersection
    assert proc.gene_universe == ["ACTB", "GAPDH", "IFIT1", "IL6", "MX1", "STAT1"]

    vax_a_row = proc.signatures[
        (proc.signatures["level"] == "vaccine") & (proc.signatures["vaccine_id"] == "VAX_A")
    ].iloc[0]
    assert vax_a_row["IFIT1"] == pytest.approx(3.0, abs=1e-6)
    assert vax_a_row["MX1"] == pytest.approx(2.0, abs=1e-6)
    assert vax_a_row["ACTB"] == pytest.approx(-0.5, abs=1e-6)
    assert vax_a_row["GAPDH"] == pytest.approx(0.0, abs=1e-6)

    # PBMC reference row should exist and come from SYNTH_A (only PBMC cohort)
    pbmc_ref = proc.cohort_baselines[proc.cohort_baselines["id"] == "pbmc_reference"].iloc[0]
    assert pbmc_ref["GAPDH"] == pytest.approx(10.0, abs=1e-6)


def test_select_paired_samples_skips_incomplete_subjects() -> None:
    meta = pd.DataFrame(
        [
            {"gsm": "GSM1", "subject_id": "P1", "time_label": "Day0", "arm": "TIV"},
            {"gsm": "GSM2", "subject_id": "P1", "time_label": "Day1", "arm": "TIV"},
            {"gsm": "GSM3", "subject_id": "P2", "time_label": "Day0", "arm": "TIV"},
            {"gsm": "GSM4", "subject_id": "P3", "time_label": "Day1", "arm": "TIV"},
            {"gsm": "GSM5", "subject_id": "P4", "time_label": "Day0", "arm": "Saline"},
            {"gsm": "GSM6", "subject_id": "P4", "time_label": "Day1", "arm": "Saline"},
        ]
    )
    spec = CohortSpec(
        cohort_id="C1",
        gse="GSE00001",
        vaccine_id="TIV",
        vaccine_type="Inactivated",
        platform_class="Microarray",
        adjuvant=False,
        tissue="PBMC",
        source="SYNTH",
        baseline_label="Day0",
        day1_label="Day1",
        arm_filter="^TIV$",
    )
    paired = _select_paired_samples(meta, spec)
    assert paired == [("P1", "GSM1", "GSM2")]
