"""Hand-computed metric verification and leave-one-vaccine-out leakage tests."""

import pytest

from vtb.eval.metrics import pearson_correlation, spearman_correlation, top_k_enrichment
from vtb.eval.splits import leave_one_vaccine_out_splits
from vtb.predictors.base import Condition
from vtb.predictors.baselines import (
    IfnScorePredictor,
    MeanOtherVaccinesPredictor,
    RidgeMetadataPredictor,
    ZeroPredictor,
)


def test_metrics_hand_computed() -> None:
    universe = ["G1", "G2", "G3", "G4", "G5", "G6"]
    obs = {"G1": 3.0, "G2": 2.0, "G3": 1.0, "G4": -1.0, "G5": -2.0, "G6": -3.0}
    pred_perfect = {"G1": 6.0, "G2": 4.0, "G3": 2.0, "G4": -2.0, "G5": -4.0, "G6": -6.0}
    pred_zero = {g: 0.0 for g in universe}

    assert spearman_correlation(pred_perfect, obs, universe) == pytest.approx(1.0)
    assert pearson_correlation(pred_perfect, obs, universe) == pytest.approx(1.0)
    assert spearman_correlation(pred_zero, obs, universe) == pytest.approx(0.0)
    assert pearson_correlation(pred_zero, obs, universe) == pytest.approx(0.0)

    # Top-2: pred_up={G1, G2}, obs_up={G1, G2} -> overlap=2, expected=2*2/6=2/3 -> enrichment=3.0
    tk = top_k_enrichment(pred_perfect, obs, universe, k=2)
    assert tk["up_overlap"] == 2.0
    assert tk["down_overlap"] == 2.0
    assert tk["up_enrichment"] == pytest.approx(3.0)
    assert tk["down_enrichment"] == pytest.approx(3.0)
    assert tk["mean_enrichment"] == pytest.approx(3.0)


def test_leave_one_vaccine_out_no_leakage() -> None:
    sigs = {
        "V1": {"A": 100.0, "B": 100.0, "C": -100.0},
        "V2": {"A": 1.0, "B": 0.0, "C": -1.0},
        "V3": {"A": -1.0, "B": 0.0, "C": 1.0},
    }
    meta = {
        "V1": ("Inactivated", "Microarray", False),
        "V2": ("Polysaccharide", "Microarray", False),
        "V3": ("RNA", "RNA-seq", True),
    }

    for held_out, train in leave_one_vaccine_out_splits(sigs):
        assert held_out not in train
        assert len(train) == 2

        cond = Condition(
            condition_id=held_out,
            vaccine_id=held_out,
            vaccine_type=meta[held_out][0],
            platform_class=meta[held_out][1],
            adjuvant=meta[held_out][2],
            gene_universe=("A", "B", "C"),
        )
        mean_pred = MeanOtherVaccinesPredictor(train).predict(cond)
        if held_out == "V1":
            # V2 and V3 average to 0.0 -> V1's extreme 100.0 values must NOT leak!
            assert mean_pred == pytest.approx({"A": 0.0, "B": 0.0, "C": 0.0})

        ridge_pred = RidgeMetadataPredictor(train, {k: meta[k] for k in train}, alpha=1.0).predict(
            cond
        )
        if held_out == "V1":
            assert abs(ridge_pred["A"]) < 5.0

    assert ZeroPredictor().predict(
        Condition(condition_id="x", vaccine_id="V1", gene_universe=("A", "B"))
    ) == {"A": 0.0, "B": 0.0}
    assert IfnScorePredictor({"A"}).predict(
        Condition(condition_id="x", vaccine_id="V1", gene_universe=("A", "B"))
    ) == {"A": 1.0, "B": 0.0}
