"""CPU baselines implementing the Predictor protocol."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from vtb.predictors.base import Condition, GeneScores


class ZeroPredictor:
    """Sanity-floor baseline predicting zero fold change for all genes."""

    name = "zero"

    def predict(self, condition: Condition) -> GeneScores:
        return {gene: 0.0 for gene in condition.gene_universe}


class MeanOtherVaccinesPredictor:
    """Leave-one-vaccine-out mean signature across all other vaccines."""

    name = "mean_other_vaccines"

    def __init__(self, vaccine_signatures: dict[str, dict[str, float]]) -> None:
        self._signatures = vaccine_signatures

    def predict(self, condition: Condition) -> GeneScores:
        others = [sig for vac_id, sig in self._signatures.items() if vac_id != condition.vaccine_id]
        if not others:
            return {gene: 0.0 for gene in condition.gene_universe}
        n = float(len(others))
        return {
            gene: sum(sig.get(gene, 0.0) for sig in others) / n for gene in condition.gene_universe
        }


class IfnScorePredictor:
    """Fixed signature from MSigDB Hallmark Interferon Alpha Response (+1 in set, 0 outside)."""

    name = "ifn_score"

    def __init__(self, ifna_genes: set[str] | list[str]) -> None:
        self._ifna = {g.upper() for g in ifna_genes}

    def predict(self, condition: Condition) -> GeneScores:
        return {
            gene: (1.0 if gene.upper() in self._ifna else 0.0) for gene in condition.gene_universe
        }


class RidgeMetadataPredictor:
    """Leave-one-vaccine-out ridge regression from vaccine metadata to signature."""

    name = "ridge_metadata"

    def __init__(
        self,
        vaccine_signatures: dict[str, dict[str, float]],
        vaccine_metadata: dict[str, tuple[str, str, bool]],
        alpha: float = 10.0,
    ) -> None:
        self._signatures = vaccine_signatures
        self._metadata = vaccine_metadata
        self._alpha = alpha
        self._types = sorted({meta[0] for meta in vaccine_metadata.values()})
        self._platforms = sorted({meta[1] for meta in vaccine_metadata.values()})

    def _featurize(self, vaccine_type: str, platform_class: str, adjuvant: bool) -> np.ndarray:
        vec = [1.0 if vaccine_type == t else 0.0 for t in self._types]
        vec.extend(1.0 if platform_class == p else 0.0 for p in self._platforms)
        vec.append(1.0 if adjuvant else 0.0)
        return np.asarray(vec, dtype=np.float64)

    def predict(self, condition: Condition) -> GeneScores:
        train_ids = sorted(
            vid for vid in self._signatures if vid != condition.vaccine_id and vid in self._metadata
        )
        if len(train_ids) < 2:
            return {gene: 0.0 for gene in condition.gene_universe}

        genes = list(condition.gene_universe)
        x_train = np.vstack([self._featurize(*self._metadata[vid]) for vid in train_ids])
        y_train = np.asarray(
            [[self._signatures[vid].get(g, 0.0) for g in genes] for vid in train_ids],
            dtype=np.float64,
        )
        x_test = self._featurize(
            condition.vaccine_type, condition.platform_class, condition.adjuvant
        ).reshape(1, -1)

        model = Ridge(alpha=self._alpha, fit_intercept=True)
        model.fit(x_train, y_train)
        preds = model.predict(x_test)[0]
        return {gene: float(val) for gene, val in zip(genes, preds, strict=True)}
