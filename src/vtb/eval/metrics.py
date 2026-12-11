"""Rank-based and continuous evaluation metrics for gene expression signatures."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def _to_aligned_arrays(
    pred: dict[str, float],
    obs: dict[str, float],
    universe: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray([float(pred.get(g, 0.0)) for g in universe], dtype=np.float64)
    o = np.asarray([float(obs.get(g, 0.0)) for g in universe], dtype=np.float64)
    return p, o


def spearman_vec(pred: np.ndarray, obs: np.ndarray) -> float:
    """Compute Spearman rank correlation, returning 0.0 for constant vectors."""
    if pred.size < 2 or np.std(pred) == 0.0 or np.std(obs) == 0.0:
        return 0.0
    corr = float(spearmanr(pred, obs).statistic)
    return 0.0 if np.isnan(corr) else corr


def pearson_vec(pred: np.ndarray, obs: np.ndarray) -> float:
    """Compute Pearson correlation, returning 0.0 for constant vectors."""
    if pred.size < 2 or np.std(pred) == 0.0 or np.std(obs) == 0.0:
        return 0.0
    corr = float(pearsonr(pred, obs).statistic)
    return 0.0 if np.isnan(corr) else corr


def spearman_correlation(
    pred: dict[str, float],
    obs: dict[str, float],
    universe: list[str],
) -> float:
    """Compute Spearman correlation between predicted scores and observed log2FC."""
    p, o = _to_aligned_arrays(pred, obs, universe)
    return spearman_vec(p, o)


def pearson_correlation(
    pred: dict[str, float],
    obs: dict[str, float],
    universe: list[str],
) -> float:
    """Compute Pearson correlation between predicted scores and observed log2FC."""
    p, o = _to_aligned_arrays(pred, obs, universe)
    return pearson_vec(p, o)


def top_k_enrichment_vec(
    pred: np.ndarray,
    obs: np.ndarray,
    k: int,
) -> dict[str, float]:
    """Compute top-k up/down overlap and enrichment over random expectation.

    For predicted-up (pred > 0) of size m <= k and observed top-k up of size k
    within universe U: expected random overlap = m * k / U, enrichment = overlap / expected.
    Downregulated sets use pred < 0 and observed bottom-k.
    """
    u = int(pred.size)
    if u == 0 or k <= 0:
        return {
            "up_overlap": 0,
            "down_overlap": 0,
            "n_pred_up": 0,
            "n_pred_down": 0,
            "up_enrichment": 0.0,
            "down_enrichment": 0.0,
            "mean_enrichment": 0.0,
        }

    k_eff = min(k, u)
    # Deterministic tie-break: primary sort by value, secondary by reverse index -> stable
    obs_up_idx = set(np.argsort(-obs, kind="mergesort")[:k_eff].tolist())
    obs_down_idx = set(np.argsort(obs, kind="mergesort")[:k_eff].tolist())

    pos_idx = np.where(pred > 0.0)[0]
    if pos_idx.size > 0:
        pos_sorted = pos_idx[np.argsort(-pred[pos_idx], kind="mergesort")[:k_eff]]
        pred_up_idx = set(pos_sorted.tolist())
    else:
        pred_up_idx = set()

    neg_idx = np.where(pred < 0.0)[0]
    if neg_idx.size > 0:
        neg_sorted = neg_idx[np.argsort(pred[neg_idx], kind="mergesort")[:k_eff]]
        pred_down_idx = set(neg_sorted.tolist())
    else:
        pred_down_idx = set()

    up_ov = len(pred_up_idx & obs_up_idx)
    down_ov = len(pred_down_idx & obs_down_idx)

    exp_up = (len(pred_up_idx) * k_eff) / u if pred_up_idx else 0.0
    exp_down = (len(pred_down_idx) * k_eff) / u if pred_down_idx else 0.0

    up_enr = float(up_ov / exp_up) if exp_up > 0.0 else 0.0
    down_enr = float(down_ov / exp_down) if exp_down > 0.0 else 0.0

    return {
        "up_overlap": float(up_ov),
        "down_overlap": float(down_ov),
        "n_pred_up": float(len(pred_up_idx)),
        "n_pred_down": float(len(pred_down_idx)),
        "up_enrichment": up_enr,
        "down_enrichment": down_enr,
        "mean_enrichment": 0.5 * (up_enr + down_enr),
    }


def top_k_enrichment(
    pred: dict[str, float],
    obs: dict[str, float],
    universe: list[str],
    k: int,
) -> dict[str, float]:
    """Dictionary wrapper around ``top_k_enrichment_vec``."""
    p, o = _to_aligned_arrays(pred, obs, universe)
    return top_k_enrichment_vec(p, o, k=k)
