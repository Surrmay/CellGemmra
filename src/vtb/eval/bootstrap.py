"""Subject-level bootstrap confidence intervals for observed vaccine signatures."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from vtb.eval.metrics import top_k_enrichment_vec


def build_bootstrap_observed_signatures(
    subject_lfc_matrix: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Resample subjects with replacement and return ``(n_resamples, n_genes)`` mean LFCs."""
    n_subjects, n_genes = subject_lfc_matrix.shape
    if n_subjects == 0:
        raise ValueError("Cannot bootstrap with 0 subjects.")
    rng = np.random.default_rng(seed)
    boot_means = np.empty((n_resamples, n_genes), dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n_subjects, size=n_subjects)
        boot_means[b] = subject_lfc_matrix[idx].mean(axis=0)
    return boot_means


def precompute_bootstrap_structures(
    boot_means: np.ndarray,
    top_ks: list[int],
) -> dict:
    """Precompute centered/ranked bootstrap matrices and top-k index sets for fast reuse."""
    n_resamples, n_genes = boot_means.shape
    obs_ranked = np.empty_like(boot_means)
    for b in range(n_resamples):
        r = rankdata(boot_means[b])
        rc = r - r.mean()
        norm = np.linalg.norm(rc)
        obs_ranked[b] = rc / norm if norm > 0.0 else 0.0

    obs_centered = boot_means - boot_means.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(obs_centered, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    obs_unit = obs_centered / norms

    topk_sets: dict[int, tuple[list[set[int]], list[set[int]]]] = {}
    for k in top_ks:
        k_eff = min(k, n_genes)
        up_list = [
            set(np.argsort(-boot_means[b], kind="mergesort")[:k_eff].tolist())
            for b in range(n_resamples)
        ]
        down_list = [
            set(np.argsort(boot_means[b], kind="mergesort")[:k_eff].tolist())
            for b in range(n_resamples)
        ]
        topk_sets[k] = (up_list, down_list)

    return {
        "n_resamples": n_resamples,
        "n_genes": n_genes,
        "obs_ranked_unit": obs_ranked,
        "obs_unit": obs_unit,
        "topk_sets": topk_sets,
    }


def bootstrap_ci_for_prediction(
    pred_vec: np.ndarray,
    boot_cache: dict,
    top_ks: list[int],
    ci: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Compute percentile bootstrap intervals across subject resamples for one predictor."""
    alpha = (1.0 - ci) / 2.0
    q_lo, q_hi = 100.0 * alpha, 100.0 * (1.0 - alpha)
    n_resamples = int(boot_cache["n_resamples"])
    u = int(boot_cache["n_genes"])

    # Spearman
    if pred_vec.size < 2 or np.std(pred_vec) == 0.0:
        sp_vals = np.zeros(n_resamples, dtype=np.float64)
        pe_vals = np.zeros(n_resamples, dtype=np.float64)
    else:
        pr = rankdata(pred_vec)
        prc = pr - pr.mean()
        pnorm = np.linalg.norm(prc)
        pu_rank = prc / pnorm if pnorm > 0.0 else np.zeros_like(prc)
        sp_vals = boot_cache["obs_ranked_unit"] @ pu_rank

        pc = pred_vec - pred_vec.mean()
        pc_norm = np.linalg.norm(pc)
        pu_raw = pc / pc_norm if pc_norm > 0.0 else np.zeros_like(pc)
        pe_vals = boot_cache["obs_unit"] @ pu_raw

    intervals: dict[str, tuple[float, float]] = {
        "spearman": (float(np.percentile(sp_vals, q_lo)), float(np.percentile(sp_vals, q_hi))),
        "pearson": (float(np.percentile(pe_vals, q_lo)), float(np.percentile(pe_vals, q_hi))),
    }

    for k in top_ks:
        k_eff = min(k, u)
        pos_idx = np.where(pred_vec > 0.0)[0]
        pred_up = (
            set(pos_idx[np.argsort(-pred_vec[pos_idx], kind="mergesort")[:k_eff]].tolist())
            if pos_idx.size > 0
            else set()
        )
        neg_idx = np.where(pred_vec < 0.0)[0]
        pred_down = (
            set(neg_idx[np.argsort(pred_vec[neg_idx], kind="mergesort")[:k_eff]].tolist())
            if neg_idx.size > 0
            else set()
        )
        up_list, down_list = boot_cache["topk_sets"][k]
        exp_up = (len(pred_up) * k_eff) / u if pred_up else 0.0
        exp_down = (len(pred_down) * k_eff) / u if pred_down else 0.0

        mean_enrs = np.empty(n_resamples, dtype=np.float64)
        for b in range(n_resamples):
            up_enr = (len(pred_up & up_list[b]) / exp_up) if exp_up > 0.0 else 0.0
            dn_enr = (len(pred_down & down_list[b]) / exp_down) if exp_down > 0.0 else 0.0
            mean_enrs[b] = 0.5 * (up_enr + dn_enr)
        intervals[f"top_{k}_enrichment"] = (
            float(np.percentile(mean_enrs, q_lo)),
            float(np.percentile(mean_enrs, q_hi)),
        )

    return intervals


def evaluate_prediction_with_bootstrap(
    pred: dict[str, float],
    obs: dict[str, float],
    universe: list[str],
    boot_cache: dict,
    top_ks: list[int],
    ci: float = 0.95,
) -> dict:
    """Compute point metrics plus subject-bootstrap 95% intervals."""
    p = np.asarray([float(pred.get(g, 0.0)) for g in universe], dtype=np.float64)
    o = np.asarray([float(obs.get(g, 0.0)) for g in universe], dtype=np.float64)

    from vtb.eval.metrics import pearson_vec, spearman_vec

    sp = spearman_vec(p, o)
    pe = pearson_vec(p, o)
    intervals = bootstrap_ci_for_prediction(p, boot_cache, top_ks=top_ks, ci=ci)

    res: dict = {
        "spearman": sp,
        "spearman_ci_lo": intervals["spearman"][0],
        "spearman_ci_hi": intervals["spearman"][1],
        "pearson": pe,
        "pearson_ci_lo": intervals["pearson"][0],
        "pearson_ci_hi": intervals["pearson"][1],
    }
    for k in top_ks:
        tk = top_k_enrichment_vec(p, o, k=k)
        lo, hi = intervals[f"top_{k}_enrichment"]
        res[f"top_{k}_up_overlap"] = int(tk["up_overlap"])
        res[f"top_{k}_down_overlap"] = int(tk["down_overlap"])
        res[f"top_{k}_up_enrichment"] = tk["up_enrichment"]
        res[f"top_{k}_down_enrichment"] = tk["down_enrichment"]
        res[f"top_{k}_enrichment"] = tk["mean_enrichment"]
        res[f"top_{k}_enrichment_ci_lo"] = lo
        res[f"top_{k}_enrichment_ci_hi"] = hi
    return res
