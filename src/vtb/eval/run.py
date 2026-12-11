"""Baseline and cached-model evaluation orchestrator (CPU-only)."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from vtb.config import BenchmarkConfig, load_proxy_mappings
from vtb.data.genes import fetch_hallmark_ifna_genes, fetch_hgnc_mappings
from vtb.data.signatures import ProcessedSignatures, load_processed_signatures
from vtb.eval.bootstrap import (
    build_bootstrap_observed_signatures,
    evaluate_prediction_with_bootstrap,
    precompute_bootstrap_structures,
)
from vtb.eval.metrics import spearman_correlation
from vtb.eval.splits import leave_one_vaccine_out_splits
from vtb.predictors.base import Condition, GeneScores
from vtb.predictors.baselines import (
    IfnScorePredictor,
    MeanOtherVaccinesPredictor,
    RidgeMetadataPredictor,
    ZeroPredictor,
)
from vtb.predictors.cache import aggregate_sample_scores, load_all_model_caches


def _extract_vaccine_dicts(
    proc: ProcessedSignatures,
) -> tuple[dict[str, dict[str, float]], dict[str, tuple[str, str, bool]], dict[str, int]]:
    vac_df = proc.signatures[proc.signatures["level"] == "vaccine"].copy()
    genes = proc.gene_universe
    sigs: dict[str, dict[str, float]] = {}
    meta: dict[str, tuple[str, str, bool]] = {}
    n_subj: dict[str, int] = {}

    for _, row in vac_df.iterrows():
        vid = str(row["vaccine_id"])
        sigs[vid] = {g: float(row[g]) for g in genes}
        meta[vid] = (
            str(row["vaccine_type"]),
            str(row["platform_class"]),
            bool(row["adjuvant"]),
        )
        n_subj[vid] = int(row["n_subjects"])
    return sigs, meta, n_subj


def _build_boot_caches(
    proc: ProcessedSignatures,
    cfg: BenchmarkConfig,
) -> dict[str, dict]:
    genes = proc.gene_universe
    caches: dict[str, dict] = {}
    for vid, grp in proc.subject_lfc.groupby("vaccine_id", sort=True):
        mat = grp[genes].to_numpy(dtype=np.float64)
        boot_means = build_bootstrap_observed_signatures(
            mat,
            n_resamples=cfg.eval.bootstrap_resamples,
            seed=cfg.seed,
        )
        caches[str(vid)] = precompute_bootstrap_structures(boot_means, top_ks=cfg.eval.top_k)
    return caches


def _extract_scatter_and_top_genes(
    pred: GeneScores,
    obs: dict[str, float],
    universe: list[str],
    top_n: int = 25,
) -> dict:
    """Compact per-vaccine data for report scatter & top-k overlap inspection."""
    obs_sorted_up = sorted(universe, key=lambda g: -obs[g])[:top_n]
    obs_sorted_dn = sorted(universe, key=lambda g: obs[g])[:top_n]
    pred_sorted_up = sorted((g for g in universe if pred.get(g, 0.0) > 0), key=lambda g: -pred[g])[
        :top_n
    ]
    pred_sorted_dn = sorted((g for g in universe if pred.get(g, 0.0) < 0), key=lambda g: pred[g])[
        :top_n
    ]

    # Deterministic 250-gene stratified subsample for scatter plot (extremes + uniform stride)
    by_obs = sorted(universe, key=lambda g: obs[g])
    stride = max(1, len(by_obs) // 200)
    sampled = (
        set(by_obs[::stride])
        | set(obs_sorted_up)
        | set(obs_sorted_dn)
        | set(pred_sorted_up[:15])
        | set(pred_sorted_dn[:15])
    )
    points = [
        {"gene": g, "obs": round(obs[g], 4), "pred": round(float(pred.get(g, 0.0)), 4)}
        for g in sorted(sampled)
    ]
    return {
        "obs_top_up": obs_sorted_up,
        "obs_top_down": obs_sorted_dn,
        "pred_top_up": pred_sorted_up,
        "pred_top_down": pred_sorted_dn,
        "scatter_points": points,
    }


def run_baselines(cfg: BenchmarkConfig) -> dict:
    """Evaluate all four CPU baselines using leave-one-vaccine-out splits."""
    proc = load_processed_signatures(cfg)
    genes = proc.gene_universe
    sigs, meta, n_subj = _extract_vaccine_dicts(proc)
    boot_caches = _build_boot_caches(proc, cfg)

    hgnc, _ = fetch_hgnc_mappings(cfg.paths.raw_data_dir)
    ifna_genes, ifna_sha = fetch_hallmark_ifna_genes(
        cfg.data.msigdb_hallmark_url, cfg.paths.raw_data_dir, hgnc=hgnc
    )

    zero_pred = ZeroPredictor()
    ifn_pred = IfnScorePredictor(ifna_genes)

    rows: list[dict] = []
    detail_payload: dict[str, dict[str, dict]] = defaultdict(dict)

    for held_out, train_sigs in leave_one_vaccine_out_splits(sigs):
        train_meta = {vid: meta[vid] for vid in train_sigs}
        mean_other_pred = MeanOtherVaccinesPredictor(train_sigs)
        ridge_pred = RidgeMetadataPredictor(train_sigs, train_meta)

        v_type, plat, adj = meta[held_out]
        cond = Condition(
            condition_id=f"{held_out}__baseline",
            vaccine_id=held_out,
            vaccine_type=v_type,
            platform_class=plat,
            adjuvant=adj,
            gene_universe=tuple(genes),
        )
        obs = sigs[held_out]
        boot_cache = boot_caches[held_out]

        for predictor in (zero_pred, mean_other_pred, ifn_pred, ridge_pred):
            pred_scores = predictor.predict(cond)
            metrics = evaluate_prediction_with_bootstrap(
                pred_scores,
                obs,
                genes,
                boot_cache=boot_cache,
                top_ks=cfg.eval.top_k,
                ci=cfg.eval.bootstrap_ci,
            )
            row = {
                "predictor": predictor.name,
                "predictor_kind": "baseline",
                "quantization": "none",
                "baseline_context": "n/a",
                "proxy_id": "n/a",
                "proxy_tier": "baseline",
                "vaccine_id": held_out,
                "n_subjects": n_subj[held_out],
                **metrics,
            }
            rows.append(row)
            detail_payload[held_out][predictor.name] = _extract_scatter_and_top_genes(
                pred_scores, obs, genes
            )

    cfg.paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(cfg.paths.metrics_dir / "baseline_results.csv", index=False)

    payload = {
        "n_genes_universe": len(genes),
        "n_vaccines": len(sigs),
        "vaccines": sorted(sigs),
        "ifna_gene_count": len(ifna_genes),
        "ifna_sha256": ifna_sha,
        "rows": rows,
        "details": dict(detail_payload),
    }
    (cfg.paths.metrics_dir / "baseline_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def run_evaluation(cfg: BenchmarkConfig) -> dict:
    """Evaluate baselines plus every CellGemma prediction found in `results/predictions/`."""
    baseline_json = cfg.paths.metrics_dir / "baseline_results.json"
    if baseline_json.exists():
        base_data = json.loads(baseline_json.read_text(encoding="utf-8"))
    else:
        base_data = run_baselines(cfg)

    proc = load_processed_signatures(cfg)
    genes = proc.gene_universe
    sigs, _, n_subj = _extract_vaccine_dicts(proc)
    boot_caches = _build_boot_caches(proc, cfg)

    all_rows: list[dict] = list(base_data["rows"])
    details: dict[str, dict[str, dict]] = base_data["details"]

    caches = load_all_model_caches(cfg.paths.predictions_dir)
    mappings = load_proxy_mappings(cfg.paths.proxy_mappings_file)

    cg_rows: list[dict] = []
    for model_slug, records in caches.items():
        # Group by (vaccine_id, proxy_id, proxy_tier, baseline_context, quantization)
        grouped = defaultdict(list)
        for rec in records:
            grouped[
                (
                    rec.vaccine_id,
                    rec.proxy_id,
                    rec.proxy_tier,
                    rec.baseline_context,
                    rec.quantization,
                )
            ].append(rec)

        for (vac_id, proxy_id, proxy_tier, ctx, quant), recs in sorted(grouped.items()):
            if vac_id not in sigs:
                continue
            obs = sigs[vac_id]
            boot_cache = boot_caches[vac_id]
            mean_scores, per_sample, meta = aggregate_sample_scores(recs, genes)
            metrics = evaluate_prediction_with_bootstrap(
                mean_scores,
                obs,
                genes,
                boot_cache=boot_cache,
                top_ks=cfg.eval.top_k,
                ci=cfg.eval.bootstrap_ci,
            )

            sample_spearmans = [
                spearman_correlation(sample_vec, obs, genes) for sample_vec in per_sample
            ]
            quant_tag = "" if quant == "none" else f" [{quant}]"
            pred_label = f"{model_slug} ({proxy_tier}, {ctx}){quant_tag}"

            row = {
                "predictor": pred_label,
                "predictor_kind": "cellgemma",
                "model_slug": model_slug,
                "quantization": quant,
                "baseline_context": ctx,
                "proxy_id": proxy_id,
                "proxy_tier": proxy_tier,
                "cytokines": ",".join(recs[0].cytokines),
                "vaccine_id": vac_id,
                "n_subjects": n_subj[vac_id],
                "n_cg_samples": meta["n_samples"],
                "sample_spearman_std": float(np.std(sample_spearmans)) if sample_spearmans else 0.0,
                "sample_spearman_min": float(min(sample_spearmans)) if sample_spearmans else 0.0,
                "sample_spearman_max": float(max(sample_spearmans)) if sample_spearmans else 0.0,
                "mean_n_up": meta["mean_n_up"],
                "mean_n_down": meta["mean_n_down"],
                **metrics,
            }
            cg_rows.append(row)
            all_rows.append(row)
            details.setdefault(vac_id, {})[f"{proxy_id}__{ctx}__{quant}"] = (
                _extract_scatter_and_top_genes(mean_scores, obs, genes)
            )

        # Compute Tier 3 (Upper bound only - optimistic) per (vac_id, ctx, quant)
        by_vcq = defaultdict(list)
        for r in cg_rows:
            if r.get("model_slug") == model_slug and r["proxy_tier"] in (
                "secondary",
                "alternative",
            ):
                by_vcq[(r["vaccine_id"], r["baseline_context"], r["quantization"])].append(r)
        for (_vac_id, ctx, quant), cand_rows in sorted(by_vcq.items()):
            best = max(cand_rows, key=lambda r: float(r[cfg.eval.primary_metric]))
            quant_tag = "" if quant == "none" else f" [{quant}]"
            ub_row = dict(best)
            ub_row["predictor"] = f"{model_slug} (upper_bound_only [optimistic], {ctx}){quant_tag}"
            ub_row["proxy_tier"] = "upper_bound_only"
            all_rows.append(ub_row)

    # Aggregate summary table across predictors
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(cfg.paths.metrics_dir / "per_vaccine_metrics.csv", index=False)

    summary_rows: list[dict] = []
    metric_cols = ["spearman", "pearson"] + [f"top_{k}_enrichment" for k in cfg.eval.top_k]
    for pred_name, grp in df_all.groupby("predictor", sort=False):
        s_row: dict = {
            "predictor": pred_name,
            "predictor_kind": str(grp["predictor_kind"].iloc[0]),
            "quantization": str(grp["quantization"].iloc[0]),
            "baseline_context": str(grp["baseline_context"].iloc[0]),
            "proxy_tier": str(grp["proxy_tier"].iloc[0]),
            "n_vaccines_evaluated": int(grp["vaccine_id"].nunique()),
        }
        for col in metric_cols:
            s_row[f"{col}_mean"] = float(grp[col].mean())
            s_row[f"{col}_median"] = float(grp[col].median())
        summary_rows.append(s_row)

    # Machine-generated pass/fail headline
    main_base = cfg.eval.main_baseline
    base_by_vac = {
        r["vaccine_id"]: float(r[cfg.eval.primary_metric])
        for r in all_rows
        if r["predictor"] == main_base
    }
    n_total_vacs = len(sigs)
    cg_primary_rows = [
        r
        for r in all_rows
        if r["predictor_kind"] == "cellgemma"
        and r["proxy_tier"] == "primary_uniform"
        and r["baseline_context"] == "cohort_prevax"
        and r["quantization"] == "none"
    ]
    if cg_primary_rows:
        wins = sum(
            1
            for r in cg_primary_rows
            if float(r[cfg.eval.primary_metric]) > base_by_vac.get(r["vaccine_id"], -999.0)
        )
        evaluated_n = len(cg_primary_rows)
        headline = (
            f"CellGemma beat {main_base} on {wins} of {evaluated_n} held-out vaccines "
            f"on metric {cfg.eval.primary_metric}."
        )
    elif cg_rows:
        # Fallback if only partial / quantized / alternative tier cached so far
        first_pred = cg_rows[0]["predictor"]
        subset = [r for r in cg_rows if r["predictor"] == first_pred]
        wins = sum(
            1
            for r in subset
            if float(r[cfg.eval.primary_metric]) > base_by_vac.get(r["vaccine_id"], -999.0)
        )
        headline = (
            f"CellGemma ({first_pred}) beat {main_base} on {wins} of {len(subset)} "
            f"held-out vaccines on metric {cfg.eval.primary_metric}."
        )
    else:
        headline = (
            f"No cached CellGemma predictions found yet under {cfg.paths.predictions_dir}; "
            f"all {n_total_vacs} held-out vaccines evaluated on CPU baselines."
        )

    out = {
        "headline": headline,
        "primary_metric": cfg.eval.primary_metric,
        "main_baseline": main_base,
        "n_genes_universe": len(genes),
        "n_vaccines": n_total_vacs,
        "vaccines": sorted(sigs),
        "cohort_summary": proc.cohort_summary.to_dict(orient="records"),
        "proxy_mappings": mappings.model_dump(),
        "summary_table": summary_rows,
        "per_vaccine": all_rows,
        "details": details,
    }
    (cfg.paths.metrics_dir / "evaluation_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out
