"""Within-cohort pre/post day-1 fold change computation and shared gene universe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vtb.config import BenchmarkConfig
from vtb.data.genes import compute_intersection_universe
from vtb.data.geo import CohortData


@dataclass
class ProcessedSignatures:
    """In-memory handle for processed day-1 signatures and baseline contexts."""

    gene_universe: list[str]
    subject_lfc: pd.DataFrame
    signatures: pd.DataFrame
    cohort_baselines: pd.DataFrame
    cohort_summary: pd.DataFrame


def build_signatures_from_cohorts(
    cohorts: list[CohortData],
    min_paired_subjects: int = 1,
) -> ProcessedSignatures:
    """Compute within-cohort paired day-1 log2FC, restrict to intersection genes, and aggregate."""
    if not cohorts:
        raise ValueError("No cohorts provided to build_signatures_from_cohorts.")

    per_cohort_genes = [
        list(set(c.baseline_log2.index).intersection(c.day1_log2.index))
        for c in cohorts
    ]
    universe = compute_intersection_universe(per_cohort_genes)
    if not universe:
        raise ValueError("Intersection gene universe across cohorts is empty.")

    subj_rows: list[pd.DataFrame] = []
    cohort_sig_rows: list[dict] = []
    summary_rows: list[dict] = []
    cg_base_rows: list[dict] = []

    for cohort in cohorts:
        base = cohort.baseline_log2.loc[universe]
        day1 = cohort.day1_log2.loc[universe]
        lfc = (day1 - base).T  # shape: (n_subjects, n_genes)
        # Drop subjects with all-NaN or missing finite values
        valid_mask = np.isfinite(lfc.to_numpy(dtype=np.float64)).all(axis=1)
        lfc = lfc.loc[valid_mask].copy()
        if len(lfc) < min_paired_subjects:
            raise ValueError(
                f"Cohort {cohort.cohort_id} has {len(lfc)} finite paired subjects, "
                f"below min_paired_subjects={min_paired_subjects}."
            )

        lfc.insert(0, "subject_id", lfc.index.astype(str))
        lfc.insert(0, "vaccine_id", cohort.vaccine_id)
        lfc.insert(0, "cohort_id", cohort.cohort_id)
        subj_rows.append(lfc.reset_index(drop=True))

        mean_lfc = lfc[universe].mean(axis=0)
        c_row: dict = {
            "level": "cohort",
            "id": cohort.cohort_id,
            "vaccine_id": cohort.vaccine_id,
            "vaccine_type": cohort.vaccine_type,
            "platform_class": cohort.platform_class,
            "adjuvant": cohort.adjuvant,
            "n_subjects": int(len(lfc)),
        }
        c_row.update({g: float(mean_lfc[g]) for g in universe})
        cohort_sig_rows.append(c_row)

        cg_base = cohort.baseline_cellgemma.reindex(universe).fillna(0.0).loc[universe, lfc["subject_id"]]
        cg_mean = cg_base.mean(axis=1)
        cg_row: dict = {
            "level": "cohort",
            "id": cohort.cohort_id,
            "vaccine_id": cohort.vaccine_id,
            "tissue": cohort.tissue,
            "n_subjects": int(len(lfc)),
        }
        cg_row.update({g: float(cg_mean[g]) for g in universe})
        cg_base_rows.append(cg_row)

        summary_rows.append(
            {
                "cohort_id": cohort.cohort_id,
                "gse": cohort.gse,
                "vaccine_id": cohort.vaccine_id,
                "vaccine_type": cohort.vaccine_type,
                "platform_class": cohort.platform_class,
                "adjuvant": cohort.adjuvant,
                "tissue": cohort.tissue,
                "source": cohort.source,
                "n_paired_subjects": int(len(lfc)),
                "n_genes_cohort": int(len(set(cohort.baseline_log2.index))),
                "n_genes_universe": int(len(universe)),
            }
        )

    subject_lfc_df = pd.concat(subj_rows, ignore_index=True)

    # Vaccine-level signature: average across all subjects for each vaccine
    vac_sig_rows: list[dict] = []
    vac_cg_rows: list[dict] = []
    cg_df_tmp = pd.DataFrame(cg_base_rows)

    for vac_id, grp in subject_lfc_df.groupby("vaccine_id", sort=True):
        c_matches = [c for c in cohorts if c.vaccine_id == vac_id]
        # Representative metadata (platform_class is Microarray unless all cohorts are RNA-seq)
        platforms = sorted({c.platform_class for c in c_matches})
        plat_label = platforms[0] if len(platforms) == 1 else "Mixed"
        v_mean = grp[universe].mean(axis=0)
        v_row: dict = {
            "level": "vaccine",
            "id": str(vac_id),
            "vaccine_id": str(vac_id),
            "vaccine_type": c_matches[0].vaccine_type,
            "platform_class": plat_label,
            "adjuvant": any(c.adjuvant for c in c_matches),
            "n_subjects": int(len(grp)),
        }
        v_row.update({g: float(v_mean[g]) for g in universe})
        vac_sig_rows.append(v_row)

        # Subject-weighted mean baseline expression for CellGemma `cohort_prevax`
        cg_sub = cg_df_tmp[cg_df_tmp["vaccine_id"] == vac_id]
        weights = cg_sub["n_subjects"].to_numpy(dtype=np.float64)
        weights = weights / weights.sum()
        cg_mat = cg_sub[universe].to_numpy(dtype=np.float64)
        cg_vac_mean = np.average(cg_mat, axis=0, weights=weights)
        vac_cg_row: dict = {
            "level": "vaccine",
            "id": str(vac_id),
            "vaccine_id": str(vac_id),
            "tissue": c_matches[0].tissue,
            "n_subjects": int(len(grp)),
        }
        vac_cg_row.update({g: float(val) for g, val in zip(universe, cg_vac_mean)})
        vac_cg_rows.append(vac_cg_row)

    # Pooled PBMC reference profile (`pbmc_reference`)
    pbmc_cohorts = cg_df_tmp[cg_df_tmp["tissue"] == "PBMC"]
    if pbmc_cohorts.empty:
        pbmc_cohorts = cg_df_tmp
    p_weights = pbmc_cohorts["n_subjects"].to_numpy(dtype=np.float64)
    p_weights = p_weights / p_weights.sum()
    pbmc_vec = np.average(
        pbmc_cohorts[universe].to_numpy(dtype=np.float64), axis=0, weights=p_weights
    )
    pbmc_row: dict = {
        "level": "reference",
        "id": "pbmc_reference",
        "vaccine_id": "pbmc_reference",
        "tissue": "PBMC",
        "n_subjects": int(pbmc_cohorts["n_subjects"].sum()),
    }
    pbmc_row.update({g: float(val) for g, val in zip(universe, pbmc_vec)})

    signatures_df = pd.DataFrame(vac_sig_rows + cohort_sig_rows)
    baselines_df = pd.DataFrame([pbmc_row] + vac_cg_rows + cg_base_rows)
    summary_df = pd.DataFrame(summary_rows)

    return ProcessedSignatures(
        gene_universe=universe,
        subject_lfc=subject_lfc_df,
        signatures=signatures_df,
        cohort_baselines=baselines_df,
        cohort_summary=summary_df,
    )


def save_processed_signatures(proc: ProcessedSignatures, cfg: BenchmarkConfig) -> None:
    """Persist processed parquet tables and derived cohort summary CSV."""
    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.metrics_dir.mkdir(parents=True, exist_ok=True)

    subject_path = cfg.paths.processed_dir / "subject_lfc.parquet"
    proc.subject_lfc.to_parquet(subject_path, index=False)
    proc.signatures.to_parquet(cfg.paths.signatures_file, index=False)
    proc.cohort_baselines.to_parquet(cfg.paths.cohort_baselines_file, index=False)
    proc.cohort_summary.to_csv(cfg.paths.metrics_dir / "cohort_summary.csv", index=False)


def load_processed_signatures(cfg: BenchmarkConfig) -> ProcessedSignatures:
    """Load previously built signatures from disk."""
    subject_lfc = pd.read_parquet(cfg.paths.processed_dir / "subject_lfc.parquet")
    signatures = pd.read_parquet(cfg.paths.signatures_file)
    baselines = pd.read_parquet(cfg.paths.cohort_baselines_file)
    summary = pd.read_csv(cfg.paths.metrics_dir / "cohort_summary.csv")
    meta_cols = {
        "level",
        "id",
        "vaccine_id",
        "vaccine_type",
        "platform_class",
        "adjuvant",
        "n_subjects",
    }
    gene_universe = [c for c in signatures.columns if c not in meta_cols]
    return ProcessedSignatures(
        gene_universe=gene_universe,
        subject_lfc=subject_lfc,
        signatures=signatures,
        cohort_baselines=baselines,
        cohort_summary=summary,
    )
