"""Pydantic-validated configuration loaders for vax-transfer-bench."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    raw_data_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    signatures_file: Path = Path("data/processed/signatures.parquet")
    cohort_baselines_file: Path = Path("data/processed/cohort_baselines.parquet")
    predictions_dir: Path = Path("results/predictions")
    metrics_dir: Path = Path("results/metrics")
    report_data_file: Path = Path("report/data/results.json")
    proxy_mappings_file: Path = Path("configs/proxy_mappings.yaml")


class CohortSpec(BaseModel):
    cohort_id: str
    gse: str
    vaccine_id: str
    vaccine_type: str
    platform_class: Literal["Microarray", "RNA-seq"]
    adjuvant: bool
    tissue: Literal["whole_blood", "PBMC"]
    source: str
    baseline_label: str
    day1_label: str
    arm_filter: str | None = None


class DataConfig(BaseModel):
    min_paired_subjects: int = Field(default=10, ge=1)
    day1_window_hours: tuple[int, int] = (18, 36)
    msigdb_hallmark_url: str
    cohorts: list[CohortSpec]


class EvalConfig(BaseModel):
    top_k: list[int] = Field(default_factory=lambda: [50, 100, 200])
    bootstrap_resamples: int = Field(default=1000, ge=10)
    bootstrap_ci: float = Field(default=0.95, gt=0.0, lt=1.0)
    primary_metric: Literal["spearman", "pearson"] = "spearman"
    main_baseline: str = "mean_other_vaccines"


class CellGemmaConfig(BaseModel):
    model_id: str = "google/cellgemma-e4b"
    decoder_mean_delta: str = "parse"
    top_source_genes: int = Field(default=1000, ge=1)
    n_samples: int = Field(default=5, ge=1)
    temperature: float = Field(default=0.7, ge=0.0)
    max_new_tokens: int = Field(default=8192, ge=1)
    quantization: Literal["none", "8bit", "4bit"] = "none"
    require_prereg_tag: str = "prereg-v1"


class BenchmarkConfig(BaseModel):
    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig
    eval: EvalConfig = Field(default_factory=EvalConfig)
    cellgemma: CellGemmaConfig = Field(default_factory=CellGemmaConfig)


class UniformProxySpec(BaseModel):
    id: str
    cytokines: list[str]
    rationale: str


class ProxyEntry(BaseModel):
    id: str
    is_example: bool = False
    tier: Literal["secondary", "alternative"]
    cytokines: list[str]
    rationale: str


class VaccineProxySpec(BaseModel):
    pathogen: str
    vaccine_type: str
    adjuvant: str
    cohorts: list[str]
    proxies: list[ProxyEntry]


class ProxyMappingsConfig(BaseModel):
    version: int = 1
    uniform_primary: UniformProxySpec
    vaccines: dict[str, VaccineProxySpec]

    def active_vaccines(self) -> dict[str, VaccineProxySpec]:
        """Return only non-example vaccine entries."""
        out: dict[str, VaccineProxySpec] = {}
        for vac_id, spec in self.vaccines.items():
            real_proxies = [p for p in spec.proxies if not p.is_example]
            if real_proxies:
                out[vac_id] = spec.model_copy(update={"proxies": real_proxies})
        return out


def load_config(path: Path = Path("configs/default.yaml")) -> BenchmarkConfig:
    """Load and validate the main benchmark configuration."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return BenchmarkConfig.model_validate(raw)


def load_proxy_mappings(path: Path = Path("configs/proxy_mappings.yaml")) -> ProxyMappingsConfig:
    """Load and validate pre-registered cytokine proxy mappings."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ProxyMappingsConfig.model_validate(raw)
