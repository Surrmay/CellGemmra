"""JSONL prediction cache for CellGemma inference outputs."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def hash_prompt(prompt: str) -> str:
    """Return SHA-256 hex digest of a formatted prompt."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class SamplingSettings(BaseModel):
    do_sample: bool = True
    temperature: float = 0.7
    max_new_tokens: int = 8192


class PredictionCacheRecord(BaseModel):
    condition_id: str
    vaccine_id: str
    proxy_id: str
    proxy_tier: str
    cytokines: list[str]
    baseline_context: str
    sample_idx: int
    prompt_hash: str
    model_id: str
    model_revision: str
    quantization: str = "none"
    sampling: SamplingSettings = Field(default_factory=SamplingSettings)
    seed: int
    raw_output: str
    parsed_scores: dict[str, float]
    n_up: int = 0
    n_down: int = 0
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def cache_file_for_condition(
    predictions_dir: Path,
    model_slug: str,
    condition_id: str,
) -> Path:
    """Return path ``results/predictions/<model_slug>/<condition_id>.jsonl``."""
    safe_model = model_slug.replace("/", "__")
    safe_cond = condition_id.replace("/", "__")
    return predictions_dir / safe_model / f"{safe_cond}.jsonl"


def append_cache_record(path: Path, record: PredictionCacheRecord) -> None:
    """Append one JSONL prediction record atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def load_cache_records(path: Path) -> list[PredictionCacheRecord]:
    """Load all prediction records from a JSONL file."""
    if not path.exists():
        return []
    records: list[PredictionCacheRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(PredictionCacheRecord.model_validate_json(stripped))
    return records


def load_all_model_caches(predictions_dir: Path) -> dict[str, list[PredictionCacheRecord]]:
    """Discover and load all cached predictions grouped by model directory."""
    grouped: dict[str, list[PredictionCacheRecord]] = {}
    if not predictions_dir.exists():
        return grouped
    for model_dir in sorted(p for p in predictions_dir.iterdir() if p.is_dir()):
        recs: list[PredictionCacheRecord] = []
        for jsonl in sorted(model_dir.glob("*.jsonl")):
            recs.extend(load_cache_records(jsonl))
        if recs:
            grouped[model_dir.name] = recs
    return grouped


def existing_sample_keys(records: list[PredictionCacheRecord]) -> set[tuple[str, int, str]]:
    """Return ``(prompt_hash, sample_idx, quantization)`` keys already cached."""
    return {(r.prompt_hash, r.sample_idx, r.quantization) for r in records}


def aggregate_sample_scores(
    records: list[PredictionCacheRecord],
    gene_universe: tuple[str, ...] | list[str],
) -> tuple[dict[str, float], list[dict[str, float]], dict[str, Any]]:
    """Average parsed gene scores across replicate samples and summarize spread."""
    per_sample: list[dict[str, float]] = []
    for rec in records:
        vec = {g: float(rec.parsed_scores.get(g, 0.0)) for g in gene_universe}
        per_sample.append(vec)
    if not per_sample:
        return {g: 0.0 for g in gene_universe}, [], {"n_samples": 0}
    n = len(per_sample)
    mean_scores = {g: sum(sample[g] for sample in per_sample) / n for g in gene_universe}
    meta = {
        "n_samples": n,
        "quantizations": sorted({r.quantization for r in records}),
        "model_ids": sorted({r.model_id for r in records}),
        "mean_n_up": sum(r.n_up for r in records) / n,
        "mean_n_down": sum(r.n_down for r in records) / n,
    }
    return mean_scores, per_sample, meta
