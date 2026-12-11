"""Build report/data/results.json from evaluation metrics."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from vtb.config import BenchmarkConfig
from vtb.eval.run import run_evaluation

DISCLAIMER = (
    "Research benchmark on public data. Not medical advice and not a prediction "
    "of vaccine efficacy or safety."
)

CLAIM_BOUNDARY = (
    "Tests whether a perturbation-response model, applied out-of-domain with a "
    "cytokine proxy for each vaccine, recovers day-1 differential expression in "
    "human blood after vaccination."
)

KNOWN_LIMITATIONS = [
    (
        "Out-of-domain use: the model was not trained on vaccines or on bulk blood. "
        "The cytokine proxy is a human-chosen approximation."
    ),
    (
        "Platform and cohort heterogeneity (microarray vs RNA-seq across cohorts): "
        "mitigated by within-cohort fold changes and rank metrics, not eliminated."
    ),
    (
        "Day-1 innate signature only. Adaptive immunity (antibody and T-cell responses) "
        "is out of scope."
    ),
    "No dose, route, or time-course modeling.",
    (
        "Training data of the model is skewed toward cancer cell lines and immune cells "
        "(per the authors)."
    ),
    (
        "Quantized or partial pilot runs are not equivalent to full-precision, "
        "full-scale evaluation."
    ),
    "Results describe this benchmark setup only and do not generalize to vaccine design decisions.",
]


def build_report_data(cfg: BenchmarkConfig) -> Path:
    """Compile evaluation outputs and metadata into ``report/data/results.json``."""
    eval_path = cfg.paths.metrics_dir / "evaluation_summary.json"
    if eval_path.exists():
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    else:
        eval_data = run_evaluation(cfg)

    report_payload = {
        "project": "vax-transfer-bench",
        "generated_at": datetime.now(UTC).isoformat(),
        "disclaimer": DISCLAIMER,
        "claim_boundary": CLAIM_BOUNDARY,
        "prediction_collapse_note": (
            "Under the shared pbmc_reference baseline context, Tier 1 (uniform 5-cytokine) "
            "prompts are identical across vaccines, so CellGemma acts as a fixed cytokine "
            "signature. Only cohort_prevax baseline context enables vaccine-specific "
            "predictions under Tier 1."
        ),
        "known_limitations": KNOWN_LIMITATIONS,
        "top_k_values": cfg.eval.top_k,
        "bootstrap_resamples": cfg.eval.bootstrap_resamples,
        "bootstrap_ci": cfg.eval.bootstrap_ci,
        **eval_data,
    }

    out_path = cfg.paths.report_data_file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return out_path
