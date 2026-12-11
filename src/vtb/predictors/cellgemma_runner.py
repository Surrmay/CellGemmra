"""GPU-only CellGemma inference runner (requires `[gpu]` extra and `prereg-v1` tag)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

from vtb.config import BenchmarkConfig, load_proxy_mappings
from vtb.predictors.base import Condition
from vtb.predictors.cache import (
    PredictionCacheRecord,
    SamplingSettings,
    append_cache_record,
    cache_file_for_condition,
    existing_sample_keys,
    hash_prompt,
    load_cache_records,
)
from vtb.predictors.cellgemma_adapter import (
    build_prompt,
    fetch_hf_json_asset,
    format_cytokine_perturbation,
    parse_gene_list,
    ranked_genes_to_scores,
    wrap_gemma4_turn,
)


def verify_git_tag_exists(tag_name: str, repo_root: Path = Path(".")) -> None:
    """Refuse GPU inference if the required pre-registration git tag is missing."""
    try:
        out = subprocess.check_output(
            ["git", "tag", "--list", tag_name],
            cwd=repo_root,
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        raise RuntimeError(
            f"Could not verify git tag {tag_name!r}; ensure git is initialized."
        ) from exc
    if out != tag_name:
        raise RuntimeError(
            f"Pre-registration git tag {tag_name!r} is missing. "
            "Commit docs/PREREGISTRATION.md and configs/proxy_mappings.yaml, "
            f"then run `git tag {tag_name}` before running CellGemma inference."
        )


def run_cellgemma_conditions(
    cfg: BenchmarkConfig,
    conditions: Iterable[Condition],
    max_conditions: int | None = None,
    repo_root: Path = Path("."),
) -> int:
    """Run CellGemma inference on GPU, caching each sample atomically to JSONL."""
    verify_git_tag_exists(cfg.cellgemma.require_prereg_tag, repo_root=repo_root)

    try:
        import torch
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "GPU dependencies not installed. Install with `uv sync --extra gpu`."
        ) from exc

    kg_sentences = fetch_hf_json_asset(
        "kg_sentences.json", cfg.paths.raw_data_dir / "cellgemma", cfg.cellgemma.model_id
    )
    mean_delta_global = fetch_hf_json_asset(
        f"decoders/{cfg.cellgemma.decoder_mean_delta}/mean_delta_global.json",
        cfg.paths.raw_data_dir / "cellgemma",
        cfg.cellgemma.model_id,
    )

    # Resolve model revision SHA for cache provenance
    revision = "main"
    try:
        info = HfApi().model_info(cfg.cellgemma.model_id)
        if info.sha:
            revision = info.sha
    except Exception:
        pass

    tokenizer = AutoTokenizer.from_pretrained(cfg.cellgemma.model_id)
    load_kwargs: dict = {"device_map": "auto"}
    if cfg.cellgemma.quantization == "8bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif cfg.cellgemma.quantization == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(cfg.cellgemma.model_id, **load_kwargs).eval()
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [tok for tok in (tokenizer.eos_token_id, eot_id) if tok is not None and tok >= 0]

    model_slug = (
        f"{cfg.cellgemma.model_id}__{cfg.cellgemma.quantization}"
        if cfg.cellgemma.quantization != "none"
        else cfg.cellgemma.model_id
    )

    written = 0
    processed_conditions = 0
    for cond in conditions:
        if max_conditions is not None and processed_conditions >= max_conditions:
            break
        processed_conditions += 1

        pert_text = format_cytokine_perturbation(cond.cytokines, kg_sentences)
        inner_prompt = build_prompt(
            perturbation_text=pert_text,
            control_expression=cond.baseline_expression,
            mean_delta_global=mean_delta_global,
            top_k=cfg.cellgemma.top_source_genes,
        )
        wrapped = wrap_gemma4_turn(inner_prompt)
        p_hash = hash_prompt(wrapped)

        cache_path = cache_file_for_condition(
            cfg.paths.predictions_dir, model_slug, cond.condition_id
        )
        existing = existing_sample_keys(load_cache_records(cache_path))

        for sample_idx in range(cfg.cellgemma.n_samples):
            key = (p_hash, sample_idx, cfg.cellgemma.quantization)
            if key in existing:
                continue

            sample_seed = cfg.seed + sample_idx
            torch.manual_seed(sample_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(sample_seed)

            inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(
                model.device
            )
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=cfg.cellgemma.max_new_tokens,
                    do_sample=cfg.cellgemma.temperature > 0.0,
                    temperature=max(cfg.cellgemma.temperature, 1e-5),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_ids,
                )
            gen_ids = outputs[0, inputs["input_ids"].shape[1] :]
            raw_output = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            valid = set(cond.gene_universe) if cond.gene_universe else None
            up, down = parse_gene_list(raw_output, valid_genes=valid)
            scores = ranked_genes_to_scores(up, down, cond.gene_universe or (up + down))
            # Store only non-zero entries in cache to keep committed JSONL compact
            sparse_scores = {g: round(v, 6) for g, v in scores.items() if v != 0.0}

            record = PredictionCacheRecord(
                condition_id=cond.condition_id,
                vaccine_id=cond.vaccine_id,
                proxy_id=cond.proxy_id or "",
                proxy_tier=cond.proxy_tier or "",
                cytokines=list(cond.cytokines),
                baseline_context=cond.baseline_context,
                sample_idx=sample_idx,
                prompt_hash=p_hash,
                model_id=cfg.cellgemma.model_id,
                model_revision=revision,
                quantization=cfg.cellgemma.quantization,
                sampling=SamplingSettings(
                    do_sample=cfg.cellgemma.temperature > 0.0,
                    temperature=cfg.cellgemma.temperature,
                    max_new_tokens=cfg.cellgemma.max_new_tokens,
                ),
                seed=sample_seed,
                raw_output=raw_output,
                parsed_scores=sparse_scores,
                n_up=len(up),
                n_down=len(down),
            )
            append_cache_record(cache_path, record)
            written += 1

    return written


def build_pilot_conditions(
    cfg: BenchmarkConfig,
    cohort_baselines: dict[str, dict[str, float]],
    pbmc_reference: dict[str, float],
    gene_universe: tuple[str, ...],
) -> list[Condition]:
    """Expand pre-registered proxy mappings x baseline contexts into CellGemma Conditions."""
    mappings = load_proxy_mappings(cfg.paths.proxy_mappings_file)
    active = mappings.active_vaccines()
    conditions: list[Condition] = []

    contexts: list[tuple[str, dict[str, float]]] = []
    for vac_id, vac_spec in active.items():
        # Tier 1 uniform + Tier 2 secondary + Tier 3 alternatives
        proxy_list: list[tuple[str, str, tuple[str, ...]]] = [
            (
                mappings.uniform_primary.id,
                "primary_uniform",
                tuple(mappings.uniform_primary.cytokines),
            )
        ]
        for p in vac_spec.proxies:
            proxy_list.append((p.id, p.tier, tuple(p.cytokines)))

        vac_baseline = cohort_baselines.get(vac_id, pbmc_reference)
        contexts = [("cohort_prevax", vac_baseline), ("pbmc_reference", pbmc_reference)]

        for ctx_name, ctx_expr in contexts:
            for proxy_id, tier, cytokines in proxy_list:
                cond_id = f"{vac_id}__{proxy_id}__{ctx_name}"
                conditions.append(
                    Condition(
                        condition_id=cond_id,
                        vaccine_id=vac_id,
                        vaccine_type=vac_spec.vaccine_type,
                        adjuvant=vac_spec.adjuvant.lower() not in ("none", ""),
                        gene_universe=gene_universe,
                        baseline_context=ctx_name,
                        baseline_expression=ctx_expr,
                        proxy_id=proxy_id,
                        proxy_tier=tier,
                        cytokines=cytokines,
                    )
                )
    return conditions
