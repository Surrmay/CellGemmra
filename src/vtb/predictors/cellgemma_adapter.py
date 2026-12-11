"""CPU-only CellGemma prompt builder and output parser per google/cellgemma-e4b model card."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from vtb.predictors.base import GeneScores

MODEL_ID = "google/cellgemma-e4b"

# Exact word-for-word preamble from the google/cellgemma-e4b model card.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def fetch_hf_json_asset(
    filename: str,
    dest_dir: Path,
    model_id: str = MODEL_ID,
    timeout: int = 60,
) -> dict:
    """Download and cache a JSON asset from the Hugging Face model repo without torch."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_path = dest_dir / filename.replace("/", "__")
    if not local_path.exists():
        url = f"https://huggingface.co/{model_id}/resolve/main/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "vax-transfer-bench/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            local_path.write_bytes(resp.read())
    return dict(json.loads(local_path.read_text(encoding="utf-8")))


def format_cytokine_perturbation(
    cytokines: Iterable[str],
    kg_sentences: dict[str, str],
) -> str:
    """Format single or combinatorial cytokine perturbations per model card Best Practices §4.

    Each cytokine is written as its uppercase gene symbol followed by its
    knowledge-graph sentence from ``kg_sentences.json`` (which already starts
    with ``<GENE>\\n...``). Multiple cytokines are written one after another.
    """
    blocks: list[str] = []
    for raw_gene in cytokines:
        gene = raw_gene.strip().upper()
        if gene not in kg_sentences:
            raise KeyError(f"Cytokine {gene!r} not found in CellGemma kg_sentences.json")
        sentence = kg_sentences[gene].strip()
        if not sentence.startswith(gene):
            sentence = f"{gene}\n{sentence}"
        blocks.append(sentence)
    if not blocks:
        raise ValueError("At least one cytokine must be provided to format_cytokine_perturbation.")
    return "\n\n".join(blocks)


def top_genes(
    expression: dict[str, float],
    k: int = 1000,
) -> str:
    """Return top-k positively expressed uppercase gene symbols, highest first."""
    positive = [(float(val), gene.upper()) for gene, val in expression.items() if float(val) > 0.0]
    # Deterministic descending sort by expression, ascending tie-break by symbol
    positive.sort(key=lambda item: (-item[0], item[1]))
    return " ".join(gene for _, gene in positive[:k])


def compute_mean_global_baseline(
    control_expression: dict[str, float],
    mean_delta_global: dict[str, float] | None,
) -> dict[str, float]:
    """Compute ``max(0.0, control + mean_delta_global)`` per model card."""
    if not mean_delta_global:
        return {g.upper(): max(0.0, float(v)) for g, v in control_expression.items()}
    deltas_upper = {g.upper(): float(v) for g, v in mean_delta_global.items()}
    return {
        g.upper(): max(0.0, float(v) + deltas_upper.get(g.upper(), 0.0))
        for g, v in control_expression.items()
    }


def build_prompt(
    perturbation_text: str,
    control_expression: dict[str, float],
    mean_delta_global: dict[str, float] | None = None,
    top_k: int = 1000,
) -> str:
    """Construct the exact inner prompt expected by google/cellgemma-e4b."""
    source_str = top_genes(control_expression, k=top_k)
    mean_global = compute_mean_global_baseline(control_expression, mean_delta_global)
    mean_global_str = top_genes(mean_global, k=top_k)
    return (
        f"{PREAMBLE}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {source_str}\n\n"
        f"Mean Global prediction: {mean_global_str}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Wrap inner prompt in the Gemma 4 turn format (`add_special_tokens=False`)."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def parse_gene_list(
    text: str,
    valid_genes: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Parse ``+GENE`` / ``-GENE`` ranked residual outputs, preserving order."""
    up: list[str] = []
    down: list[str] = []
    seen_up: set[str] = set()
    seen_down: set[str] = set()
    valid_upper = {g.upper() for g in valid_genes} if valid_genes is not None else None

    for raw_tok in text.split():
        tok = raw_tok.strip().rstrip(",.;:")
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            continue
        gene = tok[1:].upper()
        if not gene or not any(ch.isalpha() for ch in gene):
            continue
        if valid_upper is not None and gene not in valid_upper:
            continue
        if tok[0] == "+":
            if gene not in seen_up:
                seen_up.add(gene)
                up.append(gene)
        else:
            if gene not in seen_down:
                seen_down.add(gene)
                down.append(gene)

    return up, down


def ranked_genes_to_scores(
    up: list[str],
    down: list[str],
    gene_universe: Iterable[str],
) -> GeneScores:
    """Convert ranked +GENE/-GENE residual lists to signed scores via reciprocal rank.

    Bypasses dataset-specific ExpressionDecoder MLPs (per Section 7).
    Earlier tokens have larger magnitude: ``+1 / (1 + rank)`` for upregulated
    and ``-1 / (1 + rank)`` for downregulated; unmentioned genes get ``0.0``.
    If a gene appears in both lists (rare malformed output), the earlier rank wins.
    """
    universe_list = [g.upper() for g in gene_universe]
    scores: GeneScores = {g: 0.0 for g in universe_list}
    rank_pos: dict[str, int] = {}

    for rank, gene in enumerate(up):
        if gene in scores:
            scores[gene] = 1.0 / (1.0 + rank)
            rank_pos[gene] = rank

    for rank, gene in enumerate(down):
        if gene in scores and (gene not in rank_pos or rank < rank_pos[gene]):
            scores[gene] = -1.0 / (1.0 + rank)

    return scores
