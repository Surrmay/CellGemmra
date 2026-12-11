"""Gene symbol harmonization, HGNC mapping, MSigDB Hallmark retrieval, and gene universe."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_GENE_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-\.]*$")
_BAD_SYMBOLS = {"", "NA", "NAN", "NONE", "NULL", "---", "UNKNOWN"}

HGNC_TSV_URL = (
    "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
)


@dataclass(frozen=True)
class HgncMappings:
    """Lookup tables derived from HGNC complete set (protein-coding genes)."""

    protein_coding_symbols: frozenset[str]
    alias_to_symbol: dict[str, str]
    ensembl_to_symbol: dict[str, str]
    entrez_to_symbol: dict[str, str]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_cache(url: str, dest: Path, timeout: int = 120) -> tuple[Path, str]:
    """Download a file if absent and return ``(path, sha256)``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "vax-transfer-bench/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dest.write_bytes(resp.read())
    return dest, sha256_file(dest)


def fetch_hgnc_mappings(raw_dir: Path, url: str = HGNC_TSV_URL) -> tuple[HgncMappings, str]:
    """Download/load HGNC complete set and build canonical protein-coding symbol maps."""
    tsv_path, digest = download_with_cache(url, raw_dir / "hgnc_complete_set.tsv")

    protein_coding: set[str] = set()
    ensembl_map: dict[str, str] = {}
    entrez_map: dict[str, str] = {}
    alias_candidates: dict[str, set[str]] = {}

    csv.field_size_limit(10_000_000)
    with tsv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row.get("status") != "Approved":
                continue
            if row.get("locus_group") != "protein-coding gene":
                continue
            sym = (row.get("symbol") or "").strip().upper()
            if not sym:
                continue
            protein_coding.add(sym)

            ens = (row.get("ensembl_gene_id") or "").strip().upper()
            if ens:
                ensembl_map[ens] = sym

            entrez = (row.get("entrez_id") or "").strip()
            if entrez.isdigit():
                entrez_map[entrez] = sym

            for field in ("prev_symbol", "alias_symbol"):
                raw_aliases = row.get(field) or ""
                for tok in raw_aliases.split("|"):
                    alias = tok.strip().strip('"').upper()
                    if alias and alias not in protein_coding:
                        alias_candidates.setdefault(alias, set()).add(sym)

    # Keep only unambiguous aliases and never override an approved symbol.
    alias_to_symbol = {
        alias: next(iter(targets))
        for alias, targets in alias_candidates.items()
        if len(targets) == 1 and alias not in protein_coding
    }

    return (
        HgncMappings(
            protein_coding_symbols=frozenset(protein_coding),
            alias_to_symbol=alias_to_symbol,
            ensembl_to_symbol=ensembl_map,
            entrez_to_symbol=entrez_map,
        ),
        digest,
    )


def normalize_gene_symbol(
    raw: object,
    hgnc: HgncMappings | None = None,
) -> str | None:
    """Harmonize a raw probe/gene annotation string to an uppercase HGNC symbol.

    Returns ``None`` when the annotation is empty, unmapped, or ambiguous across
    distinct genes (e.g. ``GENE1 /// GENE2``). If ``hgnc`` is provided, restricts
    to canonical protein-coding symbols (resolving unambiguous aliases/IDs).
    """
    if raw is None:
        return None
    text = str(raw).strip().strip('"').strip("'")
    if not text or text.upper() in _BAD_SYMBOLS:
        return None

    parts = [p.strip().upper() for p in re.split(r"\s*(?:///|;|,|\|)\s*", text) if p.strip()]
    resolved: list[str] = []
    for part in parts:
        if part in _BAD_SYMBOLS:
            continue
        if hgnc is not None:
            if part in hgnc.protein_coding_symbols:
                cand = part
            elif part in hgnc.ensembl_to_symbol:
                cand = hgnc.ensembl_to_symbol[part]
            elif part in hgnc.entrez_to_symbol:
                cand = hgnc.entrez_to_symbol[part]
            elif part in hgnc.alias_to_symbol:
                cand = hgnc.alias_to_symbol[part]
            else:
                continue
        else:
            if part.isdigit():
                continue
            cand = part
        if cand not in resolved:
            resolved.append(cand)

    if len(resolved) != 1:
        return None

    sym = resolved[0]
    if not _GENE_RE.match(sym):
        return None
    return sym


def compute_intersection_universe(gene_lists: Iterable[Iterable[str]]) -> list[str]:
    """Return sorted intersection of harmonized gene symbols across cohorts."""
    sets = [set(g for g in gl if g) for gl in gene_lists]
    if not sets:
        return []
    shared = sets[0].intersection(*sets[1:])
    return sorted(shared)


def fetch_hallmark_ifna_genes(
    url: str,
    raw_dir: Path,
    hgnc: HgncMappings | None = None,
    timeout: int = 30,
) -> tuple[list[str], str]:
    """Download MSigDB Hallmark gene sets at runtime and extract IFN-alpha genes.

    Does not vendor MSigDB files in the repository; caches under ``raw_dir``.
    Returns ``(sorted_genes, sha256)``.
    """
    target, digest = download_with_cache(url, raw_dir / "MSigDB_Hallmark_2020.gmt", timeout=timeout)

    genes: list[str] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if cols and cols[0].strip().upper() in {
            "HALLMARK_INTERFERON_ALPHA_RESPONSE",
            "INTERFERON ALPHA RESPONSE",
        }:
            for raw_sym in cols[1:]:
                sym_token = raw_sym.split(",")[0].strip()
                norm = normalize_gene_symbol(sym_token, hgnc=hgnc)
                if norm:
                    genes.append(norm)
            break

    if not genes:
        raise ValueError(
            "HALLMARK_INTERFERON_ALPHA_RESPONSE not found in downloaded gene-set file."
        )

    manifest_path = raw_dir / "gene_sets_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "hallmark_ifna": {
                    "url": url,
                    "file": str(target.name),
                    "sha256": digest,
                    "n_genes": len(set(genes)),
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return sorted(set(genes)), digest
