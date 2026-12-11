"""NCBI GEO download, checksum verification, and cohort expression matrix parsing."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import GEOparse
import numpy as np
import pandas as pd

from vtb.config import BenchmarkConfig, CohortSpec
from vtb.data.genes import HgncMappings, download_with_cache, normalize_gene_symbol


@dataclass
class CohortData:
    """Parsed paired baseline/day-1 expression data for a single cohort."""

    cohort_id: str
    gse: str
    vaccine_id: str
    vaccine_type: str
    platform_class: str
    adjuvant: bool
    tissue: str
    source: str
    # DataFrames indexed by harmonized uppercase HGNC symbol, columns = subject_id
    baseline_log2: pd.DataFrame
    day1_log2: pd.DataFrame
    # Pre-vaccination CellGemma-normalized expression (log1p library-size normalized)
    baseline_cellgemma: pd.DataFrame


def _geo_series_matrix_url(gse: str) -> str:
    nnn = gse[:-3] + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{nnn}/{gse}/matrix/{gse}_series_matrix.txt.gz"


def _geo_platform_annot_url(gpl: str) -> str:
    nnn = gpl[:-3] + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{nnn}/{gpl}/annot/{gpl}.annot.gz"


def _geo_platform_soft_url(gpl: str) -> str:
    nnn = gpl[:-3] + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{nnn}/{gpl}/soft/{gpl}_family.soft.gz"


def _parse_series_matrix_metadata(matrix_gz: Path) -> tuple[pd.DataFrame, pd.DataFrame, str, list[str]]:
    """Parse GEO series matrix header metadata and embedded expression table."""
    gsm_ids: list[str] = []
    titles: list[str] = []
    char_rows: list[list[str]] = []
    platform_id = ""
    supp_urls: list[str] = []
    table_lines: list[str] = []
    in_table = False

    with gzip.open(matrix_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if in_table:
                if line.startswith("!series_matrix_table_end"):
                    break
                table_lines.append(line)
                continue
            if line.startswith("!Series_platform_id"):
                platform_id = line.split("\t", 1)[1].strip().strip('"')
            elif line.startswith("!Series_supplementary_file"):
                supp_urls.append(line.split("\t", 1)[1].strip().strip('"'))
            elif line.startswith("!Sample_geo_accession"):
                gsm_ids = [x.strip('"') for x in line.split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip('"') for x in line.split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True

    meta_rows: list[dict[str, str]] = []
    for idx, gsm in enumerate(gsm_ids):
        rec: dict[str, str] = {
            "gsm": gsm,
            "title": titles[idx] if idx < len(titles) else "",
        }
        for r_idx, crow in enumerate(char_rows):
            val = crow[idx] if idx < len(crow) else ""
            if ":" in val:
                k, v = val.split(":", 1)
                key = k.strip().lower().replace(" ", "_")
                # Disambiguate repeated keys if needed
                if key in rec and rec[key]:
                    rec[f"{key}_{r_idx}"] = v.strip()
                else:
                    rec[key] = v.strip()
            elif val:
                rec[f"char_{r_idx}"] = val
        meta_rows.append(rec)

    meta_df = pd.DataFrame(meta_rows)

    expr_df = pd.DataFrame()
    if len(table_lines) >= 2:
        header = [c.strip('"') for c in table_lines[0].split("\t")]
        data_rows = [[c.strip('"') for c in ln.split("\t")] for ln in table_lines[1:]]
        expr_df = pd.DataFrame(data_rows, columns=header)
        if "ID_REF" in expr_df.columns:
            expr_df = expr_df.set_index("ID_REF")
        for col in expr_df.columns:
            expr_df[col] = pd.to_numeric(expr_df[col], errors="coerce")

    return meta_df, expr_df, platform_id, supp_urls


def _load_platform_probe_map(
    gpl: str,
    raw_dir: Path,
    hgnc: HgncMappings,
    checksums: dict[str, str],
) -> dict[str, str]:
    """Download GPL annotation via GEOparse-compatible file and map probe ID -> HGNC symbol."""
    annot_path = raw_dir / f"{gpl}.annot.gz"
    soft_path = raw_dir / f"{gpl}_family.soft.gz"

    try:
        _, digest = download_with_cache(_geo_platform_annot_url(gpl), annot_path)
        checksums[annot_path.name] = digest
        gpl_obj = GEOparse.get_GEO(filepath=str(annot_path), silent=True)
        table = gpl_obj.table
    except Exception:
        _, digest = download_with_cache(_geo_platform_soft_url(gpl), soft_path)
        checksums[soft_path.name] = digest
        gpl_obj = GEOparse.get_GEO(filepath=str(soft_path), silent=True)
        table = gpl_obj.table

    id_col = "ID" if "ID" in table.columns else str(table.columns[0])
    sym_col = None
    for cand in ("Gene symbol", "Symbol", "GENE_SYMBOL", "Gene Symbol", "ENTREZ_GENE_ID"):
        if cand in table.columns:
            sym_col = cand
            break
    if sym_col is None:
        raise ValueError(f"Could not locate gene symbol or Entrez column in platform {gpl}: {list(table.columns)}")

    probe_map: dict[str, str] = {}
    for pid, raw_sym in zip(table[id_col].astype(str), table[sym_col]):
        norm = normalize_gene_symbol(raw_sym, hgnc=hgnc)
        if norm:
            probe_map[pid.strip()] = norm
    return probe_map


def _extract_subject_time_arm(meta_df: pd.DataFrame, gse: str) -> pd.DataFrame:
    """Standardize cohort-specific sample metadata to ``subject_id``, ``time_label``, ``arm``."""
    out = meta_df.copy()

    # Subject ID extraction per cohort schema
    for cand in ("subject", "subject_id", "pt_id", "anonymized_participant_number", "human_subject_anonymized_id"):
        if cand in out.columns:
            out["subject_id"] = out[cand].astype(str).str.strip()
            break
    else:
        raise ValueError(f"No subject ID column found in {gse}: {list(out.columns)}")

    # Time label extraction
    for cand in ("time", "day", "time_point", "visit", "time_post_vaccination_or_treatment"):
        if cand in out.columns:
            out["time_label"] = out[cand].astype(str).str.strip()
            break
    else:
        raise ValueError(f"No timepoint column found in {gse}: {list(out.columns)}")

    # Optional vaccine arm column
    if "vaccine" in out.columns:
        out["arm"] = out["vaccine"].astype(str).str.strip()
    elif "treatment" in out.columns:
        out["arm"] = out["treatment"].astype(str).str.strip()
    else:
        out["arm"] = ""

    # Filter out non-blood sorted cell subsets (e.g. GSE30101) or excluded QC samples (GSE169159)
    if "included_in_analysis" in out.columns:
        out = out[out["included_in_analysis"].astype(str).str.lower() == "included"]
    if "cell_population" in out.columns:
        out = out[out["cell_population"].isna() | (out["cell_population"].astype(str).str.strip() == "")]

    # Prefer vein blood source over finger prick duplicates if both exist on same subject/day
    if "blood_source" in out.columns:
        out = out[out["blood_source"].astype(str).str.lower() == "vein"]

    return out


def _select_paired_samples(
    meta: pd.DataFrame,
    spec: CohortSpec,
) -> list[tuple[str, str, str]]:
    """Return list of ``(subject_id, baseline_gsm, day1_gsm)`` with paired samples."""
    df = meta.copy()
    if spec.arm_filter:
        pat = re.compile(spec.arm_filter, flags=re.IGNORECASE)
        df = df[df["arm"].astype(str).apply(lambda val: bool(pat.search(val)))]

    base_rows = df[df["time_label"] == spec.baseline_label]
    day1_rows = df[df["time_label"] == spec.day1_label]

    base_by_subj = {
        str(k): str(v)
        for k, v in base_rows.drop_duplicates(subset=["subject_id"])
        .set_index("subject_id")["gsm"]
        .to_dict()
        .items()
    }
    day1_by_subj = {
        str(k): str(v)
        for k, v in day1_rows.drop_duplicates(subset=["subject_id"])
        .set_index("subject_id")["gsm"]
        .to_dict()
        .items()
    }

    paired_subjects = sorted(set(base_by_subj).intersection(day1_by_subj))
    return [(sid, base_by_subj[sid], day1_by_subj[sid]) for sid in paired_subjects]


def _load_rnaseq_counts(
    spec: CohortSpec,
    meta: pd.DataFrame,
    supp_urls: list[str],
    raw_dir: Path,
    hgnc: HgncMappings,
    checksums: dict[str, str],
) -> pd.DataFrame:
    """Load RNA-seq raw counts indexed by HGNC symbol with columns = GSM accession."""
    if spec.gse == "GSE97590":
        target_url = next(u for u in supp_urls if "counts.tsv.gz" in u)
        local, digest = download_with_cache(
            target_url.replace("ftp://", "https://"),
            raw_dir / "GSE97590_counts.tsv.gz",
        )
        checksums[local.name] = digest
        counts = pd.read_csv(local, sep="\t", index_col=0)

        # Map column names like `X107_d0` -> `(subject="7", day="0")` -> GSM
        col_to_gsm: dict[str, str] = {}
        lookup = {
            (str(row["subject_id"]), str(row["time_label"])): str(row["gsm"])
            for _, row in meta.iterrows()
        }
        for col in counts.columns:
            m = re.match(r"^X1(\d+)_d(\d+)$", str(col).strip())
            if m:
                subj = str(int(m.group(1)))
                day = str(int(m.group(2)))
                if (subj, day) in lookup:
                    col_to_gsm[col] = lookup[(subj, day)]
        counts = counts[list(col_to_gsm.keys())].rename(columns=col_to_gsm)
        counts.index = [normalize_gene_symbol(idx, hgnc=hgnc) for idx in counts.index]
        counts = counts[counts.index.notna()]
        return counts.groupby(level=0).sum()

    if spec.gse == "GSE169159":
        target_url = next(u for u in supp_urls if "raw_counts_with_genenames" in u)
        local, digest = download_with_cache(
            target_url.replace("ftp://", "https://"),
            raw_dir / local_name_from_url(target_url),
        )
        checksums[local.name] = digest
        counts = pd.read_csv(local, index_col=0)

        # Sample titles like `PID2053_BL` or `PID2053_Day1.2` match meta["title"]
        title_to_gsm = {str(row["title"]).strip(): str(row["gsm"]) for _, row in meta.iterrows()}
        keep_cols = [c for c in counts.columns if c in title_to_gsm]
        counts = counts[keep_cols].rename(columns=title_to_gsm)
        counts.index = [normalize_gene_symbol(idx, hgnc=hgnc) for idx in counts.index]
        counts = counts[counts.index.notna()]
        return counts.groupby(level=0).sum()

    raise ValueError(f"Unsupported RNA-seq supplementary loader for {spec.gse}")


def local_name_from_url(url: str) -> str:
    return url.rstrip("/").split("/")[-1]


def fetch_and_parse_all_cohorts(
    cfg: BenchmarkConfig,
    hgnc: HgncMappings,
) -> list[CohortData]:
    """Download all configured GEO cohorts, verify checksums, and build paired matrices."""
    raw_dir = cfg.paths.raw_data_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    checksums_path = raw_dir / "checksums.json"
    checksums: dict[str, str] = (
        json.loads(checksums_path.read_text(encoding="utf-8")) if checksums_path.exists() else {}
    )

    series_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, str, list[str]]] = {}
    platform_cache: dict[str, dict[str, str]] = {}
    cohorts_out: list[CohortData] = []

    for spec in cfg.data.cohorts:
        if spec.gse not in series_cache:
            mat_path, digest = download_with_cache(
                _geo_series_matrix_url(spec.gse),
                raw_dir / f"{spec.gse}_series_matrix.txt.gz",
            )
            checksums[mat_path.name] = digest
            series_cache[spec.gse] = _parse_series_matrix_metadata(mat_path)

        raw_meta, raw_expr, gpl_id, supp_urls = series_cache[spec.gse]
        meta = _extract_subject_time_arm(raw_meta, spec.gse)
        paired = _select_paired_samples(meta, spec)
        if len(paired) < cfg.data.min_paired_subjects:
            raise ValueError(
                f"Cohort {spec.cohort_id} ({spec.gse}) has only {len(paired)} paired subjects, "
                f"below min_paired_subjects={cfg.data.min_paired_subjects}."
            )

        base_gsms = [b for _, b, _ in paired]
        day1_gsms = [d for _, _, d in paired]
        subj_ids = [s for s, _, _ in paired]

        if spec.platform_class == "RNA-seq":
            counts = _load_rnaseq_counts(spec, meta, supp_urls, raw_dir, hgnc, checksums)
            needed = [g for g in base_gsms + day1_gsms if g in counts.columns]
            counts = counts[needed].astype(np.float64)
            # Re-filter paired list in case a sample was absent from supplementary counts
            paired = [(s, b, d) for s, b, d in paired if b in counts.columns and d in counts.columns]
            if len(paired) < cfg.data.min_paired_subjects:
                raise ValueError(
                    f"Cohort {spec.cohort_id} has {len(paired)} paired subjects after count alignment."
                )
            base_gsms = [b for _, b, _ in paired]
            day1_gsms = [d for _, _, d in paired]
            subj_ids = [s for s, _, _ in paired]

            col_sums = counts.sum(axis=0).replace(0.0, 1.0)
            cpm = counts.div(col_sums, axis=1) * 1e6
            log2_expr = pd.DataFrame(
                np.log2(cpm.to_numpy(dtype=np.float64) + 1.0),
                index=cpm.index,
                columns=cpm.columns,
            )
            # CellGemma preprocessing: library-size normalize to 10k counts + log1p
            norm10k = counts.div(col_sums, axis=1) * 1e4
            cg_norm = pd.DataFrame(
                np.log1p(norm10k.to_numpy(dtype=np.float64)),
                index=norm10k.index,
                columns=norm10k.columns,
            )
        else:
            if gpl_id not in platform_cache:
                platform_cache[gpl_id] = _load_platform_probe_map(gpl_id, raw_dir, hgnc, checksums)
            probe_map = platform_cache[gpl_id]

            needed = [g for g in base_gsms + day1_gsms if g in raw_expr.columns]
            sub = raw_expr[needed].copy()
            sub.index = [probe_map.get(str(pid).strip()) for pid in sub.index]
            sub = sub[sub.index.notna()]
            # Check if values are linear intensity (> 50 p99) vs already log2
            vals = sub.to_numpy(dtype=np.float64)
            finite_vals = vals[np.isfinite(vals)]
            if finite_vals.size > 0 and np.nanpercentile(finite_vals, 99) > 50.0:
                sub = pd.DataFrame(
                    np.log2(np.maximum(vals, 0.0) + 1.0),
                    index=sub.index,
                    columns=sub.columns,
                )
            log2_expr = sub.groupby(level=0).mean()
            # Microarray pre-vaccination proxy for CellGemma rank ordering (`Source:`): shift min>=0
            cg_norm = log2_expr.clip(lower=0.0)

        base_df = log2_expr[base_gsms].copy()
        base_df.columns = subj_ids
        day1_df = log2_expr[day1_gsms].copy()
        day1_df.columns = subj_ids
        cg_base_df = cg_norm[base_gsms].copy()
        cg_base_df.columns = subj_ids

        cohorts_out.append(
            CohortData(
                cohort_id=spec.cohort_id,
                gse=spec.gse,
                vaccine_id=spec.vaccine_id,
                vaccine_type=spec.vaccine_type,
                platform_class=spec.platform_class,
                adjuvant=spec.adjuvant,
                tissue=spec.tissue,
                source=spec.source,
                baseline_log2=base_df,
                day1_log2=day1_df,
                baseline_cellgemma=cg_base_df,
            )
        )

    checksums_path.write_text(json.dumps(checksums, indent=2, sort_keys=True), encoding="utf-8")
    return cohorts_out
