# Architecture & Design Decisions

All non-Section-14 decisions are recorded here with dates and rationale.

## 2026-12-12 — Initial Setup & Verification Adaptations

1. **Data Source (V6): Open GEO Cohorts via `GEOparse` instead of ImmuneSpace**
   - *Context:* ImmuneSpace requires account registration/login and `ImmuneSpaceR` (R tooling); the Figshare snapshot (`10.6084/m9.figshare.17096978`) is a 4.25 GB `.rds` bundle with unspecified license metadata in the API.
   - *Decision:* Fetch public human vaccination blood transcriptome cohorts directly from NCBI GEO using `GEOparse`, which is anonymous, cross-platform, and lightweight on CPU. ImmuneSpace credentials are not required for v1.

2. **Model Access (V8): Ungated Repo**
   - *Context:* `google/cellgemma-e4b` has `"gated": false` on Hugging Face.
   - *Decision:* No HF token prompt or auth gating is needed in `cellgemma_runner.py` or `kaggle_pilot.ipynb`.

3. **CellGemma Prompt Construction & Reference Contexts (V2, V3)**
   - *Context:* The model card specifies `Source:` (top 1,000 expressed genes) and `Mean Global prediction:` (top 1,000 genes of `max(0, control + mean_delta_global)`), and outputs ranked residual DEGs (`+GENE` / `-GENE`) relative to `Mean Global prediction:`. However, `controls_sample.json` in `google/cellgemma-e4b` only contains `tahoe` and `k562`, NOT `parse` or `dong`.
   - *Decision:*
     - Support both configurable baseline expression contexts as required by Section 7:
       - `(a) cohort_prevax`: the vaccine cohort's own pre-vaccination (day-0) mean expression (log1p-normalized, protein-coding genes).
       - `(b) pbmc_reference`: pooled pre-vaccination PBMC reference expression across the benchmark's PBMC cohorts (explicitly documenting in `PREREGISTRATION.md` and `REPORT` that `controls_sample.json` omitted `parse`/`dong` controls, and logging the distribution-shift risk for both options).
     - For `Mean Global prediction:`, support using `decoders/parse/mean_delta_global.json` (which is present in the HF repo and matches cytokine-stimulated human PBMCs) as well as a documented `zero_shift` ablation if tested, and pin the exact choice in `PREREGISTRATION.md` before `prereg-v1`.
     - Convert CellGemma's ranked `+GENE` / `-GENE` output directly to `GeneScores` without using any `ExpressionDecoder` MLP, using a fixed, pre-registered reciprocal/linear rank weighting formula (to be finalized in `docs/PREREGISTRATION.md` prior to `prereg-v1`).

4. **MSigDB Hallmark Gene Set Retrieval**
   - *Context:* Section 4 specifies not vendoring MSigDB Hallmark Interferon Alpha/Gamma Response and checking the license.
   - *Decision:* Download `HALLMARK_INTERFERON_ALPHA_RESPONSE` at runtime (cached under `data/raw/`, gitignored) from a public mirror/API or MSigDB GMT endpoint with checksum logging and document the CC BY 4.0 / MSigDB research license in `DATA_SOURCES.md`.

5. **Package & CLI Entrypoint**
   - *Decision:* Standard `src/vtb` package layout with `pyproject.toml`, `hatchling` (or `setuptools`) build backend, `typer` CLI registered as `vtb = "vtb.cli:app"`, runnable cross-platform via `uv run vtb <command>`.

6. **Cohort Inclusion Rule & Pre-registered Three-Tier Proxy Design (2026-12-12)**
   - *Cohort inclusion rule (fixed before inspecting expression results):* Include open NCBI GEO human blood/PBMC vaccination cohorts with `>= 10` subjects having paired pre-vaccination (day 0 / baseline) and day 1 (18–36h post-vaccination) samples, excluding sorted cell subsets, saline placebos, and ex-vivo restimulations.
   - *Cohorts included:* `TIV` (`GSE48018`, `GSE48023`, `GSE74813`, `GSE48762`), `Pneumovax23` (`GSE48762`), `Zostavax` (`GSE79396`), `RTS,S/AS01` (`GSE89292` RRR arm only, Dose 1 Day 1 vs Pre), `rVSV-ZEBOV` (`GSE97590`), `MRKAd5/HIV` (`GSE22768`, 000hr vs 024hr), `BNT162b2_dose1` (`GSE169159`, BL vs Day1), and `BNT162b2_dose2` (`GSE169159`, Day21 pre-boost vs Day22 1d post-boost; external to 2022 HIPC IS2).
   - *Cohorts excluded by rule:* `YF17D` (`GSE13485`, n=6 paired D0+D1), `LAIV` (`GSE29615`, D0/D3/D7 only), `MCV4`/`MPSV4` (`GSE52245`, D0/D3/D7 only), `MVA85A` (`GSE40719`, D0/D2/D7 only), `Twinrix` (`GSE65834`, pre-vax only).
   - *Three proxy tiers to prevent outcome leakage:*
     - **Tier 1 (Primary):** Uniform 5-cytokine panel (`IFNA1`, `IFNB1`, `IFNG`, `IL6`, `TNF`) applied identically to every vaccine (combinatorial perturbation format verified in model card Best Practices §4).
     - **Tier 2 (Secondary):** Vaccine-specific primary cytokine proxy verified against primary publications.
     - **Tier 3 (Upper bound only):** Per-vaccine best score across pre-registered alternatives, explicitly labeled optimistic.
   - *Prediction-collapse disclosure:* Under `pbmc_reference` context, Tier 1 produces identical predictions across all vaccines (acting as a fixed cytokine signature); only `cohort_prevax` context yields vaccine-specific predictions under Tier 1. Both contexts are evaluated and disclosed.

7. **Deterministic Score Conversion & Fallback Handling**
   - *CellGemma rank-to-score conversion:* Because `ExpressionDecoder` MLPs are assay-specific and excluded per Section 7, CellGemma's ranked `+GENE` / `-GENE` output list is converted deterministically to `GeneScores` via reciprocal-rank decay: `score(g) = +1 / (1 + rank_idx)` for `+GENE` and `-1 / (1 + rank_idx)` for `-GENE` (first occurrence retained if a gene repeats; `0.0` for unmentioned genes).
   - *Mean Global prediction:* Uses `decoders/parse/mean_delta_global.json` (human PBMC cytokine screen) as the default mean-shift baseline in `build_prompt`.

