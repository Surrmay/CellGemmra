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
