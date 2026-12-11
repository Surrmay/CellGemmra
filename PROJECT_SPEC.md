# vax-transfer-bench: Project Spec for Coding Agents

Place this file at the repo root. It may also be copied to `AGENTS.md` or `CLAUDE.md`.
It is the single source of truth. Read all of it before writing any code.

---

## 0. Operating rules (read first)

1. **Never fabricate results.** Every number in the README, report, or tests-as-expected-values must come from a real run of the code. If a run is not possible in your environment, say so and leave a clearly marked placeholder. Do not invent metrics, p-values, or "example results".
2. **Verify before building.** Items tagged `VERIFY` are facts the author could not confirm. Check them against the primary source (model card, dataset page) before depending on them. If a `VERIFY` item turns out false, adapt the design and record the change in `docs/DECISIONS.md`.
3. **Ask the human only for items in Section 14.** Everything else: decide, document in `docs/DECISIONS.md`, and proceed.
4. **No clinical claims.** This is a research benchmark. Never write that the project predicts vaccine efficacy, safety, or patient outcomes. Include the disclaimer in Section 12 wherever results are shown.
5. **Cross-platform.** The author's OS is unknown. Use `pathlib`, avoid bash-only scripts, and make every task runnable as `uv run vtb <command>`.
6. **Commit small and often**, with conventional-commit messages.

---

## 1. What this project is

**Question:** Do open perturbation-response models, specifically **CellGemma** (Google DeepMind, released 2026-12-01), predict the *early innate blood response to vaccination* better than simple baselines?

**Why it is worth building:** Existing perturbation benchmarks evaluate cell-line genetic and chemical perturbations. None known to the author test transfer to human in-vivo vaccine responses (quick search, not exhaustive). CellGemma is days old and has no independent evaluation known to the author. Prior benchmarks report that simple linear baselines often match complex models, so the baselines in this project are the bar to clear, not a formality.

**Deliverable:** an installable Python package + CLI, a reproducible evaluation, cached model predictions, and a static HTML report. A negative result (CellGemma does not beat baselines) is a valid, publishable outcome. Do not tune the setup to make the model look good.

**Claim boundary (use this wording in the README):** "Tests whether a perturbation-response model, applied out-of-domain with a cytokine proxy for each vaccine, recovers day-1 differential expression in human blood after vaccination."

---

## 2. Facts to verify first

| # | Claim (from author's notes) | Verify at |
|---|---|---|
| V1 | Model weights: `google/cellgemma-e4b` on Hugging Face, Apache 2.0, ~8B parameters, BF16 (~16 GB) | The model card |
| V2 | The model card documents the exact input format: baseline expression context, perturbation specified by name (cytokines by gene name plus a knowledge-graph sentence), generated gene-list output, up to ~8192 generated tokens | The model card and the technical report |
| V3 | Expression decoders are dataset-specific (`parse`, `dong` named) and do not transfer across assays or normalizations | The model card |
| V4 | Immune Signatures Data Resource: 53 cohorts, 24 vaccines, 1,405 participants, 4,795 transcriptome samples, available via ImmuneSpace / ImmPort / GEO | The data resource paper and ImmuneSpace |
| V5 | Most vaccines show an innate signature at day 1 and a plasmablast signature at day 7 | The published immune-signatures literature |
| V6 | Whether ImmuneSpace needs a login or R tooling. GEO is open | Try anonymous access |
| V7 | Whether the model fits on free Kaggle GPUs (author believes 2x T4 is offered), and Kaggle's current GPU quota | Kaggle docs |
| V8 | Whether the model repo is gated (requires accepting terms or a token) | The model card |

Record outcomes of V1 to V8 in `docs/VERIFICATION.md` with links and dates. Do this before writing any model or data code.

---

## 3. Hard constraints

- **The author has no local GPU.** All local code (data pipeline, baselines, evaluation, report) must run on a CPU laptop in minutes, not hours.
- **Model inference runs only in a free cloud notebook (Kaggle).** It is isolated behind one interface and its outputs are cached to disk (Section 7). Everyone else reproduces the evaluation from the cache without a GPU.
- **Public, de-identified data only.** Do not commit raw datasets. Commit download scripts, checksums, and derived small tables only if the data license permits. Record each source's license in `DATA_SOURCES.md`.
- **Out of scope:** training or fine-tuning any model, building a new foundation model, clinical or patient-facing features, a backend server, user accounts.

---

## 4. Tech stack

**Core (CPU):**
- Python >= 3.11, managed with **uv** (`pyproject.toml`, `uv.lock` committed)
- `pandas`, `numpy`, `scipy`, `scikit-learn` (ridge baseline), `pyarrow`
- `pydantic` v2 (config and schemas), `typer` (CLI), `pyyaml`
- `GEOparse` for GEO retrieval (add ImmuneSpace access only if V6 allows)
- Gene sets: MSigDB Hallmark Interferon Alpha/Gamma Response (check the license, download at runtime, do not vendor)

**Optional extra `[gpu]`:** `torch`, `transformers`, `accelerate`, `bitsandbytes` (quantized fallback only, always labeled as such in results)

**Quality:** `pytest`, `pytest-cov`, `ruff` (lint + format), `mypy` (non-strict), `pre-commit`

**CI:** GitHub Actions on Linux, plus a Windows job for the CLI smoke test. Steps: lint, test, build the report from a small committed fixture. Deploy the report to GitHub Pages.

**Report UI:** static site, vanilla JS + CSS, one vendored chart library (pick one of Observable Plot, Chart.js, or uPlot; vendor the file, no CDN). No framework, no bundler, no backend. See Section 12.

**Licenses:** code MIT. Document the model's Apache 2.0 license and each dataset's license separately.

---

## 5. Repository layout

```
vax-transfer-bench/
  PROJECT_SPEC.md
  README.md
  DATA_SOURCES.md
  LICENSE
  pyproject.toml
  uv.lock
  configs/
    default.yaml
    proxy_mappings.yaml        # pre-registered (Section 9)
  docs/
    VERIFICATION.md
    DECISIONS.md
    PREREGISTRATION.md
  src/vtb/
    cli.py
    config.py
    data/
      geo.py                   # download + parse
      signatures.py            # pre/post fold-change, per-vaccine signature
      genes.py                 # symbol harmonization, shared gene universe
    predictors/
      base.py                  # Predictor protocol
      baselines.py
      cellgemma_adapter.py     # prompt building + output parsing, no GPU code
      cellgemma_runner.py      # GPU inference, imported only with [gpu] extra
      cache.py                 # JSONL prediction cache
    eval/
      metrics.py
      splits.py                # leave-one-vaccine-out
      bootstrap.py
      run.py
    report/
      build.py                 # results -> report/data/results.json
  notebooks/
    kaggle_pilot.ipynb         # thin wrapper only, logic lives in src/
  results/
    predictions/               # cached model outputs (committed, small)
    metrics/                   # derived tables
  report/
    index.html
    assets/ (css, js, vendored chart lib)
    data/results.json
  tests/
    fixtures/                  # tiny synthetic data, clearly labeled synthetic
```

---

## 6. Data layer

**Source:** public post-vaccination human blood transcriptomes (V4). Prefer GEO for v1 because it is open. Add ImmuneSpace only if V6 confirms easy access.

**Per-vaccine signature (primary target):**
1. For each subject, compute log2 fold change of each gene at **day 1** (tolerance window per cohort, document it) vs that subject's own pre-vaccination sample. Skip subjects missing either sample.
2. Compute fold changes **within cohort** so platform and batch effects cancel as much as possible. Do not merge raw expression across cohorts.
3. Average across subjects to get one signature per vaccine (or per vaccine-cohort, keep both).
4. Harmonize to HGNC symbols. Evaluate on the **intersection gene universe** across all cohorts used. Log the gene count.
5. Because platforms mix microarray and RNA-seq, **rank-based metrics are primary** (Section 8). Correlation on raw fold changes is secondary.

**Do not use day-7 or later timepoints** as a prediction target. The day-7 plasmablast signature is adaptive immunity, which this model class is not expected to capture. It may appear in a descriptive appendix only.

Output: `data/processed/signatures.parquet` (gitignored) and a small derived table in `results/metrics/` if licensing allows.

---

## 7. Predictors

All predictors implement:

```python
class Predictor(Protocol):
    name: str
    def predict(self, condition: Condition) -> GeneScores:
        """Return a score per gene: positive = predicted up, negative = predicted down."""
```

**Baselines (all CPU):**
1. `zero`: no-change (sanity floor)
2. `mean_other_vaccines`: average signature of all *other* vaccines (leave-one-vaccine-out). This is the main baseline.
3. `ifn_score`: fixed signature from the MSigDB Hallmark Interferon Alpha Response set (positive for set members, zero elsewhere)
4. `ridge_metadata`: ridge regression from vaccine metadata (type, platform class, adjuvant yes/no) to signature, leave-one-vaccine-out. Expect this to be weak, include it for honesty.

**CellGemma (`cellgemma_adapter.py` + `cellgemma_runner.py`):**
- Build prompts **strictly** per the model card (V2). If the card is ambiguous on any detail, stop and list it under Section 14. Do not guess a format.
- Bypass the dataset-specific expression decoders (V3). Use the model's generated ranked gene list directly and convert it to `GeneScores`. If the card shows the generated list is relative to a baseline, document precisely what the scores mean.
- The context-expression input needs a baseline profile. Support two configurable options and report **both**: (a) the vaccine cohort's own pre-vaccination mean expression, (b) a PBMC reference context supplied or recommended by the model card. Log the distribution-shift risk in both cases.
- Every model call is written to `results/predictions/<model>/<condition_id>.jsonl` with: prompt hash, model id and revision, quantization (or `none`), sampling settings, seed, raw output, parsed scores, timestamp. The evaluation reads **only** from this cache, never calls the model.
- Sampled generation: run N samples per condition (default 5, configurable) and report the spread.
- Quantized runs must set `quantization != none` in the cache and appear separately in all results.

---

## 8. Evaluation protocol

- **Split:** leave-one-vaccine-out. Never split by sample. A vaccine's data must never inform its own prediction.
- **Primary metrics (rank-based):**
  - Spearman correlation between predicted scores and observed fold changes over the gene universe
  - Top-k overlap: for k in {50, 100, 200}, overlap of predicted-up/observed-up and predicted-down/observed-down sets, reported as enrichment over random expectation
- **Secondary:** Pearson correlation on log2 fold change.
- **Uncertainty:** bootstrap over **subjects** (1000 resamples, fixed seed) for the observed signature; report 95% intervals. Report model sampling spread separately.
- **Reporting rules:** show every predictor on every vaccine in a table, including where CellGemma loses. Report per-vaccine and aggregate results. Do not drop vaccines after seeing results. Report all proxy mappings (Section 9).
- **Pass/fail statement** in the README is generated from the results file, not hand-written: "CellGemma beat `mean_other_vaccines` on X of Y held-out vaccines on metric M."

---

## 9. Pre-registration

CellGemma cannot take "vaccine" as input, so each vaccine is mapped to one or more **cytokine or perturbation proxies** (for example type I or II interferon). This mapping is the most arbitrary design choice in the project.

- `configs/proxy_mappings.yaml` holds the mappings. Provide the schema and a clearly marked `EXAMPLE` row. **The biological content is supplied by the human (Section 14).** Do not invent mappings.
- Support multiple alternative mappings per vaccine, each with an id and a one-line rationale.
- Write hypotheses, metrics, the pass criterion, and all mapping alternatives into `docs/PREREGISTRATION.md`, commit, then tag `prereg-v1` **before** any CellGemma run. The CLI must refuse to run model inference if the tag is missing. Changes after the tag go in `docs/DECISIONS.md` as dated amendments, never as silent edits.

---

## 10. CLI

```
uv run vtb fetch                   # download public data, verify checksums
uv run vtb signatures              # build per-vaccine day-1 signatures
uv run vtb baselines               # run all baselines
uv run vtb eval                    # evaluate every predictor found in the cache
uv run vtb report                  # build report/data/results.json
uv run vtb cellgemma-run           # GPU only, requires [gpu] extra + prereg tag
uv run vtb all                     # everything runnable on CPU
```

Config via `configs/default.yaml` (pydantic-validated). All randomness seeded from config. Same inputs must yield identical outputs.

**`notebooks/kaggle_pilot.ipynb`:** installs the package from the repo, runs `vtb cellgemma-run` for a small set of conditions (20 to 50, configurable), writes the cache, and zips `results/predictions/` for download. No logic lives in the notebook. Handle session limits by writing each prediction as it finishes and skipping conditions already in the cache on restart.

---

## 11. Quality bar

- Unit tests for: signature computation (on synthetic fixtures), gene harmonization, each metric against hand-computed values, split leakage (assert the held-out vaccine never appears in training data), cache read/write, prompt construction (golden-file test against the model card's example), output parsing (including malformed outputs).
- Test fixtures must be clearly labeled synthetic and never presented as real results.
- Coverage target >= 80% on `src/vtb` excluding `cellgemma_runner.py`.
- `ruff` and tests pass in CI on Linux and Windows.
- Type hints on public functions. Docstrings on public modules.
- `uv run vtb all` works from a fresh clone on a laptop with no GPU and no secrets.

---

## 12. Report UI and theme

A single static page, `report/index.html`, reading `report/data/results.json`. Tone: **quiet scientific notebook**, closer to a lab write-up than a product dashboard. No gradients, no glassmorphism, no stock illustrations, no purple-on-white default look, no emoji.

**Layout (max content width 960px, single column, 8px spacing grid):**
1. Header: project name, one-sentence generated result, mandatory banner: *"Research benchmark on public data. Not medical advice and not a prediction of vaccine efficacy or safety."*
2. Summary table: predictor x metric with 95% intervals, best value per column marked with a text label (not color alone).
3. Per-vaccine small multiples: bar or dot plot of each predictor's metric.
4. Detail view with a vaccine selector: predicted-vs-observed scatter and top-k gene overlap list.
5. Mapping panel: which proxy mapping was used, with its pre-registered rationale.
6. Methods and limitations (collapsible): data sources, gene universe size, caveats from Section 13.
7. Reproduce: copy-able commands.

**Design tokens (CSS custom properties, light and dark):**

| Token | Light | Dark |
|---|---|---|
| `--bg` | `#FAFAF7` | `#0F1214` |
| `--surface` | `#FFFFFF` | `#171B1E` |
| `--border` | `#E3E1DA` | `#272D31` |
| `--text` | `#1B1F22` | `#E8E6E1` |
| `--muted` | `#5F656A` | `#9AA0A5` |
| `--observed` (ground truth) | `#0E7C86` | `#4FB3BC` |
| `--model` (CellGemma) | `#B45309` | `#F59E0B` |
| `--baseline` | `#5B6770` | `#8FA0AD` |

- Respect `prefers-color-scheme` and offer a manual toggle (persist the choice only in `localStorage` guarded by try/catch).
- Encode series by color **and** marker shape or dash pattern. Never red/green only. Meet WCAG AA contrast.
- Type: system UI sans stack for text; `ui-monospace` stack for numbers, gene symbols, and commands. Scale 14 / 16 / 20 / 28px, line-height 1.5.
- Components: 1px borders, 6px radius, no shadows, tables with sticky header, tabular numerals.
- Accessible by keyboard, semantic HTML, chart data also available as a table.
- Works offline, no network requests, no analytics, no external fonts.
- Responsive: usable at 360px width.

---

## 13. Known limitations (must appear in README and report)

1. Out-of-domain use: the model was not trained on vaccines or on bulk blood. The cytokine proxy is a human-chosen approximation.
2. Platform and cohort heterogeneity (microarray vs RNA-seq, 53 cohorts): mitigated by within-cohort fold changes and rank metrics, not eliminated.
3. Day-1 innate signature only. Adaptive immunity (antibody and T-cell responses) is out of scope.
4. No dose, route, or time-course modeling.
5. Training data of the model is skewed toward cancer cell lines and immune cells (per the authors).
6. Quantized or partial pilot runs are not equivalent to full-precision, full-scale evaluation.
7. Results describe this benchmark setup only and do not generalize to vaccine design decisions.

---

## 14. Human decisions and prerequisites

**The human must supply (ask once, up front, as a single list, then continue with everything else):**
- [ ] Biological review of `proxy_mappings.yaml`: which cytokine or perturbation proxy(ies) per vaccine, with a one-line rationale each
- [ ] Hugging Face account and access token, if V8 shows the model is gated
- [ ] Kaggle account (GPU access may require phone verification, V7) and confirmation of available GPU quota
- [ ] ImmuneSpace credentials, only if the agent finds GEO insufficient (V6)
- [ ] The repo name and GitHub owner, and permission to enable GitHub Pages
- [ ] Preferred operating system for local instructions (default: provide Windows, macOS, and Linux commands)

**Not needed from the human:** any GPU purchase, paid services, or private data.

---

## 15. Definition of done

- [ ] `docs/VERIFICATION.md` complete for V1 to V8
- [ ] `uv run vtb all` passes on a fresh clone, CPU only
- [ ] All four baselines evaluated on all held-out vaccines with bootstrap intervals
- [ ] `PREREGISTRATION.md` committed and tagged `prereg-v1` before any model run
- [ ] `kaggle_pilot.ipynb` runs end to end on a free GPU and produces a cache for >= 20 conditions (or documents precisely why not)
- [ ] CellGemma evaluated from cache, with sampling spread and both context options reported
- [ ] Report builds, passes keyboard and contrast checks, deploys via GitHub Pages
- [ ] README leads with the generated result, then limitations, then reproduce steps, then data and model attributions
- [ ] CI green on Linux and Windows
- [ ] No fabricated numbers anywhere (grep the README and report for hand-typed metrics)

---

## 16. Non-goals

Training models, claiming clinical utility, building a general-purpose perturbation benchmark, adding a server, or supporting species other than human.
