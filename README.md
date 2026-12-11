# vax-transfer-bench

> **Claim boundary:** Tests whether a perturbation-response model, applied out-of-domain with a cytokine proxy for each vaccine, recovers day-1 differential expression in human blood after vaccination.
>
> **Research disclaimer:** Research benchmark on public data. Not medical advice and not a prediction of vaccine efficacy or safety.

## Current Evaluation Status

> **Headline (generated from `results/metrics/evaluation_summary.json`):** No cached CellGemma predictions found yet under `results/predictions`; all 8 held-out vaccines evaluated on CPU baselines.

### Summary Across Held-Out Vaccines (Leave-One-Vaccine-Out, 15,561 Shared HGNC Genes, 445 Paired Subjects)

| Predictor | Vaccines | Spearman (mean) | Spearman (median) | Pearson (mean) | Top-50 Enrich (mean) | Top-100 Enrich (mean) | Top-200 Enrich (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_other_vaccines` | 8 | **0.509** | **0.523** | 0.606 | 96.867 | **53.102** | 28.107 |
| `ridge_metadata` | 8 | 0.507 | 0.510 | **0.606** | **98.034** | **53.102** | **28.180** |
| `ifn_score` | 8 | 0.100 | 0.117 | 0.254 | 34.234 | 24.471 | 17.778 |
| `zero` | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### Per-Vaccine `mean_other_vaccines` Baseline (with 95% Subject-Bootstrap CI, 1,000 Resamples)

| Vaccine | Paired Subjects | Spearman $\rho$ [95% CI] | Pearson $r$ [95% CI] | Top-50 Enrichment [95% CI] |
|---|---:|---:|---:|---:|
| `BNT162b2_dose2` | 19 | 0.788 [0.683, 0.792] | 0.830 [0.772, 0.830] | 118.264 [105.815, 136.937] |
| `rVSV_ZEBOV` | 11 | 0.723 [0.681, 0.738] | 0.784 [0.743, 0.797] | 133.825 [118.264, 140.049] |
| `TIV` | 285 | 0.631 [0.568, 0.636] | 0.745 [0.715, 0.757] | 130.712 [121.376, 136.937] |
| `MRKAd5_HIV` | 10 | 0.583 [0.361, 0.644] | 0.766 [0.656, 0.781] | 161.834 [133.825, 165.024] |
| `RTS_S_AS01` | 18 | 0.464 [0.403, 0.496] | 0.516 [0.449, 0.566] | 62.244 [46.683, 80.917] |
| `Pneumovax23` | 15 | 0.369 [0.235, 0.367] | 0.346 [0.210, 0.351] | 6.224 [3.112, 12.449] |
| `BNT162b2_dose1` | 15 | 0.271 [-0.053, 0.490] | 0.588 [0.237, 0.654] | 127.600 [93.366, 130.712] |
| `Zostavax` | 72 | 0.245 [-0.012, 0.355] | 0.270 [0.008, 0.397] | 34.234 [6.224, 62.322] |

---

## Known Limitations

1. **Out-of-domain use:** the model was not trained on vaccines or on bulk blood. The cytokine proxy is a human-chosen approximation.
2. **Platform and cohort heterogeneity** (microarray vs RNA-seq across cohorts): mitigated by within-cohort fold changes and rank metrics, not eliminated.
3. **Day-1 innate signature only.** Adaptive immunity (antibody and T-cell responses) is out of scope.
4. **No dose, route, or time-course modeling.**
5. **Training data of the model is skewed** toward cancer cell lines and immune cells (per the authors).
6. **Quantized or partial pilot runs** are not equivalent to full-precision, full-scale evaluation.
7. **Results describe this benchmark setup only** and do not generalize to vaccine design decisions.
8. **Prediction-collapse note:** Under the shared `pbmc_reference` baseline context, Tier 1 (uniform 5-cytokine) prompts are identical across all vaccines, so CellGemma acts as a fixed cytokine signature; only cohort-specific `cohort_prevax` baseline context yields vaccine-specific predictions under Tier 1.

---

## Reproduce

### 1. Local CPU Pipeline (No GPU, No Credentials)

Install [`uv`](https://docs.astral.sh/uv/) if needed, then run from the repository root:

**Windows (PowerShell):**
```powershell
uv sync --extra dev
uv run vtb all
python -m http.server --directory report 8000
```

**macOS / Linux (bash/zsh):**
```bash
uv sync --extra dev
uv run vtb all
python3 -m http.server --directory report 8000
```

Open `http://localhost:8000` in a browser to inspect the static report ([report/index.html](report/index.html)).

Individual CPU subcommands:
```text
uv run vtb fetch        # download GEO series, HGNC map, and MSigDB Hallmark IFN-alpha set
uv run vtb signatures   # compute paired day-1 log2 fold changes and intersection gene universe
uv run vtb baselines    # evaluate zero, mean_other_vaccines, ifn_score, and ridge_metadata
uv run vtb eval         # evaluate baselines plus cached predictions under results/predictions/
uv run vtb report       # build report/data/results.json
```

Run tests and linters:
```text
uv run ruff check src tests
uv run mypy src
uv run pytest --cov=vtb --cov-report=term-missing
```

### 2. Cloud GPU Pilot (Kaggle `2x T4`)

1. Verify [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) and [configs/proxy_mappings.yaml](configs/proxy_mappings.yaml), commit, and tag `prereg-v1`:
   ```text
   git tag prereg-v1
   ```
2. On Kaggle, confirm your account is phone-verified (`Settings -> Phone Verification`), create a notebook with **Accelerator: GPU T4 x2** and **Internet: On**, and run [notebooks/kaggle_pilot.ipynb](notebooks/kaggle_pilot.ipynb) (calls `vtb cellgemma-run` and packages `results/predictions/`).
3. Copy the downloaded JSONL cache files back into `results/predictions/` and re-run on CPU:
   ```text
   uv run vtb eval
   uv run vtb report
   ```

---

## Data and Model Attributions

- **Model:** [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) by Google DeepMind, released under the **Apache 2.0** license.
- **Data:** Public human vaccination blood transcriptomes from NCBI GEO (`GSE48018`, `GSE48023`, `GSE74813`, `GSE48762`, `GSE79396`, `GSE89292`, `GSE97590`, `GSE22768`, `GSE169159`), HGNC complete gene set, and MSigDB Hallmark `HALLMARK_INTERFERON_ALPHA_RESPONSE`. See [DATA_SOURCES.md](DATA_SOURCES.md) for full study citations and licenses.
- **Code:** Licensed under the **MIT License** ([LICENSE](LICENSE)).
