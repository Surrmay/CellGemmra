# Pre-Registration: `vax-transfer-bench` (`prereg-v1`)

> **Claim boundary:** Tests whether a perturbation-response model, applied out-of-domain with a cytokine proxy for each vaccine, recovers day-1 differential expression in human blood after vaccination.
>
> **Research disclaimer:** Research benchmark on public data. Not medical advice and not a prediction of vaccine efficacy or safety.

---

## 1. Hypotheses

- **H0 (Null):** CellGemma (`google/cellgemma-e4b`), prompted with pre-registered cytokine proxies and evaluated out-of-domain on human blood/PBMC day-1 vaccination signatures, does **not** achieve higher Spearman rank correlation ($\rho$) than the leave-one-vaccine-out mean baseline (`mean_other_vaccines`) on a majority of held-out vaccines.
- **H1 (Alternative):** CellGemma outperforms `mean_other_vaccines` on Spearman $\rho$ across held-out vaccines under pre-registered Tier 1 (uniform) and/or Tier 2 (vaccine-specific) cytokine proxies.

A negative result (H0 retained) is a valid, publishable outcome.

---

## 2. Fixed Cohort Inclusion Rule (Locked Prior to Expression Analysis)

Include open NCBI GEO human blood/PBMC vaccination cohorts meeting **all** criteria:
1. Publicly downloadable without credentials via NCBI GEO.
2. In-vivo human vaccination with paired pre-vaccination (day 0 / pre-dose baseline) and **day 1** (18–36h post-vaccination) samples from the same subjects.
3. At least **$N \ge 10$ paired subjects** after excluding sorted cell subsets, saline placebos, and ex-vivo restimulations.

### Included Vaccines (8 conditions across 9 GEO cohorts)
| Vaccine ID | GEO Series | Tissue / Platform | Paired D0+D1 | Source |
|---|---|---|---|---|
| `TIV` | `GSE48018`, `GSE48023`, `GSE74813`, `GSE48762` | Whole blood & PBMC / Microarray | 107 + 104 + ~58 + ~18 | HIPC IS2 |
| `Pneumovax23` | `GSE48762` | Whole blood / Microarray | ~16 | HIPC IS2 |
| `Zostavax` | `GSE79396` | PBMC / Microarray | 72 | HIPC IS2 |
| `RTS_S_AS01` | `GSE89292` (`RRR` arm, Dose 1) | PBMC / Microarray | 18 | HIPC IS2 |
| `rVSV_ZEBOV` | `GSE97590` | Whole blood / RNA-seq | 11 | HIPC IS2 |
| `MRKAd5_HIV` | `GSE22768` (`000hr` vs `024hr`) | PBMC / Microarray | 10 | HIPC IS2 (`SDY1291`) |
| `BNT162b2_dose1` | `GSE169159` (`BL` vs `Day1`) | Whole blood / RNA-seq | 15 | External GEO (Arunachalam 2021) |
| `BNT162b2_dose2` | `GSE169159` (`Day21` vs `Day22`) | Whole blood / RNA-seq | 19 | External GEO (Arunachalam 2021) |

### Excluded by Rule (Documented Before Running)
- `YF17D` (`GSE13485`): only $n=6$ paired day-0/day-1 subjects (below $N=10$ threshold).
- `LAIV` (`GSE29615`): days 0, 3, 7 only (no day-1 samples).
- `MCV4` & `MPSV4` (`GSE52245`): days 0, 3, 7 only (no day-1 samples).
- `MVA85A` (`GSE40719`): days 0, 2, 7 only (no day-1 samples).
- `Twinrix` (`GSE65834`): pre-vaccination samples only.

---

## 3. Pre-Registered Proxy Tiers (Anti-Leakage Design)

Because vaccine-specific cytokine selection can leak known vaccine biology into the prompt, three tiers are pre-registered in `configs/proxy_mappings.yaml`:

1. **Tier 1 — Primary (Uniform, Zero Outcome Leakage):**
   - Id: `uniform_innate_5cytokine_v1`
   - Cytokines: `["IFNA1", "IFNB1", "IFNG", "IL6", "TNF"]` (combinatorial prompt per model card Best Practices §4).
   - Applied identically to every vaccine.
2. **Tier 2 — Secondary (Vaccine-Specific Primary Proxy):**
   - `TIV` -> `IFNA1` (alt: `IFNG`, `IL6`)
   - `Pneumovax23` -> `IL6` (alt: `TNF`, `IL1B`)
   - `Zostavax` -> `IFNA1` (alt: `IFNG`)
   - `RTS_S_AS01` -> `IFNG` (alt: `IL6`, `TNF`)
   - `rVSV_ZEBOV` -> `IFNA1` (alt: `IFNG`, `IL6`)
   - `MRKAd5_HIV` -> `IFNA1` (alt: `IFNG`, `IL6`)
   - `BNT162b2_dose1` -> `IFNA1` (alt: `IFNG`, `IL6`)
   - `BNT162b2_dose2` -> `IFNA1` (alt: `IFNG`, `IL6`)
3. **Tier 3 — Upper Bound Only (Optimistic):**
   - Per-vaccine maximum over primary + pre-registered alternative proxies, explicitly marked optimistic and never used as the primary pass criterion.

### Prediction-Collapse Disclosure
CellGemma takes baseline expression (`Source:`) + cytokine perturbation. Under the shared PBMC reference baseline (`pbmc_reference`), **Tier 1 produces identical predicted gene scores for every vaccine**—reducing CellGemma to a fixed cytokine signature. Only cohort-specific pre-vaccination baseline context (`cohort_prevax`) allows Tier 1 predictions to vary by vaccine. Both baseline contexts (`cohort_prevax` and `pbmc_reference`) will be run and reported transparently.

---

## 4. Metrics, Uncertainty, and Pass Criterion

- **Split:** Leave-one-vaccine-out (held-out vaccine's samples never inform its prediction).
- **Gene universe:** Intersection of uppercase HGNC protein-coding symbols across all included cohorts.
- **Primary metric:** Spearman rank correlation ($\rho$) between predicted gene scores and observed mean $\log_2$ fold change across the intersection gene universe.
- **Secondary metrics:**
  - Top-$k$ overlap enrichment over random expectation for $k \in \{50, 100, 200\}$, separately for up-regulated and down-regulated sets.
  - Pearson correlation ($r$) on $\log_2$ fold change.
- **Uncertainty:** 1,000 subject-level bootstrap resamples (seed `42`) per vaccine for 95% confidence intervals on observed signatures; CellGemma sampling spread (`n=5`, `temperature=0.7`) reported separately.
- **Pass criterion (machine-generated):**
  `"CellGemma beat mean_other_vaccines on X of Y held-out vaccines on metric spearman."`
  CellGemma passes the benchmark bar only if $X > Y / 2$ under **Tier 1 (Primary)** without post-hoc vaccine exclusions.
