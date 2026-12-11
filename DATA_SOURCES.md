# Data Sources and Licenses

All data used in `vax-transfer-bench` is public and de-identified. Raw files are downloaded at runtime into `data/raw/` (gitignored) and are never committed to this repository.

## Model & Assets

| Asset | Source | License | Notes |
|---|---|---|---|
| **CellGemma (`google/cellgemma-e4b`)** | [Hugging Face](https://huggingface.co/google/cellgemma-e4b) | Apache 2.0 ([link](https://ai.google.dev/gemma/apache_2)) | Model weights, `kg_sentences.json`, and `decoders/parse/mean_delta_global.json`. Public, ungated. |

## Gene Sets

| Resource | Source | License | Notes |
|---|---|---|---|
| **MSigDB Hallmark (`HALLMARK_INTERFERON_ALPHA_RESPONSE`)** | [GSEA MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/) / Enrichr runtime fetch | CC BY 4.0 (MSigDB; third-party pathway exclusions do not apply to Hallmark collection) | Fetched at runtime to `data/raw/`; not vendored. |
| **HGNC Complete Gene Set** | [HGNC Public Downloads](https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt) | CC0 / Public Domain | Used for protein-coding gene symbol, Ensembl, Entrez, and alias harmonization. |

## Transcriptomic Vaccination Cohorts (NCBI GEO)

NCBI GEO records are in the public domain / open-access NIH repository (PMID citations attributed below).

| Cohort ID | GEO Series | Vaccine | Platform / Tissue | Source | Primary Publication (PMID) |
|---|---|---|---|---|---|
| `GSE48018` | [GSE48018](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48018) | `TIV` | Microarray (whole blood) | HIPC IS2 GEO | Franco et al., *eLife* 2013 (`23878721`) |
| `GSE48023` | [GSE48023](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48023) | `TIV` | Microarray (whole blood) | HIPC IS2 GEO | Franco et al., *eLife* 2013 (`23878721`) |
| `GSE74813` | [GSE74813](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE74813) | `TIV` | Microarray (PBMC) | HIPC IS2 GEO | Nakaya et al., *Immunity* 2015 (`26682988`) |
| `GSE48762` | [GSE48762](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48762) | `TIV`, `Pneumovax23` | Microarray (whole blood) | HIPC IS2 GEO | Obermoser et al., *Immunity* 2013 (`23601689`) |
| `GSE79396` | [GSE79396](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79396) | `Zostavax` | Microarray (PBMC) | HIPC IS2 GEO | Li et al., *Cell* 2017 (`28502771`) |
| `GSE89292` | [GSE89292](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE89292) | `RTS,S/AS01` (`RRR` arm) | Microarray (PBMC) | HIPC IS2 GEO | Kazmin et al., *PNAS* 2017 (`28193898`) |
| `GSE97590` | [GSE97590](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE97590) | `rVSV-ZEBOV` | RNA-seq (whole blood) | HIPC IS2 GEO | Rechtien et al., *Cell Rep* 2017 (`28854372`) |
| `GSE22768` | [GSE22768](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE22768) | `MRKAd5/HIV` | Microarray (PBMC) | HIPC IS2 GEO (`SDY1291`) | Zak et al., *PNAS* 2012 |
| `GSE169159` | [GSE169159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE169159) | `BNT162b2` (Dose 1 & Dose 2) | RNA-seq (whole blood) | External GEO (post-IS2) | Arunachalam et al., *Nature* 2021 (`34252919`) |
