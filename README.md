# How sensor errors affect model selection for fault-state classification across operating conditions

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25460009.svg)](https://doi.org/10.5281/zenodo.25460009) [![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25460008.svg)](https://doi.org/10.5281/zenodo.25460008)

**Reproducibility Package (V4.1 · 20 December 2026)**  
**Author:** Ercan Erkalkan, PhD — Vocational School of Technical Sciences, Marmara University, Istanbul, Türkiye ([ORCID: 0000-0001-9259-7112](https://orcid.org/0000-0001-9259-7112))  
**Target Journal:** *Measurement* (Elsevier)

---

## Overview

This repository provides the complete deterministic code, provenance records, partition checksums, per-realization result ledgers, verification checks, and LaTeX manuscript sources accompanying the study:

> **How sensor errors affect model selection for fault-state classification across operating conditions**

The study pairs absolute classification performance (MCC, recall, FPR, Brier score, uniform/adaptive ECE) with **Prospective Selection Regret (PSR)** across a shared 10-candidate pool (LR, RF, XGBoost, LightGBM, CatBoost — each in plain and perturbation-augmented regimes) and four frozen selection policies (`PC`, `PM`, `AC`, `AM`) over **17 disjoint four-role splits** (`fit < calibration < validation < test`):

| ID | Dataset / System | Splits | Perturbed settings / split |
| :--- | :--- | ---: | ---: |
| `TIME` | Full MetroPT-3 railway compressor (1,516,948 rows), chronological forward tests **F3** and **F4** | 2 | 90 (14 families) |
| `RIG` | UCI Condition Monitoring of Hydraulic Systems (2,205 cycles, 144 operating-setting groups) | 5 | 90 (8 families) |
| `AI` | AI4I 2020 synthetic manufacturing dataset (10,000 rows) | 5 | 45 (8 families) |
| `BAL` | Balanced MetroPT-3 derivative (59,445 rows, verified row-by-row against UCI source) | 5 | 65 (9 families) |

## Quick Verification (`--reports-only`)

To verify all SHA-256 input/result checksums (`MANIFEST.sha256`), regenerate all tables, figures, and the graphical abstract from the archived CSV ledgers, validate all numerical manuscript claims (`code/check_claims.py`), and compile `paper/main_measurement.pdf` with zero LaTeX/BibTeX warnings:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
python -m pip install -r requirements.txt
python build.py --reports-only
```

*(Pass `--no-tex` if you only want to run checksum verification, figure/table regeneration, and claim assertions without compiling LaTeX.)*

## Full End-to-End Rebuild From Source Data

To re-download the raw UCI MetroPT-3 (1.51M rows) and UCI Hydraulic Systems archives, verify their pinned SHA-256 digests, retrain all 170 candidates across all 17 splits, re-run all perturbations and audits, and rebuild the manuscript:

```bash
python build.py --workers 2
```

An independent clean-directory rerun of the V4 reference pipeline reproduced all **171 result files** and 4 LaTeX data tables byte for byte (`checks/fresh_run_comparison.json`).

## Repository Structure

```text
├── build.py                # End-to-end or --reports-only deterministic build orchestrator
├── requirements.txt        # Pinned Python dependencies (reference Linux Python 3.12.16)
├── MANIFEST.sha256         # SHA-256 checksums for code, data, results, checks, and V4.1 paper
├── CITATION.cff            # Citation metadata
├── .zenodo.json            # Zenodo archival metadata
├── LICENSE                 # MIT license for code; CC BY 4.0 attribution for UCI data
├── code/                   # Preparation, experiment, aggregation, verification, and plotting scripts
├── data/                   # Provenance, licenses, ai4i2020.csv, metropt_clean.csv, rig.csv, derivative_rows.txt
├── results/                # Per-split ledgers (AI_1..5, BAL_1..5, RIG_1..5, TIME_3..4) & aggregated CSVs
├── checks/                 # Automated audit outputs (verification.json, claims.json, fresh_run_comparison.json)
├── paper/                  # V4.1 modular Elsevier (elsarticle) LaTeX sources, references.bib (39 refs), 5 vector PDFs
└── submission/             # Graphical_Abstract.png
```

## Licensing & Data Attribution

- **Code & scripts:** Released under the [MIT License](LICENSE).
- **Source datasets:** Derived from public UCI Machine Learning Repository datasets distributed under **CC BY 4.0** (see [data/DATA_PROVENANCE.md](data/DATA_PROVENANCE.md) and [data/LICENSE_DATA.md](data/LICENSE_DATA.md)):
  - MetroPT-3 (`10.24432/C5VW3R`)
  - Condition Monitoring of Hydraulic Systems (`10.24432/C5CW21`)
  - AI4I 2020 Predictive Maintenance Dataset (`10.24432/C5HS5C`)

> **Disclaimer:** No trained model in this archive is approved for operational railway or industrial deployment. Imposed perturbations are controlled stress-test scenarios and do not estimate field sensor-error distributions or instrument calibration uncertainty.
