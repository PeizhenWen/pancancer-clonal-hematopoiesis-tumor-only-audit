# Paired Tissue and Plasma-Leukocyte Benchmarking of Clonal Hematopoiesis in Tumor-Only Sequencing

Reproducible Python 3.10 and R 4.5.3 analysis, dual-engine cross-verification (54/54 checks: primary GLM, modified Poisson HC0, Firth penalized profile-likelihood regression, prespecified top-five lineage adjustment, stabilized inverse-probability weighting, and closed-form plasma Wilson intervals), deterministic UCSC GRCh37-to-GRCh38 coordinate liftover with Tan et al. (2015) left-alignment normalization against gnomAD v4.1, pure-vector figure generation, and aggregate summary outputs quantifying clonal hematopoiesis interference in tumor-only sequencing across solid tumors.

All primary cohorts are publicly accessible via cBioPortal (MSK-CH-2023, MSK-CH-2020, MSK-IMPACT-50K, TCGA, China Pan-OrigiMed, PCAWG, POG570, Met500), gnomAD v4.1, and published paired plasma-leukocyte supplements (Jensen et al., *JAMA Oncol.* 2021; Magee et al., *Clin. Cancer Res.* 2025). Individual-level patient rows are not redistributed in this repository.

## Contents

### `code/`
- `code/01_download_full_data.py` — Public cohort download helper
- `code/02_analyze_p18.py` — Primary analysis engine (strict per-variant joint thresholds, 18-lineage unified CI matrix, Firth/IPW/prespecified-5 regressions, SMD missingness audit, GRCh37-to-GRCh38 gnomAD v4.1 liftover, 5-band plasma cfDNA VAF decay, and patient-level plasma benchmarks)
- `code/02b_r_p18_verify.R` — Independent R 4.5.3 verification (`stats::glm`, `sandwich::vcovHC`, `logistf`, Wilson CIs, and denominator monotonicity)
- `code/02c_merge_r_parity.py` — Dual-engine Python–R parity merger (54/54 PASS, max |Δ| = 0.00060 ≤ 0.001)
- `code/04_make_figures.py` — Pure-vector main (Figures 1–3) and supplementary (Supplementary Figs. 1–2) figure generator

### `results/`
- `results/master_results.json` — Complete aggregate results and 54-check Python–R parity ledger
- `results/plasma_wbc_benchmarks.csv` — Verified empirical paired plasma–WBC origin counts
- `results/r_p18_verification.json` — Independent R 4.5.3 verification outputs

### `environment/`
- `environment/manifest_sha256.json` — SHA-256 checksums for all tracked code and result files
- `environment/python_environment.txt` — Python package environment summary
- `environment/r_session_info.txt` — R 4.5.3 session info (`logistf`, `sandwich`)

## Reproduction

1. Install the Python 3.10 and R 4.5.3 environments recorded under `environment/`.
2. Download public source datasets with `python3 code/01_download_full_data.py`.
3. Run `python3 code/02_analyze_p18.py`, `Rscript code/02b_r_p18_verify.R`, and `python3 code/02c_merge_r_parity.py`.
4. Regenerate pure-vector figures with `python3 code/04_make_figures.py`.
