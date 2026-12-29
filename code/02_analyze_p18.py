#!/usr/bin/env python3
"""
Pan-Cancer Paired Tissue and Plasma-Leukocyte Benchmarking of Clonal Hematopoiesis
in Tumor-Only Sequencing (Analysis Engine).

Reproducible end-to-end statistical pipeline implementing:
  1. Exact patient-ID reconciliation across MSK-CH-2023 (N=42,714), MSK-CH-2020 (N=24,146),
     and MSK-IMPACT-50K (N=48,179), plus IMPACT-341 PPM1D panel-coverage exclusion (N=38,791)
     and non-IMPACT-341 sensitivity across all six documented age x exposure strata.
  2. Strict per-variant joint paired-BAM thresholding ((t_vaf >= thr) & (TUMOR_ALT >= min_alt))
     prior to patient-gene aggregation, with harmonized VAF >= 5% & ALT >= 8 band decay.
  3. Unified patient-level attribution confidence interval rule: Taylor-linearized patient-level
     ratio logit 95% CIs whenever dual-indicator overlap n11 > 0, and exact Wilson score 95% CIs
     whenever n11 == 0 (mutually exclusive binomial counts), uniformly across Table 1, the full
     18-lineage matrix, and biological hotspot controls, reporting n10/n01/n11 and patient-exclusive
     attribution counts for full auditability.
  4. Mechanistic decomposition of peripheral-blood DDR-CH carriage vs composite blood-CH-positive
     tissue screening yield vs carrier-conditional tissue detection, with transparent EPV and
     event-threshold (>=3) pooling disclosure, Firth bias-reduced penalized logistic regression
     (Jeffreys invariant prior + profile penalized likelihood 95% CIs), prespecified non-outcome-driven
     top-5 solid-tumor lineage stratification, E-values, 149 Unknown-status forensic dissection,
     included-vs-excluded baseline standardized mean differences (SMDs), stabilized inverse probability
     weighting (IPW), and tumor purity stratification/adjustment.
  5. Deduplicated non-MSK external solid-tumor background somatic-gene prevalence context
     (removing 794 TCGA-US PCAWG cases prior to rate and Spearman rank estimation, yielding
     PCAWG non-TCGA N=1,629 and deduplicated total N=23,587) with leave-one-gene-out sensitivity.
  6. Deterministic GRCh37-to-GRCh38 coordinate liftover (UCSC hg19ToHg38 chain) + exact Tan et al.
     (2015) parsimony/left-alignment normalization against gnomAD v4.1 (807,162 individuals;
     34,414 QC-PASS + 11,699 QC-FAIL variants) across both MSK blood-CH (11,979/11,983 resolved)
     and Magee et al. plasma-CH (8,423/8,423 resolved), retaining legacy HGVSp matching as secondary
     sensitivity.
  7. Empirical paired plasma-WBC benchmarks (Jensen PMC7645740 & Magee PMC12209822) with variant-level
     patient-clustered bootstrap 95% CIs, patient-level gene CH shares, 5-band plasma cfDNA VAF decay
     (<1%, 1%-2%, 2%-5%, 5%-10%, >=10%), clinical drug-rule sensitivity, and hotspot negative controls.
"""
from __future__ import annotations

import gzip
import json
import math
import warnings
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
RES_DIR = BASE_DIR / "_WORK/03_results"
R_IN_DIR = RES_DIR / "r_inputs"
VER_DIR = BASE_DIR / "_WORK/06_verification"
for d in (RES_DIR, R_IN_DIR, VER_DIR):
    d.mkdir(parents=True, exist_ok=True)

CHIP_7 = ["DNMT3A", "TET2", "ASXL1", "PPM1D", "TP53", "CHEK2", "ATM"]
TIER1_GENES = ["ATM", "CHEK2", "TP53"]
TIER2_GENES = ["DNMT3A", "TET2", "ASXL1", "PPM1D"]
CLASSIC_CH = ["DNMT3A", "TET2", "ASXL1"]
DDR_CH = ["PPM1D", "TP53", "CHEK2", "ATM"]
NEG_CTRL_3 = ["KRAS", "BRAF", "EGFR"]
ANCESTRIES_8 = ["nfe", "afr", "amr", "eas", "sas", "fin", "asj", "mid"]
SILENT_TYPES = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA", "lincRNA"}


def norm_lineage(raw: Any) -> str:
    """Standardized solid-tumor lineage dictionary (prefix-safe)."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return "Missing_Cancer_Type"
    s = str(raw).strip().lower()
    if not s or s in ("nan", "na", "none"):
        return "Missing_Cancer_Type"
    if any(k in s for k in ("non-small cell lung", "non small cell lung", "lung adenocarcinoma", "lung squamous", "nsclc", "luad", "lusc")):
        return "NSCLC"
    if "small cell lung" in s or "sclc" in s:
        return "Small Cell Lung"
    if "uterine sarcoma" in s or "sarcoma" in s or "gist" in s or "stromal tumor" in s or "sarc" in s:
        return "Sarcoma"
    if "small bowel" in s or "small intestine" in s:
        return "Small Bowel"
    if "non-melanoma" in s:
        return "Non-Melanoma Skin"
    if any(k in s for k in ("melanoma", "skcm")):
        return "Melanoma"
    if any(k in s for k in ("colorectal", "colon", "rectal", "coad", "read")):
        return "Colorectal"
    if any(k in s for k in ("breast", "brca", "invasive ductal", "invasive lobular")):
        return "Breast"
    if any(k in s for k in ("pancrea", "paad")):
        return "Pancreatic"
    if any(k in s for k in ("prostat", "prad")):
        return "Prostate"
    if any(k in s for k in ("hepatobiliary", "cholangio", "biliary", "gallbladder", "liver", "hepato", "lihc", "chol")):
        return "Hepatobiliary"
    if any(k in s for k in ("bladder", "urothel", "blca")):
        return "Bladder/Urothelial"
    if any(k in s for k in ("esophago", "gastric", "stomach", "esophag", "stad", "esca")):
        return "Esophagogastric"
    if any(k in s for k in ("cervic", "cervix", "cesc")):
        return "Cervical"
    if any(k in s for k in ("endometr", "uterine", "ucec", "ucs")):
        return "Endometrial"
    if s == "ov" or any(k in s for k in ("ovarian", "ovary", "fallopian", "ov_")):
        return "Ovarian"
    if any(k in s for k in ("thyroid", "thca")):
        return "Thyroid"
    if any(k in s for k in ("glioma", "glioblast", "gbm", "lgg", "cns", "brain")):
        return "CNS/Glioma"
    if any(k in s for k in ("renal", "kidney", "kirc", "kirp", "kich")):
        return "Renal"
    if any(k in s for k in ("head and neck", "hnsc", "salivary", "nasopharyn")):
        return "Head & Neck"
    return "Other Solid"


def is_hematologic_cancer(raw: Any, proj: Any = "") -> bool:
    s = f"{raw or ''} {proj or ''}".lower()
    if any(k in s for k in ("non-small cell", "non small cell", "small cell", "stromal")):
        return False
    return any(k in s for k in (
        "leukemia", "leukaemia", "lymphoma", "lymphoproliferative",
        "myeloid", "myelodysplastic", "myeloproliferative", "lymphoid",
        "mature b-cell", "mature t and nk", "thrombocythemia", "mastocytosis",
        "laml", "dlbc", "clle-", "maly-", "cmel", "myeloma", "hematopoietic", "blood cancer", "mpn",
    ))


def wilson_ci(k: int, n: int) -> tuple[float | None, float | None, float | None]:
    if n <= 0:
        return (None, None, None)
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hlf = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (p, max(0.0, ctr - hlf), min(1.0, ctr + hlf))


def wilson_pct_dict(k: int, n: int, dec: int = 2) -> dict[str, Any]:
    p, lo, hi = wilson_ci(k, n)
    if p is None:
        return {"k": int(k), "n": int(n), "pct": None, "ci_lo": None, "ci_hi": None}
    return {
        "k": int(k),
        "n": int(n),
        "pct": round(100.0 * p, dec),
        "ci_lo": round(100.0 * lo, dec),
        "ci_hi": round(100.0 * hi, dec),
    }


def patient_ratio_ci_dict(n11: int, n10: int, n01: int, dec: int = 2) -> dict[str, Any]:
    """Unified patient-level ratio 95% CI for R = k_pen / (k_pen + k_som).

    Unified deterministic rule applied uniformly across Table 1, Table S3, and Fig. S1a:
      - When n11 == 0 (mutually exclusive patient sets with zero dual-indicator overlap,
        including zero-event boundaries k_pen == 0 or k_som == 0): R = n10 / (n10 + n01)
        is an exact patient-level binomial proportion, so exact Wilson score 95% CI is used.
      - When n11 > 0 (patients carrying both penetrating CH and a somatic call in the same gene):
        uses Taylor-linearized patient-level ratio variance
        Var(R) = [n10(1-R)^2 + n01*R^2 + n11(1-2R)^2] / (k_pen + k_som)^2 transformed on the
        logit scale.
    Always stores n10, n01, n11, and patient-exclusive attribution n10 / (n10 + n01 + n11).
    """
    n11_i, n10_i, n01_i = int(n11), int(n10), int(n01)
    kp = n11_i + n10_i
    ks = n11_i + n01_i
    denom = kp + ks
    union_n = n10_i + n01_i + n11_i
    excl = wilson_pct_dict(n10_i, union_n, dec=dec) if union_n > 0 else {"k": 0, "n": 0, "pct": None, "ci_lo": None, "ci_hi": None}
    if denom <= 0:
        return {
            "k": 0, "n": 0, "n10": 0, "n01": 0, "n11": 0,
            "pct": None, "ci_lo": None, "ci_hi": None,
            "patient_exclusive": excl, "method": "none",
        }
    if n11_i == 0 or kp == 0 or ks == 0:
        d = wilson_pct_dict(kp, denom, dec=dec)
        d.update({
            "n10": n10_i, "n01": n01_i, "n11": n11_i,
            "patient_exclusive": excl,
            "method": "wilson_disjoint_binomial",
        })
        return d
    r = kp / denom
    var_r = (n10_i * (1.0 - r) ** 2 + n01_i * (r ** 2) + n11_i * (1.0 - 2.0 * r) ** 2) / (denom ** 2)
    se_r = math.sqrt(max(0.0, var_r))
    z = 1.959963984540054
    se_logit = se_r / (r * (1.0 - r))
    logit_r = math.log(r / (1.0 - r))
    lo = 1.0 / (1.0 + math.exp(-(logit_r - z * se_logit)))
    hi = 1.0 / (1.0 + math.exp(-(logit_r + z * se_logit)))
    return {
        "k": kp,
        "n": denom,
        "n10": n10_i,
        "n01": n01_i,
        "n11": n11_i,
        "pct": round(100.0 * r, dec),
        "ci_lo": round(100.0 * max(0.0, lo), dec),
        "ci_hi": round(100.0 * min(1.0, hi), dec),
        "patient_exclusive": excl,
        "method": "patient_level_delta_logit",
    }


def nnd_with_ci(k: int, n: int) -> dict[str, Any]:
    p, lo, hi = wilson_ci(k, n)
    if p is None or p <= 0:
        return {"nnd": None, "ci_lo": None, "ci_hi": None}
    return {
        "nnd": round(1.0 / p, 1),
        "ci_lo": round(1.0 / hi, 1) if hi and hi > 0 else None,
        "ci_hi": round(1.0 / lo, 1) if lo and lo > 0 else None,
    }


def clustered_bootstrap_ci(ids: np.ndarray, events: np.ndarray, n_boot: int = 1000, seed: int = 42, dec: int = 1) -> dict[str, Any]:
    """Patient-clustered bootstrap 95% percentile CI for variant-level proportions."""
    n = len(events)
    if n == 0:
        return {"pct": None, "ci_lo": None, "ci_hi": None, "n_unique_patients": 0}
    df_tmp = pd.DataFrame({"id": ids, "ev": events.astype(int)})
    grp = df_tmp.groupby("id")["ev"].agg(["sum", "count"]).to_numpy()
    n_pts = len(grp)
    sums = grp[:, 0]
    cnts = grp[:, 1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_pts, size=(n_boot, n_pts))
    boot_p = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot_p, [0.025, 0.975])
    return {
        "pct": round(100.0 * float(events.mean()), dec),
        "ci_lo": round(100.0 * float(lo), dec),
        "ci_hi": round(100.0 * float(hi), dec),
        "n_unique_patients": int(n_pts),
    }


def e_value_or(est: float, ci_bound: float) -> dict[str, float]:
    def _ev(rr: float) -> float:
        if not np.isfinite(rr) or rr <= 1.0:
            return 1.0
        return rr + math.sqrt(rr * (rr - 1.0))
    rr_p = est if est >= 1.0 else (1.0 / est if est > 0 else 1.0)
    rr_c = ci_bound if est >= 1.0 else (1.0 / ci_bound if ci_bound > 0 else 1.0)
    return {"e_value_point": round(_ev(rr_p), 2), "e_value_ci": round(_ev(rr_c), 2)}


def is_neg_ctrl_hotspot(gene: str, pc: str) -> bool:
    p = str(pc or "").strip().upper().replace("P.", "")
    if gene == "KRAS":
        return p.startswith("G12") or p.startswith("G13")
    if gene == "BRAF":
        return p == "V600E"
    if gene == "EGFR":
        return p == "L858R"
    return False


def is_pos_ctrl_hotspot(gene: str, pc: str, mut_type: str, pos_start: Any) -> bool:
    p = str(pc or "").strip().upper().replace("P.", "")
    mt = str(mut_type or "")
    if gene == "DNMT3A":
        return p.startswith("R882")
    if gene == "PPM1D":
        try:
            pos = float(pos_start)
        except Exception:
            pos = -1
        return (420 <= pos <= 605) and any(k in mt for k in ("Nonsense", "Frame_Shift", "Splice"))
    if gene == "ASXL1":
        return p.startswith("G646") and ("FS" in p or "Frame_Shift" in mt)
    return False


def build_design_matrix(
    df: pd.DataFrame,
    y_col: str,
    covs: list[str],
    extra_dummies: list[str] | None = None,
    prespecified_levels: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Build regression design matrix and record exact pooling metadata & EPV."""
    extra_dummies = extra_dummies or []
    prespecified_levels = prespecified_levels or {}
    d = df.copy()
    y_full = d[y_col].astype(int)
    parts = [d[covs].astype(float)]
    pool_meta: dict[str, Any] = {}
    for ec in extra_dummies:
        if ec in d.columns and d[ec].nunique() > 1:
            n_orig = int(d[ec].nunique())
            if ec in prespecified_levels:
                keep_lvls = set(prespecified_levels[ec])
                col_c = d[ec].astype(str).where(d[ec].astype(str).isin(keep_lvls), "Other_Solid")
                if col_c.nunique() >= 2:
                    dum = pd.get_dummies(col_c, prefix=ec[:3], drop_first=True, dtype=float)
                    parts.append(dum)
                    pool_meta[ec] = {
                        "strategy": "prespecified_top_n",
                        "original_levels": n_orig,
                        "kept_levels": sorted(keep_lvls),
                        "n_dummies": int(dum.shape[1]),
                    }
            else:
                ev_by_lvl = y_full.groupby(d[ec].astype(str)).sum()
                keep_lvls = set(ev_by_lvl[ev_by_lvl >= 3].index)
                if len(keep_lvls) >= 2:
                    col_c = d[ec].astype(str).where(d[ec].astype(str).isin(keep_lvls), "Other_Pooled")
                    dum = pd.get_dummies(col_c, prefix=ec[:3], drop_first=True, dtype=float)
                    parts.append(dum)
                    pool_meta[ec] = {
                        "strategy": "outcome_event_ge3_pooling",
                        "original_levels": n_orig,
                        "kept_levels_count": len(keep_lvls),
                        "kept_levels": sorted(keep_lvls),
                        "n_dummies": int(dum.shape[1]),
                    }
    X = pd.concat(parts, axis=1)
    mask = X.notna().all(axis=1) & y_full.notna()
    X_clean = sm.add_constant(X[mask], has_constant="add")
    y_clean = y_full[mask]
    p_pred = int(X_clean.shape[1] - 1)
    ev = int(y_clean.sum())
    meta = {
        "n": int(len(y_clean)),
        "events": ev,
        "p_predictors": p_pred,
        "epv": round(ev / max(1, p_pred), 2),
        "pooling": pool_meta,
    }
    return X_clean, y_clean, meta


def fit_unpenalized_glm(
    df: pd.DataFrame,
    y_col: str,
    covs: list[str],
    extra_dummies: list[str] | None = None,
    family: str = "binomial",
    prespecified_levels: dict[str, list[str]] | None = None,
    weight_col: str | None = None,
) -> dict[str, Any]:
    X, y, meta = build_design_matrix(df, y_col, covs, extra_dummies, prespecified_levels)
    weights = df.loc[X.index, weight_col].astype(float) if weight_col else None
    if family == "poisson":
        res = sm.GLM(y, X, family=sm.families.Poisson(), freq_weights=weights).fit(cov_type="HC0", maxiter=200)
        bse_map = {c: float(res.bse[c]) for c in covs if c in res.params.index}
        pval_map = {c: float(res.pvalues[c]) for c in covs if c in res.params.index}
    elif weights is not None:
        # Exact IPW Huber-White sandwich covariance: A^{-1} (sum_i [w_i (y_i - pi_i) x_i]^2) A^{-1}
        res = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=weights).fit(maxiter=200)
        X_m = X.to_numpy(dtype=np.float64)
        y_v = y.to_numpy(dtype=np.float64)
        w_v = weights.to_numpy(dtype=np.float64)
        pi_v = np.asarray(res.mu, dtype=np.float64)
        bread = np.linalg.inv((X_m.T * (w_v * pi_v * (1.0 - pi_v))) @ X_m)
        scores = X_m * (w_v * (y_v - pi_v))[:, None]
        cov_ipw = bread @ (scores.T @ scores) @ bread
        se_arr = np.sqrt(np.diag(cov_ipw))
        cols_idx = {c: i for i, c in enumerate(X.columns)}
        bse_map = {c: float(se_arr[cols_idx[c]]) for c in covs if c in cols_idx}
        pval_map = {c: float(2.0 * stats.norm.sf(abs(float(res.params[c]) / bse_map[c]))) for c in bse_map}
    else:
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=200)
        bse_map = {c: float(res.bse[c]) for c in covs if c in res.params.index}
        pval_map = {c: float(res.pvalues[c]) for c in covs if c in res.params.index}
    terms = {}
    for c in covs:
        if c in res.params.index:
            b = float(res.params[c])
            se = bse_map[c]
            pv = pval_map[c]
            est = math.exp(min(20.0, max(-20.0, b)))
            lo = math.exp(min(20.0, max(-20.0, b - 1.959964 * se)))
            hi = math.exp(min(20.0, max(-20.0, b + 1.959964 * se)))
            terms[c] = {
                "est": round(est, 4),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "coef": round(b, 5),
                "se": round(se, 5),
                "p": pv,
                **e_value_or(est, lo if est >= 1.0 else hi),
            }
    return {**meta, "terms": terms}


def fit_firth_logit(
    df: pd.DataFrame,
    y_col: str,
    covs: list[str],
    extra_dummies: list[str] | None = None,
    prespecified_levels: dict[str, list[str]] | None = None,
    target_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Exact Firth bias-reduced penalized logistic regression (Firth 1993; Heinze & Schemper 2002)
    with Jeffreys invariant prior Newton-Raphson and exact profile penalized likelihood 95% CIs.
    """
    X_df, y_s, meta = build_design_matrix(df, y_col, covs, extra_dummies, prespecified_levels)
    X_mat = np.ascontiguousarray(X_df.to_numpy(dtype=np.float64))
    y_vec = y_s.to_numpy(dtype=np.float64)
    col_names = list(X_df.columns)
    target_cols = target_cols or covs
    n, p = X_mat.shape
    beta = np.zeros(p, dtype=np.float64)

    def pen_loglik(b: np.ndarray) -> float:
        eta = np.clip(X_mat @ b, -25.0, 25.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(pi * (1.0 - pi), 1e-12, 0.25)
        XtWX = (X_mat.T * w) @ X_mat
        sign, logdet = np.linalg.slogdet(XtWX)
        if sign <= 0:
            return -np.inf
        ll = float(np.sum(y_vec * np.log(np.clip(pi, 1e-15, 1.0)) + (1.0 - y_vec) * np.log(np.clip(1.0 - pi, 1e-15, 1.0))))
        return ll + 0.5 * float(logdet)

    ll_cur = pen_loglik(beta)
    for _ in range(100):
        eta = np.clip(X_mat @ beta, -25.0, 25.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(pi * (1.0 - pi), 1e-12, 0.25)
        XtWX = (X_mat.T * w) @ X_mat
        inv_I = np.linalg.inv(XtWX)
        h = w * np.einsum("ij,jk,ik->i", X_mat, inv_I, X_mat)
        U_star = X_mat.T @ (y_vec - pi + h * (0.5 - pi))
        step = inv_I @ U_star
        mx = float(np.max(np.abs(step)))
        if mx > 5.0:
            step = step * (5.0 / mx)
        scale = 1.0
        while scale > 1e-6:
            b_new = beta + scale * step
            ll_new = pen_loglik(b_new)
            if ll_new >= ll_cur - 1e-10:
                beta = b_new
                ll_cur = ll_new
                break
            scale *= 0.5
        if float(np.max(np.abs(scale * step))) < 1e-8:
            break

    eta = np.clip(X_mat @ beta, -25.0, 25.0)
    pi = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(pi * (1.0 - pi), 1e-12, 0.25)
    inv_I = np.linalg.inv((X_mat.T * w) @ X_mat)
    se = np.sqrt(np.diag(inv_I))
    z = 1.959963984540054

    def max_pl_fixed(j_idx: int, val: float, b_init: np.ndarray) -> float:
        mask = np.ones(p, dtype=bool)
        mask[j_idx] = False
        b = b_init.copy()
        b[j_idx] = val
        ll_c = pen_loglik(b)
        for _ in range(60):
            eta_ = np.clip(X_mat @ b, -25.0, 25.0)
            pi_ = 1.0 / (1.0 + np.exp(-eta_))
            w_ = np.clip(pi_ * (1.0 - pi_), 1e-12, 0.25)
            XtWX_ = (X_mat.T * w_) @ X_mat
            inv_full = np.linalg.inv(XtWX_)
            h_ = w_ * np.einsum("ij,jk,ik->i", X_mat, inv_full, X_mat)
            U_ = X_mat.T @ (y_vec - pi_ + h_ * (0.5 - pi_))
            st = np.linalg.solve(XtWX_[np.ix_(mask, mask)], U_[mask])
            mx_ = float(np.max(np.abs(st)))
            if mx_ > 5.0:
                st = st * (5.0 / mx_)
            sc = 1.0
            while sc > 1e-5:
                bn = b.copy()
                bn[mask] += sc * st
                lln = pen_loglik(bn)
                if lln >= ll_c - 1e-10:
                    b = bn
                    ll_c = lln
                    break
                sc *= 0.5
            if float(np.max(np.abs(sc * st))) < 1e-7:
                break
        return ll_c

    target_crit = ll_cur - 0.5 * (z ** 2)
    terms = {}
    for c in target_cols:
        if c not in col_names:
            continue
        j = col_names.index(c)
        bj, sej = float(beta[j]), float(se[j])
        ll0 = max_pl_fixed(j, 0.0, beta)
        lrt = max(0.0, 2.0 * (ll_cur - ll0))
        p_pl = float(stats.chi2.sf(lrt, 1))

        def f_prof(v: float) -> float:
            return max_pl_fixed(j, v, beta) - target_crit

        lo_lo = bj - 2.5 * sej
        while f_prof(lo_lo) > 0 and lo_lo > bj - 15.0:
            lo_lo -= 2.0 * sej
        ci_b_lo = float(optimize.brentq(f_prof, lo_lo, bj, xtol=1e-5))

        hi_hi = bj + 2.5 * sej
        while f_prof(hi_hi) > 0 and hi_hi < bj + 15.0:
            hi_hi += 2.0 * sej
        ci_b_hi = float(optimize.brentq(f_prof, bj, hi_hi, xtol=1e-5))

        est = math.exp(bj)
        ci_lo = math.exp(ci_b_lo)
        ci_hi = math.exp(ci_b_hi)
        terms[c] = {
            "est": round(est, 4),
            "ci_lo": round(ci_lo, 4),
            "ci_hi": round(ci_hi, 4),
            "wald_lo": round(math.exp(bj - z * sej), 4),
            "wald_hi": round(math.exp(bj + z * sej), 4),
            "coef": round(bj, 5),
            "se": round(sej, 5),
            "p": p_pl,
            "p_wald": float(2.0 * stats.norm.sf(abs(bj / sej))),
            **e_value_or(est, ci_lo if est >= 1.0 else ci_hi),
        }
    return {**meta, "method": "firth_penalized_profile_likelihood", "terms": terms}


def load_cohort_bundle(subdir: str, prefix: str = "") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = RAW_DIR / subdir
    cp = pd.read_csv(d / f"{prefix}clinical_patient.tsv", sep="\t", dtype=str, low_memory=False)
    cs = pd.read_csv(d / f"{prefix}clinical_sample.tsv", sep="\t", dtype=str, low_memory=False)
    mut = pd.read_csv(d / f"{prefix}mutations_10g.tsv", sep="\t", dtype=str, low_memory=False)
    return cp, cs, mut


def build_patient_gene_matrix(
    cp: pd.DataFrame,
    cs: pd.DataFrame,
    mut: pd.DataFrame,
    cohort_name: str,
    exclude_heme: bool = False,
) -> tuple[pd.DataFrame, int]:
    cs_first = cs.drop_duplicates("PATIENT_ID").copy()
    p_cols = ["PATIENT_ID"] + [c for c in cp.columns if c not in cs_first.columns and c != "PATIENT_ID"]
    pt = cs_first.merge(cp[p_cols], on="PATIENT_ID", how="left")
    ct_col = next((c for c in ["CANCER_TYPE", "CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "STUDY_ID"] if c in pt.columns), None)
    proj_col = "PROJECT_CODE" if "PROJECT_CODE" in pt.columns else ("STUDY_ID" if "STUDY_ID" in pt.columns else None)

    n_heme_excl = 0
    if exclude_heme and ct_col:
        hem_mask = pt.apply(lambda r: is_hematologic_cancer(r.get(ct_col), r.get(proj_col) if proj_col else ""), axis=1)
        n_heme_excl = int(hem_mask.sum())
        pt = pt[~hem_mask].copy()

    pt["lineage"] = pt[ct_col].map(norm_lineage) if ct_col else "Missing_Cancer_Type"
    pur_col = next((c for c in ["TUMOR_PURITY", "PURITY"] if c in pt.columns), None)
    if pur_col:
        pv = pd.to_numeric(pt[pur_col], errors="coerce")
        pt["purity"] = np.where(pv > 1.5, pv / 100.0, pv)
    else:
        pt["purity"] = np.nan

    tmb_col = next((c for c in ["TMB_NONSYNONYMOUS", "TMB_SCORE"] if c in pt.columns), None)
    pt["tmb"] = pd.to_numeric(pt[tmb_col], errors="coerce") if tmb_col else np.nan
    pt["is_hypermut"] = (pt["tmb"] >= 20.0).fillna(False).astype(int)

    valid_pids = set(pt["PATIENT_ID"])
    m = mut[(~mut["MUTATION_TYPE"].isin(SILENT_TYPES)) & (mut["PATIENT_ID"].isin(valid_pids))].copy() if not mut.empty else mut.copy()
    if "MUTATION_STATUS" in m.columns and cohort_name == "MSK_50K":
        m = m[m["MUTATION_STATUS"].fillna("") != "UNKNOWN"].copy()

    for g in CHIP_7 + NEG_CTRL_3:
        pids_g = set(m.loc[m["GENE"] == g, "PATIENT_ID"]) if not m.empty else set()
        pt[f"g_{g}"] = pt["PATIENT_ID"].isin(pids_g).astype(int)

    for g in NEG_CTRL_3:
        sub_g = m[m["GENE"] == g]
        hpids = set(sub_g.loc[sub_g.apply(lambda r: is_neg_ctrl_hotspot(g, r.get("PROTEIN_CHANGE")), axis=1), "PATIENT_ID"]) if not sub_g.empty else set()
        pt[f"nc_{g}_hot"] = pt["PATIENT_ID"].isin(hpids).astype(int)
    for g in ["DNMT3A", "PPM1D", "ASXL1"]:
        sub_g = m[m["GENE"] == g]
        hpids = set(sub_g.loc[sub_g.apply(lambda r: is_pos_ctrl_hotspot(g, r.get("PROTEIN_CHANGE"), r.get("MUTATION_TYPE"), r.get("PROTEIN_POS_START")), axis=1), "PATIENT_ID"]) if not sub_g.empty else set()
        pt[f"pc_{g}_hot"] = pt["PATIENT_ID"].isin(hpids).astype(int)

    pt["any_chip7"] = (pt[[f"g_{g}" for g in CHIP_7]].sum(axis=1) > 0).astype(int)
    pt["any_classic"] = (pt[[f"g_{g}" for g in CLASSIC_CH]].sum(axis=1) > 0).astype(int)
    pt["any_ddr"] = (pt[[f"g_{g}" for g in DDR_CH]].sum(axis=1) > 0).astype(int)
    pt["any_tier1"] = (pt[[f"g_{g}" for g in TIER1_GENES]].sum(axis=1) > 0).astype(int)
    pt["any_tier1_parpi"] = ((pt["g_ATM"] == 1) | (pt["g_CHEK2"] == 1)).astype(int)
    pt["COHORT"] = cohort_name
    return pt, n_heme_excl


# ---------------------------------------------------------------------------
# Deterministic GRCh37 -> GRCh38 Liftover + Tan et al. (2015) vt normalize
# ---------------------------------------------------------------------------
def run_gnomad_coordinate_audit(ch23_m: pd.DataFrame, df_magee: pd.DataFrame) -> dict[str, Any]:
    gn_dir = RAW_DIR / "gnomad_v4_1"
    gnomad_summary = json.loads((gn_dir / "gnomad_v4_1_qc_summary.json").read_text(encoding="utf-8"))
    seqs = json.loads((gn_dir / "ref_seqs_7genes_hg19_hg38.json").read_text(encoding="utf-8"))
    nonpass_idx = json.loads((gn_dir / "gnomad_v4_1_nonpass_index.json").read_text(encoding="utf-8"))

    m7 = ch23_m[ch23_m["GENE"].isin(CHIP_7)].copy()
    gene_hg19_bounds = {
        g: (
            "chr" + str(m7.loc[m7["GENE"] == g, "CHR"].iloc[0]),
            int(pd.to_numeric(m7.loc[m7["GENE"] == g, "START_POS"]).min()) - 5000,
            int(pd.to_numeric(m7.loc[m7["GENE"] == g, "END_POS"]).max()) + 5000,
        )
        for g in CHIP_7
    }
    chains_by_chr: dict[str, list[dict[str, Any]]] = {c: [] for c, _, _ in gene_hg19_bounds.values()}
    with gzip.open(gn_dir / "hg19ToHg38.over.chain.gz", "rt") as f:
        cur = None
        for line in f:
            line = line.strip()
            if not line:
                cur = None
                continue
            if line.startswith("chain "):
                p = line.split()
                t_name, t_start, t_end = p[2], int(p[5]), int(p[6])
                if t_name in chains_by_chr and any(
                    c == t_name and not (t_end < lo or t_start > hi) for c, lo, hi in gene_hg19_bounds.values()
                ):
                    cur = {
                        "score": int(p[1]), "tName": t_name, "qName": p[7],
                        "qSize": int(p[8]), "qStrand": p[9],
                        "tPos": t_start, "qPos": int(p[10]), "blocks": [],
                    }
                    chains_by_chr[t_name].append(cur)
                else:
                    cur = None
            elif cur is not None:
                p = [int(x) for x in line.split()]
                sz = p[0]
                dt = p[1] if len(p) > 1 else 0
                dq = p[2] if len(p) > 2 else 0
                cur["blocks"].append((cur["tPos"], cur["tPos"] + sz, cur["qPos"], cur["qPos"] + sz))
                cur["tPos"] += sz + dt
                cur["qPos"] += sz + dq
    for c in chains_by_chr:
        chains_by_chr[c].sort(key=lambda x: -x["score"])

    def lift_1based(chrom: str, s1: int, e1: int) -> tuple[str, int, int, str] | None:
        s0, e0 = s1 - 1, e1
        for ch in chains_by_chr.get(chrom, []):
            for ts, te, qs, qe in ch["blocks"]:
                if ts <= s0 and e0 <= te:
                    if ch["qStrand"] == "+":
                        return ch["qName"], qs + (s0 - ts) + 1, qs + (e0 - ts), "+"
                    qs_n = ch["qSize"] - (qs + (e0 - ts))
                    qe_n = ch["qSize"] - (qs + (s0 - ts))
                    return ch["qName"], qs_n + 1, qe_n, "-"
        return None

    def get_base(genome: str, g: str, pos_1: int, length: int = 1) -> str:
        info = seqs[genome][g]
        off = pos_1 - info["start_1"]
        return info["dna"][off:off + length]

    def vt_normalize(genome: str, g: str, pos_1: int, ref: str, alt: str) -> tuple[int, str, str]:
        ref, alt = ref.upper(), alt.upper()
        while len(ref) > 0 and len(alt) > 0 and ref[-1] == alt[-1]:
            ref = ref[:-1]
            alt = alt[:-1]
            if len(ref) == 0 or len(alt) == 0:
                pos_1 -= 1
                lb = get_base(genome, g, pos_1, 1)
                ref = lb + ref
                alt = lb + alt
        while len(ref) >= 2 and len(alt) >= 2 and ref[0] == alt[0]:
            ref = ref[1:]
            alt = alt[1:]
            pos_1 += 1
        return pos_1, ref, alt

    def short_prot(hgvsp: str) -> str:
        s = str(hgvsp or "").split(":")[-1].replace("p.", "")
        aa3 = {
            "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
            "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
            "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
            "Tyr": "Y", "Val": "V", "Ter": "*",
        }
        for k3, k1 in aa3.items():
            s = s.replace(k3, k1)
        return s

    gnomad_audit: dict[str, Any] = {
        "qc_rule": "Per-track PASS union (EXOME_QC_PASS == 1 OR GENOME_QC_PASS == 1) with deterministic UCSC hg19ToHg38 coordinate liftover and Tan et al. (2015) left-alignment normalization",
        "qc_summary": gnomad_summary,
        "by_gene": {},
        "coordinate_lifted_msk": {},
        "coordinate_grch38_magee_plasma": {},
        "legacy_hgvsp_sensitivity_msk": {},
        "flagged_msk_details": [],
        "flagged_magee_details": [],
        "msk_class_resolution": {},
        "source_missing_allele_records": [],
    }

    gn_pass_maps: dict[str, dict[tuple[int, str, str], tuple[float, float, str, int]]] = {}
    gn_fail_maps: dict[str, dict[tuple[int, str, str], tuple[float, float, str]]] = {}
    anc_cols = [f"AF_{a}" for a in ANCESTRIES_8]

    for g in CHIP_7:
        gdf = pd.read_csv(gn_dir / f"gnomad_v4_1_{g}_qc_pass.tsv", sep="\t", low_memory=False)
        gdf["prot_short"] = gdf["HGVSP"].map(short_prot)
        coding_mask = gdf["CONSEQUENCE"].astype(str).str.contains(
            "missense|stop_gained|frameshift|splice_donor|splice_acceptor|inframe", na=False
        )
        gc = gdf[coding_mask].copy()
        gdf["popmax_af"] = gdf[anc_cols].apply(pd.to_numeric, errors="coerce").max(axis=1, skipna=True).fillna(0.0)

        # Normalized GRCh38 coordinate index for QC-PASS
        p_map: dict[tuple[int, str, str], tuple[float, float, str, int]] = {}
        for _, r in gdf.iterrows():
            k = vt_normalize("hg38", g, int(r["POS"]), str(r["REF"]), str(r["ALT"]))
            af, pm, vid, ac = float(r["AF_PASS"]), float(r["popmax_af"]), str(r["VARIANT_ID"]), int(r["AC_PASS"])
            if k in p_map:
                p_map[k] = (max(p_map[k][0], af), max(p_map[k][1], pm), vid, max(p_map[k][3], ac))
            else:
                p_map[k] = (af, pm, vid, ac)
        gn_pass_maps[g] = p_map

        # Normalized GRCh38 coordinate index for QC-FAIL (to separate QC-FAIL vs true AC=0)
        f_map: dict[tuple[int, str, str], tuple[float, float, str]] = {}
        for pos, rf, al, af, pm, vid in nonpass_idx[g]:
            k = vt_normalize("hg38", g, int(pos), str(rf), str(al))
            f_map[k] = (float(af), float(pm), str(vid))
        gn_fail_maps[g] = f_map

        # Gene-level catalog summary
        gc_mat = gc[anc_cols].apply(pd.to_numeric, errors="coerce")
        gc_gaf = pd.to_numeric(gc["AF_PASS"], errors="coerce")
        n_strict_disc = int(((gc_gaf < 0.001) & (gc_mat.max(axis=1) >= 0.001)).sum())
        n_cross_all = int(((gc_mat.max(axis=1) >= 0.001) & (gc_mat.min(axis=1) < 0.001)).sum())
        gnomad_audit["by_gene"][g] = {
            "n_qc_pass_total": int(len(gdf)),
            "n_both_exome_and_genome_pass": int(((gdf["EXOME_QC_PASS"] == 1) & (gdf["GENOME_QC_PASS"] == 1)).sum()),
            "n_qc_pass_coding": int(len(gc)),
            "n_ancestry_discordant_at_0_1pct": n_strict_disc,
            "n_ancestry_threshold_crossing_all": n_cross_all,
            "n_ancestry_crossing_with_global_ge_0_1pct": n_cross_all - n_strict_disc,
        }

        # Legacy HGVSp matching (retained strictly as secondary sensitivity)
        prot_max_af = gdf.groupby("prot_short")["AF_PASS"].max().to_dict()
        prot_max_popmax = gdf.groupby("prot_short")["popmax_af"].max().to_dict()
        prot_min_popmax = gdf.groupby("prot_short")["popmax_af"].min().to_dict()
        prot_counts = gdf[gdf["prot_short"].notna() & (gdf["prot_short"] != "") & (gdf["prot_short"] != "nan")].groupby("prot_short").size()
        multi_keys = set(prot_counts[prot_counts > 1].index)
        ch_g = m7[m7["GENE"] == g].copy()
        ch_g["gnomad_af_raw"] = ch_g["PROTEIN_CHANGE"].astype(str).map(prot_max_af)
        ch_g["gnomad_popmax_raw"] = ch_g["PROTEIN_CHANGE"].astype(str).map(prot_max_popmax)
        ch_g["gnomad_popmax_min"] = ch_g["PROTEIN_CHANGE"].astype(str).map(prot_min_popmax)
        matched = ch_g[ch_g["gnomad_af_raw"].notna()]
        unmatched_df = ch_g[ch_g["gnomad_af_raw"].isna()]
        n_m = len(ch_g)
        n_matched = len(matched)
        n_unmatched = len(unmatched_df)
        n_splice_total_unm = int(unmatched_df["MUTATION_TYPE"].isin(["Splice_Site", "Splice_Region"]).sum())
        n_splice_label_unm = int(unmatched_df["PROTEIN_CHANGE"].astype(str).str.contains("splice", case=False, na=False).sum())
        gnomad_audit["legacy_hgvsp_sensitivity_msk"][g] = {
            "n_msk_ch23_muts": n_m,
            "matched_hgvsp_k": n_matched,
            "matched_hgvsp_pct": round(100.0 * n_matched / max(1, n_m), 1),
            "matched_multi_allele_key_k": int(matched["PROTEIN_CHANGE"].astype(str).isin(multi_keys).sum()),
            "unmatched_k": n_unmatched,
            "unmatched_splice_altering_total_k": n_splice_total_unm,
            "unmatched_explicit_splice_label_k": n_splice_label_unm,
            "matched_evade_global_lt_0_1pct_k": int((matched["gnomad_af_raw"] < 0.001).sum()),
            "matched_evade_popmax_lt_0_1pct_k": int((matched["gnomad_popmax_raw"] < 0.001).sum()),
            "matched_evade_popmax_min_k": int((matched["gnomad_popmax_min"] < 0.001).sum()),
        }

    # Primary coordinate-lifted matching on MSK-CH-2023 (11,983 records)
    cls_res: dict[str, dict[str, int]] = {}
    del_zero_based_corrected = 0
    hg38_ref_assembly_diff = 0

    for g in CHIP_7:
        sub = m7[m7["GENE"] == g]
        n_tot = len(sub)
        n_res = n_miss = n_pass = n_fail_only = n_fail_pop01 = n_ac0 = 0
        n_flag_glob = n_flag_pop = 0
        max_gaf = 0.0
        for _, r in sub.iterrows():
            mt = str(r["MUTATION_TYPE"])
            cr = cls_res.setdefault(mt, {"total": 0, "lifted": 0, "missing_source_alleles": 0, "in_qc_pass": 0, "in_qc_fail_only": 0, "true_ac0": 0, "popmax_flagged": 0})
            cr["total"] += 1
            rf_raw = r["REF_ALLELE"]
            al_raw = r["ALT_ALLELE"]
            if pd.isna(rf_raw) or pd.isna(al_raw) or str(rf_raw).strip() == "" or str(al_raw).strip() == "":
                n_miss += 1
                cr["missing_source_alleles"] += 1
                gnomad_audit["source_missing_allele_records"].append({
                    "gene": g, "chr": str(r["CHR"]), "start_pos": int(r["START_POS"]),
                    "end_pos": int(r["END_POS"]), "mutation_type": mt, "protein_change": str(r["PROTEIN_CHANGE"]),
                })
                continue

            rf = str(rf_raw).strip().upper()
            al = str(al_raw).strip().upper()
            c = "chr" + str(r["CHR"])
            s1, e1 = int(r["START_POS"]), int(r["END_POS"])

            if rf == "-":
                lift = lift_1based(c, s1, s1)
                assert lift is not None and lift[3] == "+"
                p38 = lift[1]
                anc38 = get_base("hg38", g, p38, 1)
                v_key = vt_normalize("hg38", g, p38, anc38, anc38 + al)
            elif al == "-":
                if get_base("hg19", g, s1, len(rf)) == rf:
                    ds = s1
                else:
                    assert get_base("hg19", g, s1 + 1, len(rf)) == rf
                    ds = s1 + 1
                    del_zero_based_corrected += 1
                de = ds + len(rf) - 1
                anc19 = get_base("hg19", g, ds - 1, 1)
                lift = lift_1based(c, ds - 1, de)
                assert lift is not None and lift[3] == "+"
                p38 = lift[1]
                obs38 = get_base("hg38", g, p38, 1 + len(rf))
                if obs38 != anc19 + rf:
                    hg38_ref_assembly_diff += 1
                v_key = vt_normalize("hg38", g, p38, obs38, obs38[0])
            else:
                assert get_base("hg19", g, s1, len(rf)) == rf
                lift = lift_1based(c, s1, e1)
                assert lift is not None and lift[3] == "+"
                p38 = lift[1]
                if get_base("hg38", g, p38, len(rf)) != rf:
                    hg38_ref_assembly_diff += 1
                v_key = vt_normalize("hg38", g, p38, rf, al)

            n_res += 1
            cr["lifted"] += 1
            hit_pass = gn_pass_maps[g].get(v_key)
            if hit_pass is not None:
                n_pass += 1
                cr["in_qc_pass"] += 1
                af, pm, vid, ac = hit_pass
                max_gaf = max(max_gaf, af)
                if af >= 0.001:
                    n_flag_glob += 1
                if pm >= 0.001:
                    n_flag_pop += 1
                    cr["popmax_flagged"] += 1
                    gnomad_audit["flagged_msk_details"].append({
                        "gene": g, "protein_change": str(r["PROTEIN_CHANGE"]),
                        "mutation_type": mt, "variant_id_grch38": vid,
                        "global_af": af, "popmax_af": pm,
                    })
            elif v_key in gn_fail_maps[g]:
                n_fail_only += 1
                cr["in_qc_fail_only"] += 1
                _, pm_f, _ = gn_fail_maps[g][v_key]
                if pm_f >= 0.001:
                    n_fail_pop01 += 1
            else:
                n_ac0 += 1
                cr["true_ac0"] += 1

        gnomad_audit["coordinate_lifted_msk"][g] = {
            "n_msk_ch23_muts": n_tot,
            "lifted_resolved_k": n_res,
            "lifted_resolved_pct": round(100.0 * n_res / max(1, n_tot), 2),
            "missing_source_alleles_k": n_miss,
            "in_gnomad_qc_pass_k": n_pass,
            "in_gnomad_qc_fail_only_k": n_fail_only,
            "qc_fail_popmax_ge_0_1pct_k": n_fail_pop01,
            "true_ac0_unobserved_k": n_ac0,
            "max_observed_global_af": round(max_gaf, 6),
            "evade_global_lt_0_1pct_k": n_res - n_flag_glob,
            "evade_global_lt_0_1pct_pct": round(100.0 * (n_res - n_flag_glob) / max(1, n_res), 2),
            "evade_popmax_lt_0_1pct_k": n_res - n_flag_pop,
            "evade_popmax_lt_0_1pct_pct": round(100.0 * (n_res - n_flag_pop) / max(1, n_res), 2),
            "popmax_flagged_ge_0_1pct_k": n_flag_pop,
        }

    # Coordinate-level GRCh38 gnomAD v4.1 matching on Magee 7-gene plasma CH variants (8,423 calls)
    dm_ch7 = df_magee[(df_magee["gene"].isin(CHIP_7)) & (df_magee["Variant.Classification"] == "CH")].copy()
    for g in CHIP_7:
        sub = dm_ch7[dm_ch7["gene"] == g]
        n_tot = len(sub)
        n_pass = n_fail_only = n_fail_pop01 = n_ac0 = n_flag_glob = n_flag_pop = ref_mm = 0
        max_gaf = 0.0
        for _, r in sub.iterrows():
            p38 = int(r["position"])
            rf = str(r["refValue"]).strip().upper()
            al = str(r["altValue"]).strip().upper()
            if get_base("hg38", g, p38, len(rf)) != rf:
                ref_mm += 1
            v_key = vt_normalize("hg38", g, p38, rf, al)
            hit_pass = gn_pass_maps[g].get(v_key)
            if hit_pass is not None:
                n_pass += 1
                af, pm, vid, ac = hit_pass
                max_gaf = max(max_gaf, af)
                if af >= 0.001:
                    n_flag_glob += 1
                if pm >= 0.001:
                    n_flag_pop += 1
                    gnomad_audit["flagged_magee_details"].append({
                        "gene": g, "protein_change": str(r["proteinChange"]),
                        "variant_id_grch38": vid, "global_af": af, "popmax_af": pm,
                    })
            elif v_key in gn_fail_maps[g]:
                n_fail_only += 1
                if gn_fail_maps[g][v_key][1] >= 0.001:
                    n_fail_pop01 += 1
            else:
                n_ac0 += 1
        assert ref_mm == 0
        gnomad_audit["coordinate_grch38_magee_plasma"][g] = {
            "n_plasma_ch_variants": n_tot,
            "in_gnomad_qc_pass_k": n_pass,
            "in_gnomad_qc_fail_only_k": n_fail_only,
            "qc_fail_popmax_ge_0_1pct_k": n_fail_pop01,
            "true_ac0_unobserved_k": n_ac0,
            "max_observed_global_af": round(max_gaf, 6),
            "evade_global_lt_0_1pct_k": n_tot - n_flag_glob,
            "evade_global_lt_0_1pct_pct": round(100.0 * (n_tot - n_flag_glob) / max(1, n_tot), 2),
            "evade_popmax_lt_0_1pct_k": n_tot - n_flag_pop,
            "evade_popmax_lt_0_1pct_pct": round(100.0 * (n_tot - n_flag_pop) / max(1, n_tot), 2),
            "popmax_flagged_ge_0_1pct_k": n_flag_pop,
        }

    # Totals & sanity assertions
    msk_c = gnomad_audit["coordinate_lifted_msk"]
    tot_msk = sum(d["n_msk_ch23_muts"] for d in msk_c.values())
    tot_res = sum(d["lifted_resolved_k"] for d in msk_c.values())
    tot_miss = sum(d["missing_source_alleles_k"] for d in msk_c.values())
    tot_pass = sum(d["in_gnomad_qc_pass_k"] for d in msk_c.values())
    tot_fail = sum(d["in_gnomad_qc_fail_only_k"] for d in msk_c.values())
    tot_ac0 = sum(d["true_ac0_unobserved_k"] for d in msk_c.values())
    tot_ev_g = sum(d["evade_global_lt_0_1pct_k"] for d in msk_c.values())
    tot_ev_p = sum(d["evade_popmax_lt_0_1pct_k"] for d in msk_c.values())
    assert tot_msk == 11983 and tot_res == 11979 and tot_miss == 4
    assert tot_pass + tot_fail + tot_ac0 == tot_res

    mg_c = gnomad_audit["coordinate_grch38_magee_plasma"]
    mg_tot = sum(d["n_plasma_ch_variants"] for d in mg_c.values())
    mg_pass = sum(d["in_gnomad_qc_pass_k"] for d in mg_c.values())
    mg_fail = sum(d["in_gnomad_qc_fail_only_k"] for d in mg_c.values())
    mg_ac0 = sum(d["true_ac0_unobserved_k"] for d in mg_c.values())
    mg_ev_g = sum(d["evade_global_lt_0_1pct_k"] for d in mg_c.values())
    mg_ev_p = sum(d["evade_popmax_lt_0_1pct_k"] for d in mg_c.values())
    assert mg_tot == 8423 and (mg_pass + mg_fail + mg_ac0) == mg_tot

    gnomad_audit["msk_class_resolution"] = cls_res
    gnomad_audit["summary_totals"] = {
        "msk_total": tot_msk,
        "msk_lifted_resolved": tot_res,
        "msk_missing_source_alleles": tot_miss,
        "msk_del_zero_based_corrected": del_zero_based_corrected,
        "msk_hg38_ref_assembly_diff": hg38_ref_assembly_diff,
        "msk_in_qc_pass": tot_pass,
        "msk_in_qc_fail_only": tot_fail,
        "msk_true_ac0": tot_ac0,
        "msk_evade_global_k": tot_ev_g,
        "msk_evade_popmax_k": tot_ev_p,
        "msk_popmax_flagged_k": tot_res - tot_ev_p,
        "msk_conservative_all11983_lower_bound_pct": round(100.0 * tot_ev_p / tot_msk, 2),
        "msk_conservative_all11983_upper_bound_pct": round(100.0 * (tot_ev_p + tot_miss) / tot_msk, 2),
        "magee_total_7g_ch": mg_tot,
        "magee_in_qc_pass": mg_pass,
        "magee_in_qc_fail_only": mg_fail,
        "magee_true_ac0": mg_ac0,
        "magee_evade_global_k": mg_ev_g,
        "magee_evade_popmax_k": mg_ev_p,
        "magee_popmax_flagged_k": mg_tot - mg_ev_p,
    }
    print(
        f"[gnomAD v4.1 Liftover] MSK resolved={tot_res:,}/{tot_msk:,} ({100*tot_res/tot_msk:.2f}%): "
        f"PASS={tot_pass:,}, QC-FAIL={tot_fail:,}, true AC=0={tot_ac0:,} | popmax<0.1%={tot_ev_p:,}/{tot_res:,} ({100*tot_ev_p/tot_res:.2f}%)"
    )
    print(
        f"[gnomAD v4.1 GRCh38]   Magee plasma CH={mg_tot:,}: "
        f"PASS={mg_pass:,}, QC-FAIL={mg_fail:,}, true AC=0={mg_ac0:,} | popmax<0.1%={mg_ev_p:,}/{mg_tot:,} ({100*mg_ev_p/mg_tot:.2f}%)"
    )
    return gnomad_audit


def compute_empirical_plasma_benchmarks() -> tuple[dict[str, Any], pd.DataFrame]:
    ext_dir = RAW_DIR / "external_plasma_benchmarks"

    # Benchmark 1: Jensen et al. (PMC7645740, N=69 advanced prostate cancer, VAF >= 2%)
    j_n_pts, j_pts_any_ch, j_pts_parpi_ch = 69, 13, 7
    j_parpi_n_ch, j_parpi_n_som_non_ch, j_parpi_n_germ = 8, 9, 6
    j_parpi_n_som_class = j_parpi_n_ch + j_parpi_n_som_non_ch
    j_parpi_n_class = j_parpi_n_som_class + j_parpi_n_germ
    j_parpi_n_rep = 23
    assert j_parpi_n_ch <= j_parpi_n_som_class <= j_parpi_n_class <= j_parpi_n_rep

    jensen = {
        "citation": "Jensen K et al., JAMA Oncol 2021;7(1):107-110",
        "pmid": "33151258",
        "pmcid": "PMC7645740",
        "doi": "10.1001/jamaoncol.2020.5161",
        "n_patients": j_n_pts,
        "patient_level": {
            "any_chip_vaf2": wilson_pct_dict(j_pts_any_ch, j_n_pts, dec=1),
            "parpi_gene_chip": {
                **wilson_pct_dict(j_pts_parpi_ch, j_n_pts, dec=1),
                "gene_breakdown_patients": {"ATM": 5, "BRCA2": 1, "CHEK2": 1},
            },
        },
        "variant_level_parpi_genes": {
            "n_ch": j_parpi_n_ch,
            "n_tumor_somatic": j_parpi_n_som_non_ch,
            "n_germline": j_parpi_n_germ,
            "n_unknown": 0,
            "n_somatic_classified": j_parpi_n_som_class,
            "n_classified": j_parpi_n_class,
            "n_reportable": j_parpi_n_rep,
            "monotonicity_pass": bool(j_parpi_n_ch <= j_parpi_n_som_class <= j_parpi_n_class <= j_parpi_n_rep),
            "ch_of_somatic_classified": wilson_pct_dict(j_parpi_n_ch, j_parpi_n_som_class, dec=1),
            "ch_of_all_reportable": wilson_pct_dict(j_parpi_n_ch, j_parpi_n_rep, dec=1),
            "plasma_only_ppv_true_pos": wilson_pct_dict(j_parpi_n_som_non_ch + j_parpi_n_germ, j_parpi_n_rep, dec=1),
        },
    }

    # Benchmark 2: Magee et al. (PMC12209822, N=16,812, Supplemental Table 2 CSV)
    df_m = pd.read_csv(ext_dir / "PMC12209822_ccr-24-3335_supplemental_table_2_suppts2.csv", low_memory=False)
    m_n_pts = 16812

    vaf_bands_5 = [
        ("<1%", -1.0, 1.0),
        ("1-2%", 1.0, 2.0),
        ("2-5%", 2.0, 5.0),
        ("5-10%", 5.0, 10.0),
        ("≥10%", 10.0, 1000.0),
    ]

    def summarize_magee_subset(sub: pd.DataFrame, label: str, include_vaf5: bool = False) -> dict[str, Any]:
        n_ch = int((sub["Variant.Classification"] == "CH").sum())
        n_tu = int((sub["Variant.Classification"] == "Tumor").sum())
        n_ge = int((sub["Variant.Classification"] == "Germline").sum())
        n_un = int((sub["Variant.Classification"] == "Unknown").sum())
        n_som_cl = n_ch + n_tu
        n_cl = n_ch + n_tu + n_ge
        n_rep = int(len(sub))
        assert n_ch <= n_som_cl <= n_cl <= n_rep and n_rep == n_cl + n_un

        sub_som = sub[sub["Variant.Classification"].isin(["CH", "Tumor"])]
        boot_som = clustered_bootstrap_ci(sub_som["ID"].to_numpy(), (sub_som["Variant.Classification"] == "CH").to_numpy(), n_boot=1000, seed=42, dec=1)
        boot_rep = clustered_bootstrap_ci(sub["ID"].to_numpy(), (sub["Variant.Classification"] == "CH").to_numpy(), n_boot=1000, seed=42, dec=1)

        # Patient-level gene CH attribution (directly comparable to patient-level benchmarks!)
        p_ch_set = set(sub.loc[sub["Variant.Classification"] == "CH", "ID"])
        p_tu_set = set(sub.loc[sub["Variant.Classification"] == "Tumor", "ID"])
        p_som_union = p_ch_set | p_tu_set
        p_rep_union = set(sub["ID"])
        pt_n11 = len(p_ch_set & p_tu_set)
        pt_n10 = len(p_ch_set - p_tu_set)
        pt_n01 = len(p_tu_set - p_ch_set)
        pt_level = {
            "n_patients_ch": len(p_ch_set),
            "n_patients_tumor": len(p_tu_set),
            "n_patients_both_ch_and_tumor": pt_n11,
            "n_patients_somatic_union": len(p_som_union),
            "n_patients_reportable_union": len(p_rep_union),
            "ch_of_somatic_patients_wilson": wilson_pct_dict(len(p_ch_set), len(p_som_union), dec=1),
            "ch_only_of_somatic_patients_wilson": wilson_pct_dict(pt_n10, len(p_som_union), dec=1),
            "ch_of_reportable_patients_wilson": wilson_pct_dict(len(p_ch_set), len(p_rep_union), dec=1),
            "patient_ratio_ci": patient_ratio_ci_dict(pt_n11, pt_n10, pt_n01, dec=1),
            "prevalence_of_16812": wilson_pct_dict(len(p_ch_set), m_n_pts, dec=2),
        }

        sub_dr = sub[sub["exclude.from.drug.rules"] == False]
        dr_ch = int((sub_dr["Variant.Classification"] == "CH").sum())
        dr_tu = int((sub_dr["Variant.Classification"] == "Tumor").sum())
        dr_sc = dr_ch + dr_tu
        ex_ch = n_ch - dr_ch

        sub2 = sub[sub["Plasma.Variant.Frequency"] >= 2.0]
        n2_ch = int((sub2["Variant.Classification"] == "CH").sum())
        n2_tu = int((sub2["Variant.Classification"] == "Tumor").sum())
        n2_ge = int((sub2["Variant.Classification"] == "Germline").sum())
        n2_sc = n2_ch + n2_tu
        n2_cl = n2_ch + n2_tu + n2_ge
        n2_rep = int(len(sub2))
        assert n2_ch <= n2_sc <= n2_cl <= n2_rep

        out = {
            "label": label,
            "n_ch": n_ch, "n_tumor": n_tu, "n_germline": n_ge, "n_unknown": n_un,
            "n_somatic_classified": n_som_cl, "n_classified": n_cl, "n_reportable": n_rep,
            "monotonicity_pass": bool(n_ch <= n_som_cl <= n_cl <= n_rep),
            "ch_of_somatic_classified": wilson_pct_dict(n_ch, n_som_cl, dec=1),
            "ch_of_somatic_clustered_ci": boot_som,
            "ch_of_reportable": wilson_pct_dict(n_ch, n_rep, dec=1),
            "ch_of_reportable_clustered_ci": boot_rep,
            "unique_patients_with_ch": len(p_ch_set),
            "patient_prevalence_of_16812": wilson_pct_dict(len(p_ch_set), m_n_pts, dec=2),
            "patient_level": pt_level,
            "drug_rule_excluded_ch": ex_ch,
            "drug_rule_eligible_ch_of_somatic": wilson_pct_dict(dr_ch, dr_sc, dec=1),
            "plasma_vf_ge2": {
                "n_ch": n2_ch, "n_tumor": n2_tu, "n_somatic_classified": n2_sc, "n_classified": n2_cl, "n_reportable": n2_rep,
                "monotonicity_pass": bool(n2_ch <= n2_sc <= n2_cl <= n2_rep),
                "ch_of_somatic_classified": wilson_pct_dict(n2_ch, n2_sc, dec=1),
                "ch_of_reportable": wilson_pct_dict(n2_ch, n2_rep, dec=1),
            },
        }
        if include_vaf5:
            bands_out = {}
            tot_k_b = tot_n_b = 0
            for blbl, vlo, vhi in vaf_bands_5:
                sb = sub_som[(sub_som["Plasma.Variant.Frequency"] >= vlo) & (sub_som["Plasma.Variant.Frequency"] < vhi)]
                kb = int((sb["Variant.Classification"] == "CH").sum())
                nb = len(sb)
                tot_k_b += kb
                tot_n_b += nb
                b_boot = clustered_bootstrap_ci(sb["ID"].to_numpy(), (sb["Variant.Classification"] == "CH").to_numpy(), n_boot=1000, seed=42, dec=1) if nb > 0 else {"pct": None, "ci_lo": None, "ci_hi": None, "n_unique_patients": 0}
                bands_out[blbl] = {
                    "n_ch": kb, "n_somatic_classified": nb,
                    "wilson": wilson_pct_dict(kb, nb, dec=1),
                    "clustered_ci": b_boot,
                }
            assert tot_k_b == n_ch and tot_n_b == n_som_cl
            out["plasma_vaf_5bands"] = bands_out
        return out

    genes_eval = CHIP_7 + ["BRCA2", "BRCA1", "JAK2", "SF3B1", "U2AF1", "KRAS", "BRAF", "EGFR"]
    by_gene = {g: summarize_magee_subset(df_m[df_m["gene"] == g], g, include_vaf5=(g in CHIP_7 + ["BRCA2", "BRCA1"])) for g in genes_eval}
    aggregates = {
        "ALL_REPORTABLE_PANEL": summarize_magee_subset(df_m, "ALL_REPORTABLE_PANEL", include_vaf5=True),
        "CANONICAL_CHIP7": summarize_magee_subset(df_m[df_m["gene"].isin(CHIP_7)], "CANONICAL_CHIP7", include_vaf5=True),
        "TIER1_PARPI_ATM_CHEK2": summarize_magee_subset(df_m[df_m["gene"].isin(["ATM", "CHEK2"])], "TIER1_PARPI_ATM_CHEK2", include_vaf5=True),
    }

    hotspots = {}
    for g, hname in [("KRAS", "KRAS G12/G13"), ("EGFR", "EGFR L858R"), ("BRAF", "BRAF V600E")]:
        sub_g = df_m[df_m["gene"] == g]
        hm = sub_g["proteinChange"].apply(lambda x: is_neg_ctrl_hotspot(g, x))
        hotspots[hname] = summarize_magee_subset(sub_g[hm], hname)

    magee = {
        "citation": "Magee D et al., Clin Cancer Res 2025;31(13):2710-2718",
        "pmid": "39932457",
        "pmcid": "PMC12209822",
        "doi": "10.1158/1078-0432.CCR-24-3335",
        "supp_table2_doi": "10.1158/1078-0432.29444837",
        "n_patients": m_n_pts,
        "n_cancer_types": 49,
        "n_patients_with_any_reportable_variant": int(df_m["ID"].nunique()),
        "aggregates": aggregates,
        "by_gene": by_gene,
        "negative_hotspot_controls": hotspots,
    }

    r_rows = [
        {"study": "Jensen_PMC7645740", "metric": "Patient_Any_CH", "n_ch": j_pts_any_ch, "n_somatic": j_n_pts, "n_classified": j_n_pts, "n_reportable": j_n_pts},
        {"study": "Jensen_PMC7645740", "metric": "Patient_PARPi_CH", "n_ch": j_pts_parpi_ch, "n_somatic": j_n_pts, "n_classified": j_n_pts, "n_reportable": j_n_pts},
        {"study": "Jensen_PMC7645740", "metric": "Variant_PARPi_Genes", "n_ch": j_parpi_n_ch, "n_somatic": j_parpi_n_som_class, "n_classified": j_parpi_n_class, "n_reportable": j_parpi_n_rep},
    ]
    for g in CHIP_7 + ["BRCA2", "BRCA1", "KRAS", "BRAF", "EGFR"]:
        dg = by_gene[g]
        r_rows.append({"study": "Magee_PMC12209822", "metric": g, "n_ch": dg["n_ch"], "n_somatic": dg["n_somatic_classified"], "n_classified": dg["n_classified"], "n_reportable": dg["n_reportable"]})
        v2 = dg["plasma_vf_ge2"]
        r_rows.append({"study": "Magee_VF2", "metric": g, "n_ch": v2["n_ch"], "n_somatic": v2["n_somatic_classified"], "n_classified": v2["n_classified"], "n_reportable": v2["n_reportable"]})
    da = aggregates["ALL_REPORTABLE_PANEL"]
    r_rows.append({"study": "Magee_PMC12209822", "metric": "ALL_REPORTABLE_PANEL", "n_ch": da["n_ch"], "n_somatic": da["n_somatic_classified"], "n_classified": da["n_classified"], "n_reportable": da["n_reportable"]})
    pd.DataFrame(r_rows).to_csv(R_IN_DIR / "plasma_wbc_benchmarks.csv", index=False)

    return {"jensen_pmc7645740": jensen, "magee_pmc12209822": magee}, df_m


def main() -> None:
    print("=========================================================================")
    print("Pan-Cancer Clonal Hematopoiesis Tumor-Only Audit — Analysis Engine")
    print("=========================================================================")

    ch23_cp, ch23_cs, ch23_mut = load_cohort_bundle("msk_ch_2023")
    ch20_cp, ch20_cs, ch20_mut = load_cohort_bundle("msk_ch_2020")
    m50_cp, m50_cs, m50_mut = load_cohort_bundle("msk_impact_50k_2026")
    ori_cp, ori_cs, ori_mut = load_cohort_bundle("pan_origimed_2020")
    tcga_cp, tcga_cs, tcga_mut = load_cohort_bundle("tcga_pancan_2018", prefix="tcga32_")
    pc_cp, pc_cs, pc_mut = load_cohort_bundle("pancan_pcawg_2020")
    um_cp, um_cs, um_mut = load_cohort_bundle("metastatic_solid_tumors_mich_2017")
    pg_cp, pg_cs, pg_mut = load_cohort_bundle("pog570_bcgsc_2020")

    ch23_pt, _ = build_patient_gene_matrix(ch23_cp, ch23_cs, ch23_mut, "MSK_CH_2023", exclude_heme=False)
    ch20_pt, _ = build_patient_gene_matrix(ch20_cp, ch20_cs, ch20_mut, "MSK_CH_2020", exclude_heme=False)
    m50_pt, _ = build_patient_gene_matrix(m50_cp, m50_cs, m50_mut, "MSK_50K", exclude_heme=False)
    ori_pt, ori_heme = build_patient_gene_matrix(ori_cp, ori_cs, ori_mut, "OrigiMed", exclude_heme=True)
    tcga_pt, tcga_heme = build_patient_gene_matrix(tcga_cp, tcga_cs, tcga_mut, "TCGA_32", exclude_heme=True)
    pc_pt_gross, pc_heme = build_patient_gene_matrix(pc_cp, pc_cs, pc_mut, "PCAWG", exclude_heme=True)
    um_pt, um_heme = build_patient_gene_matrix(um_cp, um_cs, um_mut, "UMich_Met500", exclude_heme=True)
    pg_pt, pg_heme = build_patient_gene_matrix(pg_cp, pg_cs, pg_mut, "POG570", exclude_heme=True)

    # Truly exclude 794 TCGA-US overlapping patients from PCAWG BEFORE gene-rate & correlation calculations!
    pc_proj = pc_pt_gross.get("PROJECT_CODE", pd.Series("", index=pc_pt_gross.index)).astype(str)
    pc_is_tcga_us = pc_proj.str.contains("-US$", regex=True, na=False)
    pc_tcga_ov_solid = int(pc_is_tcga_us.sum())
    pc_pt = pc_pt_gross[~pc_is_tcga_us].copy()
    assert pc_tcga_ov_solid == 794 and len(pc_pt) == 1629

    p_ch23, p_ch20, p_m50 = set(ch23_pt["PATIENT_ID"]), set(ch20_pt["PATIENT_ID"]), set(m50_pt["PATIENT_ID"])
    msk_union = p_ch23 | p_ch20 | p_m50
    ch23_m50_ov = p_ch23 & p_m50
    ch23_ch20_ov = p_ch23 & p_ch20
    triple_ov = p_ch23 & p_ch20 & p_m50

    ch23_no341_ids = set(ch23_cs.loc[ch23_cs["GENE_PANEL"] != "IMPACT341", "PATIENT_ID"])
    m50_no341_ids = set(m50_cs.loc[m50_cs["GENE_PANEL"] != "IMPACT341", "PATIENT_ID"])
    ov_ppm1d_covered = ch23_m50_ov & ch23_no341_ids & m50_no341_ids
    m50_single_spec_ids = set(m50_cs.groupby("PATIENT_ID").size()[lambda s: s == 1].index)

    non_msk_solid_gross = len(tcga_pt) + len(ori_pt) + len(pc_pt_gross) + len(um_pt) + len(pg_pt)
    non_msk_solid_dedup = len(tcga_pt) + len(ori_pt) + len(pc_pt) + len(um_pt) + len(pg_pt)
    assert non_msk_solid_dedup == non_msk_solid_gross - pc_tcga_ov_solid == 23587

    inventory = {
        "msk_ch_2023_patients": len(ch23_pt),
        "msk_ch_2020_patients": len(ch20_pt),
        "msk_impact_50k_patients": len(m50_pt),
        "msk_impact_50k_samples": len(m50_cs),
        "msk_ch23_ch20_overlap": len(ch23_ch20_ov),
        "msk_ch23_m50k_direct_matched_pairs": len(ch23_m50_ov),
        "msk_ch23_m50k_ppm1d_covered_non341": len(ov_ppm1d_covered),
        "msk_ch23_m50k_impact341_excluded": len(ch23_m50_ov) - len(ov_ppm1d_covered),
        "msk_triple_overlap_ch23_ch20_m50k": len(triple_ov),
        "msk_unique_union_patients": len(msk_union),
        "tcga_solid_patients": len(tcga_pt),
        "tcga_heme_excluded": tcga_heme,
        "origimed_solid_patients": len(ori_pt),
        "origimed_heme_excluded": ori_heme,
        "origimed_ppm1d_excluded_from_panel": True,
        "pcawg_solid_gross_patients": len(pc_pt_gross),
        "pcawg_solid_tcga_us_excluded": pc_tcga_ov_solid,
        "pcawg_solid_dedup_non_tcga_patients": len(pc_pt),
        "pcawg_heme_excluded": pc_heme,
        "umich_met500_solid_patients": len(um_pt),
        "pog570_solid_patients": len(pg_pt),
        "pog570_heme_excluded": pg_heme,
        "non_msk_solid_gross_patients": non_msk_solid_gross,
        "non_msk_solid_dedup_patients": non_msk_solid_dedup,
        "external_plasma_jensen_patients": 69,
        "external_plasma_magee_patients": 16812,
        "gnomad_v4_1_individuals": 807162,
    }
    print(f"[INVENTORY] MSK Unique={len(msk_union):,} (CH23∩M50K={len(ch23_m50_ov):,}, PPM1D-covered={len(ov_ppm1d_covered):,}, triple={len(triple_ov):,}) | "
          f"Non-MSK Solid dedup={non_msk_solid_dedup:,} (PCAWG non-TCGA={len(pc_pt):,} after excluding {pc_tcga_ov_solid} TCGA-US)")

    # Cohort gene rates (panel-aware; PCAWG uses truly deduplicated non-TCGA N=1,629!)
    cohort_gene_rates = {}
    for cname, df_c in [
        ("MSK_CH_2023", ch23_pt), ("MSK_CH_2020", ch20_pt), ("MSK_50K", m50_pt),
        ("TCGA_32", tcga_pt), ("OrigiMed", ori_pt), ("PCAWG_nonTCGA", pc_pt),
        ("PCAWG_gross_ref", pc_pt_gross), ("UMich_Met500", um_pt), ("POG570", pg_pt),
    ]:
        g_stats = {}
        for g in CHIP_7 + NEG_CTRL_3:
            if cname == "OrigiMed" and g == "PPM1D":
                g_stats[g] = {"k": None, "n": len(df_c), "pct": None, "ci_lo": None, "ci_hi": None, "panel_covered": False}
                continue
            if g == "PPM1D" and cname in ("MSK_CH_2023", "MSK_50K"):
                cov_ids = ch23_no341_ids if cname == "MSK_CH_2023" else m50_no341_ids
                sub_c = df_c[df_c["PATIENT_ID"].isin(cov_ids)]
            else:
                sub_c = df_c
            k = int(sub_c[f"g_{g}"].sum())
            g_stats[g] = {**wilson_pct_dict(k, len(sub_c), dec=3), "panel_covered": True}
        cov_genes_lbl = "ANY_COVERED_6G" if cname == "OrigiMed" else "ANY_CHIP7"
        g_stats[cov_genes_lbl] = wilson_pct_dict(int(df_c["any_chip7"].sum()), len(df_c), dec=2)
        g_stats["n_cohort"] = len(df_c)
        cohort_gene_rates[cname] = g_stats

    # Strict Per-Variant Joint Condition + Separate-Max Forensic Audit
    ch23_m = ch23_mut.copy()
    for col in ["TUMOR_ALT", "TUMOR_REF", "NORMAL_ALT", "NORMAL_REF"]:
        ch23_m[col] = pd.to_numeric(ch23_m[col], errors="coerce")
    ch23_m["t_dep"] = ch23_m["TUMOR_ALT"] + ch23_m["TUMOR_REF"]
    ch23_m["n_dep"] = ch23_m["NORMAL_ALT"] + ch23_m["NORMAL_REF"]
    ch23_m["t_vaf"] = ch23_m["TUMOR_ALT"] / ch23_m["t_dep"].replace(0, np.nan)
    ch23_m["n_vaf"] = ch23_m["NORMAL_ALT"] / ch23_m["n_dep"].replace(0, np.nan)
    ch23_m["vaf_ratio"] = ch23_m["t_vaf"] / ch23_m["n_vaf"].clip(lower=0.001)
    ch23_lin_map = ch23_pt.set_index("PATIENT_ID")["lineage"].to_dict()
    m50_pur_map = m50_pt.dropna(subset=["purity"]).set_index("PATIENT_ID")["purity"].to_dict()
    ch23_m["lineage"] = ch23_m["PATIENT_ID"].map(ch23_lin_map).fillna("Missing_Cancer_Type")
    ch23_m["m50_purity"] = ch23_m["PATIENT_ID"].map(m50_pur_map)

    vaf_eval = ch23_m[ch23_m["t_vaf"].notna() & ch23_m["n_vaf"].notna() & (ch23_m["t_dep"] >= 30) & (ch23_m["n_dep"] >= 30)].copy()
    thr_rules = [
        ("vaf1_alt5", 0.01, 5), ("vaf2_alt5", 0.02, 5), ("vaf2_alt8", 0.02, 8),
        ("vaf2_alt10", 0.02, 10), ("vaf5_alt8", 0.05, 8), ("vaf10_alt8", 0.10, 8),
    ]
    for rname, vthr, athr in thr_rules:
        vaf_eval[f"joint_{rname}"] = (vaf_eval["t_vaf"] >= vthr) & (vaf_eval["TUMOR_ALT"] >= athr)

    ve7 = vaf_eval[vaf_eval["GENE"].isin(CHIP_7)].copy()
    pg_sizes = ve7.groupby(["PATIENT_ID", "GENE"]).size()
    pm_legacy = ve7.groupby(["PATIENT_ID", "GENE"]).agg(max_t_vaf=("t_vaf", "max"), max_t_alt=("TUMOR_ALT", "max"))
    bug_audit = {
        "total_canonical_muts_ch23": int(ch23_m["GENE"].isin(CHIP_7).sum()),
        "evaluable_paired_bam_muts_ch23": int(len(ve7)),
        "excluded_zero_depth_muts": int(ch23_m["GENE"].isin(CHIP_7).sum() - len(ve7)),
        "max_observed_tumor_to_blood_vaf_ratio": round(float(ve7["vaf_ratio"].max()), 5),
        "total_patient_gene_pairs_full_ch23": int(len(pg_sizes)),
        "multi_variant_patient_gene_pairs_full_ch23": int((pg_sizes >= 2).sum()),
        "total_patient_gene_pairs_matched_40869": int(ve7[ve7["PATIENT_ID"].isin(ch23_m50_ov)].groupby(["PATIENT_ID", "GENE"]).ngroups),
        "thresholds": {},
    }
    for rname, vthr, athr in thr_rules:
        legacy_flag = (pm_legacy["max_t_vaf"] >= vthr) & (pm_legacy["max_t_alt"] >= athr)
        joint_flag = ve7.groupby(["PATIENT_ID", "GENE"])[f"joint_{rname}"].any()
        disc = [{"patient_id": pid, "gene": g} for pid, g in legacy_flag[legacy_flag != joint_flag].index.tolist()]
        bug_audit["thresholds"][rname] = {
            "vaf_min": vthr, "alt_min": athr,
            "legacy_separate_max_pairs": int(legacy_flag.sum()),
            "strict_joint_pairs": int(joint_flag.sum()),
            "delta_pairs_removed": int(legacy_flag.sum() - joint_flag.sum()),
            "discordant_pairs": disc,
        }

    blood_vaf_strata = {}
    for blbl, lo, hi in [("<4%", 0.0, 0.04), ("4–10%", 0.04, 0.10), ("≥10%", 0.10, 1.01)]:
        sub_b = ve7[(ve7["n_vaf"] >= lo) & (ve7["n_vaf"] < hi)]
        blood_vaf_strata[blbl] = wilson_pct_dict(int(sub_b["joint_vaf2_alt5"].sum()), len(sub_b), dec=1)

    # Same-patient direct matched pairs (N=40,869; PPM1D restricted to N=38,791 non-IMPACT341 covered pairs!)
    m50_ns = m50_mut[(~m50_mut["MUTATION_TYPE"].isin(SILENT_TYPES)) & (m50_mut["MUTATION_STATUS"].fillna("") != "UNKNOWN") & (m50_mut["PATIENT_ID"].isin(ch23_m50_ov))].copy()
    for col in ["TUMOR_ALT", "TUMOR_REF"]:
        m50_ns[col] = pd.to_numeric(m50_ns[col], errors="coerce")
    m50_ns["t_dep"] = m50_ns["TUMOR_ALT"] + m50_ns["TUMOR_REF"]
    m50_ns["t_vaf"] = m50_ns["TUMOR_ALT"] / m50_ns["t_dep"].replace(0, np.nan)
    m50_ns["harm_vaf5_alt8"] = (m50_ns["t_vaf"] >= 0.05) & (m50_ns["TUMOR_ALT"] >= 8)

    ve7_ov = ve7[ve7["PATIENT_ID"].isin(ch23_m50_ov)].copy()
    same_patient_tissue = {"n_matched_patients": len(ch23_m50_ov), "n_ppm1d_covered_patients": len(ov_ppm1d_covered), "by_gene": {}, "aggregates": {}}
    for g in CHIP_7:
        elig_ids = ov_ppm1d_covered if g == "PPM1D" else ch23_m50_ov
        n_el = len(elig_ids)
        ve_g = ve7_ov[(ve7_ov["GENE"] == g) & (ve7_ov["PATIENT_ID"].isin(elig_ids))]
        ms_g = m50_ns[(m50_ns["GENE"] == g) & (m50_ns["PATIENT_ID"].isin(elig_ids))]
        p_bl = set(ve_g["PATIENT_ID"])
        p_pen2 = set(ve_g.loc[ve_g["joint_vaf2_alt5"], "PATIENT_ID"])
        p_pen5 = set(ve_g.loc[ve_g["joint_vaf5_alt8"], "PATIENT_ID"])
        p_som = set(ms_g["PATIENT_ID"])
        k_bl, k_pen2, k_pen5, k_som = len(p_bl), len(p_pen2), len(p_pen5), len(p_som)
        n11, n10, n01 = len(p_pen2 & p_som), len(p_pen2 - p_som), len(p_som - p_pen2)
        v_ch5 = int(ve_g["joint_vaf5_alt8"].sum())
        v_sm5 = int(ms_g["harm_vaf5_alt8"].sum())
        same_patient_tissue["by_gene"][g] = {
            "tier": "Tier-1 Actionable" if g in TIER1_GENES else "Tier-2 Myeloid/MRD",
            "n_eligible_patients": n_el,
            "n_blood_carriers": k_bl,
            "blood_prevalence": wilson_pct_dict(k_bl, n_el, dec=2),
            "penetration_vaf2": wilson_pct_dict(k_pen2, k_bl, dec=1),
            "penetration_vaf5": wilson_pct_dict(k_pen5, k_bl, dec=1),
            "n_non_ch_somatic": k_som,
            "somatic_prevalence": wilson_pct_dict(k_som, n_el, dec=2),
            "n10_ch_only": n10,
            "n01_somatic_only": n01,
            "n11_cooccurring": n11,
            "reconstructed_ch_attribution_vaf2_patient_ratio": patient_ratio_ci_dict(n11, n10, n01, dec=2),
            "patient_exclusive_attribution_vaf2": wilson_pct_dict(n10, n10 + n01 + n11, dec=2),
            "harmonized_variant_vaf5_ch_share": wilson_pct_dict(v_ch5, v_ch5 + v_sm5, dec=2),
            "tissue_nnd_vaf2": nnd_with_ci(k_pen2, n_el),
            "tissue_nnd_vaf5": nnd_with_ci(k_pen5, n_el),
        }

    for agg_lbl, glist, elig in [
        ("ANY_CHIP7", CHIP_7, ch23_m50_ov),
        ("ANY_CHIP7_NON341", CHIP_7, ov_ppm1d_covered),
        ("DDR_CHIP", DDR_CH, ch23_m50_ov),
        ("DDR_CHIP_NON341", DDR_CH, ov_ppm1d_covered),
        ("TIER1_ALL", TIER1_GENES, ch23_m50_ov),
        ("TIER1_PARPI", ["CHEK2", "ATM"], ch23_m50_ov),
    ]:
        ve_a = ve7_ov[ve7_ov["GENE"].isin(glist) & ve7_ov["PATIENT_ID"].isin(elig)]
        p_bl = set(ve_a["PATIENT_ID"])
        p_pen2 = set(ve_a.loc[ve_a["joint_vaf2_alt5"], "PATIENT_ID"])
        same_patient_tissue["aggregates"][agg_lbl] = {
            "n_eligible": len(elig),
            "blood_carriers": wilson_pct_dict(len(p_bl), len(elig), dec=2),
            "tumor_penetrating_vaf2": wilson_pct_dict(len(p_pen2), len(elig), dec=2),
            "carrier_penetration_vaf2": wilson_pct_dict(len(p_pen2), len(p_bl), dec=1),
            "tissue_nnd_vaf2": nnd_with_ci(len(p_pen2), len(elig)),
        }

    # Complete 18-Lineage Matrix summing to EXACT 40,869 (unified patient_ratio_ci_dict rule!)
    ch23_ov_pt = ch23_pt[ch23_pt["PATIENT_ID"].isin(ch23_m50_ov)].copy()
    lin_counts = ch23_ov_pt["lineage"].value_counts()
    major_lins = [lin for lin, cnt in lin_counts.items() if cnt >= 300 and lin not in ("Other Solid", "Missing_Cancer_Type")]
    ch23_ov_pt["lin_display"] = np.where(ch23_ov_pt["lineage"].isin(major_lins), ch23_ov_pt["lineage"], "Other Solid / Remaining")
    ordered_lins = major_lins + ["Other Solid / Remaining"]
    lineage_tissue = {}
    for lin in ordered_lins:
        lin_ids = set(ch23_ov_pt.loc[ch23_ov_pt["lin_display"] == lin, "PATIENT_ID"])
        ve_l = ve7_ov[ve7_ov["PATIENT_ID"].isin(lin_ids)]
        ms_l = m50_ns[m50_ns["PATIENT_ID"].isin(lin_ids)]
        lineage_tissue[lin] = {"n_matched": len(lin_ids), "genes": {}}
        for g in CHIP_7:
            elig_l = lin_ids & ov_ppm1d_covered if g == "PPM1D" else lin_ids
            p_pen_l = set(ve_l[(ve_l["GENE"] == g) & ve_l["joint_vaf2_alt5"] & ve_l["PATIENT_ID"].isin(elig_l)]["PATIENT_ID"])
            p_som_l = set(ms_l[(ms_l["GENE"] == g) & ms_l["PATIENT_ID"].isin(elig_l)]["PATIENT_ID"])
            n11_l = len(p_pen_l & p_som_l)
            n10_l = len(p_pen_l - p_som_l)
            n01_l = len(p_som_l - p_pen_l)
            lineage_tissue[lin]["genes"][g] = {
                "k_pen2": len(p_pen_l),
                "k_som": len(p_som_l),
                "n10": n10_l,
                "n01": n01_l,
                "n11": n11_l,
                "n_eligible": len(elig_l),
                "attribution_vaf2_patient_ratio": patient_ratio_ci_dict(n11_l, n10_l, n01_l, dec=2),
            }
    assert len(lineage_tissue) == 18 and sum(v["n_matched"] for v in lineage_tissue.values()) == len(ch23_m50_ov)

    # Harmonized VAF >= 5% & ALT >= 8 Band Overlap Decay (bands sum exactly to Table 1 pooled harmonized shares)
    vaf_bands_ge5 = [("5-10%", 0.05, 0.10), ("10-20%", 0.10, 0.20), ("≥20%", 0.20, 1.01)]
    vaf_overlap = {}
    for g in CHIP_7:
        elig_ids = ov_ppm1d_covered if g == "PPM1D" else ch23_m50_ov
        ch_g = ve7_ov[(ve7_ov["GENE"] == g) & ve7_ov["joint_vaf5_alt8"] & ve7_ov["PATIENT_ID"].isin(elig_ids)]
        sm_g = m50_ns[(m50_ns["GENE"] == g) & m50_ns["harm_vaf5_alt8"] & m50_ns["PATIENT_ID"].isin(elig_ids)]
        bands_out = {}
        for blbl, vlo, vhi in vaf_bands_ge5:
            k_ch = int(((ch_g["t_vaf"] >= vlo) & (ch_g["t_vaf"] < vhi)).sum())
            k_sm = int(((sm_g["t_vaf"] >= vlo) & (sm_g["t_vaf"] < vhi)).sum())
            bands_out[blbl] = {"k_chip_in_tumor": k_ch, "k_non_ch_somatic": k_sm, **wilson_pct_dict(k_ch, k_ch + k_sm, dec=1)}
        assert sum(b["k_chip_in_tumor"] for b in bands_out.values()) == same_patient_tissue["by_gene"][g]["harmonized_variant_vaf5_ch_share"]["k"]
        assert sum(b["n"] for b in bands_out.values()) == same_patient_tissue["by_gene"][g]["harmonized_variant_vaf5_ch_share"]["n"]
        ch_lp = ve7_ov[(ve7_ov["GENE"] == g) & (ve7_ov["m50_purity"] < 0.30) & ve7_ov["PATIENT_ID"].isin(elig_ids)]
        ch_hp = ve7_ov[(ve7_ov["GENE"] == g) & (ve7_ov["m50_purity"] >= 0.50) & ve7_ov["PATIENT_ID"].isin(elig_ids)]
        lp_pts, hp_pts = ch_lp["PATIENT_ID"].nunique(), ch_hp["PATIENT_ID"].nunique()
        vaf_overlap[g] = {
            "low_purity_lt30_penetration": wilson_pct_dict(int(ch_lp.groupby("PATIENT_ID")["joint_vaf2_alt5"].any().sum()), lp_pts, 1) if lp_pts >= 10 else None,
            "high_purity_ge50_penetration": wilson_pct_dict(int(ch_hp.groupby("PATIENT_ID")["joint_vaf2_alt5"].any().sum()), hp_pts, 1) if hp_pts >= 10 else None,
            "by_vaf_band_ge5": bands_out,
        }

    # Positive & Negative Biological Hotspot Controls (unified patient_ratio_ci_dict with exact n11/n10/n01!)
    controls = {"negative_somatic_hotspots": {}, "positive_chip_hotspots": {}}
    vaf_ov_all = vaf_eval[vaf_eval["PATIENT_ID"].isin(ch23_m50_ov)].copy()
    m50_ov_pt = m50_pt[m50_pt["PATIENT_ID"].isin(ch23_m50_ov)].copy()
    for g, hname in [("KRAS", "KRAS G12/G13"), ("BRAF", "BRAF V600E"), ("EGFR", "EGFR L858R")]:
        sub_ch = vaf_ov_all[(vaf_ov_all["GENE"] == g) & vaf_ov_all["joint_vaf2_alt5"]]
        p_pen_h = set(sub_ch[sub_ch.apply(lambda r: is_neg_ctrl_hotspot(g, r.get("PROTEIN_CHANGE")), axis=1)]["PATIENT_ID"])
        p_som_h = set(m50_ov_pt.loc[m50_ov_pt[f"nc_{g}_hot"] == 1, "PATIENT_ID"])
        n11_h, n10_h, n01_h = len(p_pen_h & p_som_h), len(p_pen_h - p_som_h), len(p_som_h - p_pen_h)
        controls["negative_somatic_hotspots"][hname] = {
            "k_pen2": len(p_pen_h), "k_som": len(p_som_h), "n10": n10_h, "n01": n01_h, "n11": n11_h,
            "attribution_vaf2": patient_ratio_ci_dict(n11_h, n10_h, n01_h, dec=3),
        }
    for g, hname in [("DNMT3A", "DNMT3A R882"), ("PPM1D", "PPM1D Exon 6 Trunc"), ("ASXL1", "ASXL1 G646fs")]:
        elig_h = ov_ppm1d_covered if g == "PPM1D" else ch23_m50_ov
        sub_ch = vaf_ov_all[(vaf_ov_all["GENE"] == g) & vaf_ov_all["joint_vaf2_alt5"] & vaf_ov_all["PATIENT_ID"].isin(elig_h)]
        p_pen_h = set(sub_ch[sub_ch.apply(lambda r: is_pos_ctrl_hotspot(g, r.get("PROTEIN_CHANGE"), r.get("MUTATION_TYPE"), r.get("PROTEIN_POS_START")), axis=1)]["PATIENT_ID"])
        p_som_h = set(m50_ov_pt.loc[m50_ov_pt["PATIENT_ID"].isin(elig_h) & (m50_ov_pt[f"pc_{g}_hot"] == 1), "PATIENT_ID"])
        n11_h, n10_h, n01_h = len(p_pen_h & p_som_h), len(p_pen_h - p_som_h), len(p_som_h - p_pen_h)
        controls["positive_chip_hotspots"][hname] = {
            "k_pen2": len(p_pen_h), "k_som": len(p_som_h), "n10": n10_h, "n01": n01_h, "n11": n11_h,
            "attribution_vaf2": patient_ratio_ci_dict(n11_h, n10_h, n01_h, dec=2),
        }

    # Multivariable Models: Blood Carriage vs Composite Tissue Screening Yield vs Carrier-Conditional Detectability
    c20 = ch20_pt.copy()
    c20["age_yr"] = pd.to_numeric(c20["AGE"], errors="coerce")
    c20["age_10y"] = c20["age_yr"] / 10.0
    c20["is_male"] = (c20["SEX"].astype(str).str.upper().str.startswith("M")).astype(int)
    c20["ever_smoker"] = np.where(c20["SMOKING_STATUS"].astype(str).str.contains("Former|Current", case=False, na=False), 1.0,
                                  np.where(c20["SMOKING_STATUS"].astype(str).str.contains("Never", case=False, na=False), 0.0, np.nan))
    c20["race_clean"] = c20["RACE"].fillna("Other").where(c20["RACE"].isin(["White", "Asian", "Black"]), "Other")
    for tx_c in ["PLATINUM_TX", "CARBOPLATIN_TX", "CISPLATIN_TX", "OXALIPLATIN_TX", "ALKYLATING_TX", "XRT_TX", "TOPO_I_TX", "TOPO_II_TX", "TAXANE_TX", "IO_TX"]:
        if tx_c in c20.columns:
            c20[f"tx_{tx_c.lower().replace('_tx', '')}"] = np.where(c20[tx_c] == "Yes", 1.0, np.where(c20[tx_c] == "No", 0.0, np.nan))
    c20["xrt_tertile"] = c20["EQD_TERTILES"].map({"No radiation": 0.0, "1st tertile": 1.0, "2nd tertile": 2.0, "3rd tertile": 3.0})
    lin_cnt = c20["lineage"].value_counts()
    c20["lin_grp"] = np.where(c20["lineage"].isin(lin_cnt[lin_cnt >= 150].index) & (c20["lineage"] != "Missing_Cancer_Type"), c20["lineage"], "Other Solid")

    pen_any_2 = set(ve7.loc[ve7["joint_vaf2_alt5"], "PATIENT_ID"])
    pen_cls_2 = set(ve7.loc[ve7["joint_vaf2_alt5"] & ve7["GENE"].isin(CLASSIC_CH), "PATIENT_ID"])
    pen_ddr_2 = set(ve7.loc[ve7["joint_vaf2_alt5"] & ve7["GENE"].isin(DDR_CH), "PATIENT_ID"])
    pen_t1_2 = set(ve7.loc[ve7["joint_vaf2_alt5"] & ve7["GENE"].isin(TIER1_GENES), "PATIENT_ID"])
    blood_any_23 = set(ve7["PATIENT_ID"])
    blood_ddr_23 = set(ve7.loc[ve7["GENE"].isin(DDR_CH), "PATIENT_ID"])
    ch23_panel_map = ch23_cs.drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")["GENE_PANEL"].to_dict()

    t_link = c20[c20["PATIENT_ID"].isin(p_ch23)].copy()
    t_link["ch23_panel"] = t_link["PATIENT_ID"].map(ch23_panel_map).fillna("Other")
    t_link["ch23_blood_chip7"] = t_link["PATIENT_ID"].isin(blood_any_23).astype(int)
    t_link["ch23_blood_ddr"] = t_link["PATIENT_ID"].isin(blood_ddr_23).astype(int)
    t_link["pen_chip7_vaf2"] = t_link["PATIENT_ID"].isin(pen_any_2).astype(int)
    t_link["pen_classic_vaf2"] = t_link["PATIENT_ID"].isin(pen_cls_2).astype(int)
    t_link["pen_ddr_vaf2"] = t_link["PATIENT_ID"].isin(pen_ddr_2).astype(int)
    t_link["pen_tier1_vaf2"] = t_link["PATIENT_ID"].isin(pen_t1_2).astype(int)
    t_link["purity_raw"] = t_link["PATIENT_ID"].map(m50_pur_map)
    t_link["purity_10pct"] = t_link["purity_raw"] * 10.0
    max_nvaf_any = ve7.groupby("PATIENT_ID")["n_vaf"].max().to_dict()
    max_nvaf_ddr = ve7[ve7["GENE"].isin(DDR_CH)].groupby("PATIENT_ID")["n_vaf"].max().to_dict()
    t_link["max_nvaf_any_10pct"] = t_link["PATIENT_ID"].map(max_nvaf_any) * 10.0
    t_link["max_nvaf_ddr_10pct"] = t_link["PATIENT_ID"].map(max_nvaf_ddr) * 10.0

    tissue_covs = ["age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating"]
    t_nl = t_link[t_link["lineage"] != "Missing_Cancer_Type"].copy()
    t_nl["is_cc"] = t_nl[tissue_covs + ["lin_grp"]].notna().all(axis=1).astype(int)

    # Stabilized IPW for complete-case missingness across N=23,097 -> N=10,029 using fully observed baseline covariates
    X_miss = sm.add_constant(pd.concat([
        t_nl[["age_10y", "is_male"]].astype(float),
        pd.get_dummies(t_nl["lin_grp"], prefix="l", drop_first=True, dtype=float),
        pd.get_dummies(t_nl["ch23_panel"], prefix="p", drop_first=True, dtype=float),
    ], axis=1), has_constant="add")
    fit_miss = sm.GLM(t_nl["is_cc"].astype(int), X_miss, family=sm.families.Binomial()).fit()
    p_cc = np.clip(fit_miss.predict(X_miss), 0.05, 0.99)
    t_nl["sw"] = float(t_nl["is_cc"].mean()) / p_cc

    t_cc = t_nl[t_nl["is_cc"] == 1].copy()
    t_ex = t_nl[t_nl["is_cc"] == 0].copy()
    t_cc_doc = t_cc[t_cc["TREATMENT_STATUS"].isin(["Untreated", "Treated"])].copy()
    t_cc_unk = t_cc[~t_cc["TREATMENT_STATUS"].isin(["Untreated", "Treated"])].copy()
    t_cc_no341 = t_cc[t_cc["PATIENT_ID"].isin(ch23_no341_ids)].copy()
    t_car_ddr = t_cc[t_cc["ch23_blood_ddr"] == 1].copy()
    t_car_ddr_no341 = t_car_ddr[t_car_ddr["PATIENT_ID"].isin(ch23_no341_ids)].copy()
    t_car_ddr_pur = t_car_ddr.dropna(subset=["purity_10pct"]).copy()
    t_car_pur = t_cc[t_cc["ch23_blood_chip7"] == 1].dropna(subset=["purity_10pct"]).copy()
    t_car_pur_single = t_car_pur[t_car_pur["PATIENT_ID"].isin(m50_single_spec_ids)].copy()

    # Baseline SMD comparison: Included (10,029) vs Excluded (13,068)
    smd_rows = []
    for col, lbl, is_pct in [
        ("age_yr", "Age (years, mean ± SD)", False),
        ("is_male", "Male sex (%)", True),
        ("ch23_blood_chip7", "Peripheral-blood any 7-gene CH (%)", True),
        ("ch23_blood_ddr", "Peripheral-blood DDR-CH (%)", True),
        ("pen_chip7_vaf2", "Tissue any 7-gene CH (VAF ≥2% & ALT ≥5, %)", True),
        ("pen_ddr_vaf2", "Tissue DDR-CH (VAF ≥2% & ALT ≥5, %)", True),
        ("purity_raw", "MSK-IMPACT-50K tumor purity (0–1 scale)", False),
    ]:
        a, b = t_cc[col].dropna(), t_ex[col].dropna()
        smd = float((a.mean() - b.mean()) / math.sqrt(0.5 * (a.var() + b.var())))
        smd_rows.append({
            "variable": lbl,
            "included_n": int(len(a)),
            "included_mean": round(float(a.mean() * (100 if is_pct else 1)), 2),
            "included_sd": round(float(a.std() * (100 if is_pct else 1)), 2),
            "excluded_n": int(len(b)),
            "excluded_mean": round(float(b.mean() * (100 if is_pct else 1)), 2),
            "excluded_sd": round(float(b.std() * (100 if is_pct else 1)), 2),
            "smd": round(smd, 3),
        })

    # Prespecified non-outcome-driven top-5 named solid lineages strictly by cohort N in t_cc
    named_counts = t_cc.loc[t_cc["lin_grp"] != "Other Solid", "lin_grp"].value_counts()
    prespec_top5 = named_counts.head(5).index.tolist()
    prespec_dict = {"lin_grp": prespec_top5}

    # Purity distribution by platinum exposure among 1,687 purity-annotated carriers
    p_pl1 = t_car_pur.loc[t_car_pur["tx_platinum"] == 1, "purity_raw"]
    p_pl0 = t_car_pur.loc[t_car_pur["tx_platinum"] == 0, "purity_raw"]
    _, mw_pur_p = stats.mannwhitneyu(p_pl1, p_pl0)

    tissue_models = {
        "cohort_flow": {
            "parent_ch23_ch20_intersection": int(len(t_link)),
            "excluded_missing_lineage": int(len(t_link) - len(t_nl)),
            "after_nonmissing_lineage": int(len(t_nl)),
            "excluded_missing_covariates": int(len(t_ex)),
            "complete_case_n": int(len(t_cc)),
            "complete_case_treatment_status_counts": {str(k): int(v) for k, v in t_cc["TREATMENT_STATUS"].fillna("Missing").value_counts().items()},
            "unknown_149_forensic": {
                "n": int(len(t_cc_unk)),
                "tx_platinum_yes_n": int((t_cc_unk["tx_platinum"] == 1).sum()),
                "tx_platinum_yes_pct": round(100.0 * float((t_cc_unk["tx_platinum"] == 1).mean()), 1),
                "tissue_ddr_events": int(t_cc_unk["pen_ddr_vaf2"].sum()),
                "tissue_ddr_pct": round(100.0 * float(t_cc_unk["pen_ddr_vaf2"].mean()), 2),
                "documented_9880_tissue_ddr_events": int(t_cc_doc["pen_ddr_vaf2"].sum()),
                "documented_9880_tissue_ddr_pct": round(100.0 * float(t_cc_doc["pen_ddr_vaf2"].mean()), 2),
            },
            "documented_tx_n": int(len(t_cc_doc)),
            "documented_tx_excluded_unknown": int(len(t_cc_unk)),
            "documented_tx_in_triple_matched": int(t_cc_doc["PATIENT_ID"].isin(p_m50).sum()),
            "documented_tx_not_in_m50k": int((~t_cc_doc["PATIENT_ID"].isin(p_m50)).sum()),
            "non_impact341_n": int(len(t_cc_no341)),
            "impact341_excluded_in_complete_case": int(len(t_cc) - len(t_cc_no341)),
            "carrier_ddr_n": int(len(t_car_ddr)),
            "carrier_ddr_non_impact341_n": int(len(t_car_ddr_no341)),
            "carrier_ddr_purity_n": int(len(t_car_ddr_pur)),
            "carrier_any_chip7_in_complete_case": int((t_cc["ch23_blood_chip7"] == 1).sum()),
            "carrier_purity_n": int(len(t_car_pur)),
            "carrier_purity_missing_or_non_m50k": int((t_cc["ch23_blood_chip7"] == 1).sum() - len(t_car_pur)),
            "carrier_purity_single_specimen_n": int(len(t_car_pur_single)),
            "purity_source_field": "MSK-IMPACT-50K clinical_sample.tsv TUMOR_PURITY (first listed specimen per patient)",
            "prespecified_top5_named_lineages": prespec_top5,
            "ipw_weight_summary": {
                "min": round(float(t_cc["sw"].min()), 3),
                "median": round(float(t_cc["sw"].median()), 3),
                "p99": round(float(t_cc["sw"].quantile(0.99)), 3),
                "max": round(float(t_cc["sw"].max()), 3),
            },
            "included_vs_excluded_smd": smd_rows,
            "carrier_purity_by_platinum": {
                "platinum_exposed_n": int(len(p_pl1)),
                "platinum_exposed_median": round(float(p_pl1.median()), 2),
                "platinum_exposed_iqr": [round(float(p_pl1.quantile(0.25)), 2), round(float(p_pl1.quantile(0.75)), 2)],
                "platinum_unexposed_n": int(len(p_pl0)),
                "platinum_unexposed_median": round(float(p_pl0.median()), 2),
                "platinum_unexposed_iqr": [round(float(p_pl0.quantile(0.25)), 2), round(float(p_pl0.quantile(0.75)), 2)],
                "mann_whitney_p": float(mw_pur_p),
            },
        },
        # Primary models (transparently documenting dynamic >=3-event pooling and EPV)
        "blood_ddr_carriage_in_linked_logit": fit_unpenalized_glm(t_cc, "ch23_blood_ddr", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "pen_any_chip7_logit": fit_unpenalized_glm(t_cc, "pen_chip7_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "pen_classic_logit": fit_unpenalized_glm(t_cc, "pen_classic_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "pen_ddr_logit": fit_unpenalized_glm(t_cc, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "pen_ddr_poisson": fit_unpenalized_glm(t_cc, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="poisson"),
        "pen_ddr_doc_tx_sens_logit": fit_unpenalized_glm(t_cc_doc, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "pen_ddr_non341_sens_logit": fit_unpenalized_glm(t_cc_no341, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "carrier_ddr_conditional_detect_logit": fit_unpenalized_glm(t_car_ddr, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "carrier_ddr_conditional_non341_sens_logit": fit_unpenalized_glm(t_car_ddr_no341, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "carrier_ddr_conditional_blood_vaf_sens_logit": fit_unpenalized_glm(t_car_ddr.dropna(subset=["max_nvaf_ddr_10pct"]), "pen_ddr_vaf2", tissue_covs + ["max_nvaf_ddr_10pct"], extra_dummies=["lin_grp"], family="binomial"),
        "carrier_ddr_conditional_purity_sens_logit": fit_unpenalized_glm(t_car_ddr_pur, "pen_ddr_vaf2", tissue_covs + ["purity_10pct"], extra_dummies=["lin_grp"], family="binomial"),
        "pen_tier1_logit": fit_unpenalized_glm(t_cc, "pen_tier1_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "carrier_conditional_pen_purity_logit": fit_unpenalized_glm(t_car_pur, "pen_chip7_vaf2", tissue_covs + ["purity_10pct"], extra_dummies=["lin_grp"], family="binomial"),
        "carrier_conditional_pen_purity_single_spec_logit": fit_unpenalized_glm(t_car_pur_single, "pen_chip7_vaf2", tissue_covs + ["purity_10pct"], extra_dummies=["lin_grp"], family="binomial"),
        "carrier_conditional_pen_purity_blood_vaf_sens_logit": fit_unpenalized_glm(t_car_pur.dropna(subset=["max_nvaf_any_10pct"]), "pen_chip7_vaf2", tissue_covs + ["purity_10pct", "max_nvaf_any_10pct"], extra_dummies=["lin_grp"], family="binomial"),
        # Firth bias-reduced penalized logistic regression sensitivities (sparse low-EPV models!)
        "pen_ddr_firth": fit_firth_logit(t_cc, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], target_cols=["tx_platinum", "tx_alkylating", "age_10y"]),
        "pen_ddr_doc_tx_firth": fit_firth_logit(t_cc_doc, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], target_cols=["tx_platinum", "tx_alkylating"]),
        "carrier_ddr_conditional_firth": fit_firth_logit(t_car_ddr, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], target_cols=["tx_platinum", "tx_alkylating"]),
        "pen_tier1_firth": fit_firth_logit(t_cc, "pen_tier1_vaf2", tissue_covs, extra_dummies=["lin_grp"], target_cols=["tx_platinum", "tx_alkylating"]),
        # Prespecified non-outcome-driven top-5 lineage stratification sensitivities (GLM + Firth!)
        "pen_ddr_prespec5_logit": fit_unpenalized_glm(t_cc, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], prespecified_levels=prespec_dict),
        "pen_ddr_prespec5_firth": fit_firth_logit(t_cc, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], prespecified_levels=prespec_dict, target_cols=["tx_platinum", "tx_alkylating"]),
        "carrier_ddr_prespec5_firth": fit_firth_logit(t_car_ddr, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], prespecified_levels=prespec_dict, target_cols=["tx_platinum", "tx_alkylating"]),
        "pen_tier1_prespec5_firth": fit_firth_logit(t_cc, "pen_tier1_vaf2", tissue_covs, extra_dummies=["lin_grp"], prespecified_levels=prespec_dict, target_cols=["tx_platinum", "tx_alkylating"]),
        # Stabilized IPW sensitivities addressing complete-case missingness (HC0 sandwich SEs)
        "blood_ddr_ipw_logit": fit_unpenalized_glm(t_cc, "ch23_blood_ddr", tissue_covs, extra_dummies=["lin_grp"], weight_col="sw"),
        "pen_ddr_ipw_logit": fit_unpenalized_glm(t_cc, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], weight_col="sw"),
        "carrier_ddr_ipw_logit": fit_unpenalized_glm(t_car_ddr, "pen_ddr_vaf2", tissue_covs, extra_dummies=["lin_grp"], weight_col="sw"),
        "pen_tier1_ipw_logit": fit_unpenalized_glm(t_cc, "pen_tier1_vaf2", tissue_covs, extra_dummies=["lin_grp"], weight_col="sw"),
    }

    # Strictly Documented TREATMENT_STATUS All-6 Age x Exposure Observed Tissue Strata (+ Non-IMPACT-341 Sensitivity!)
    tri = t_link[t_link["PATIENT_ID"].isin(p_m50)].copy()
    is_strict_untx = (tri["TREATMENT_STATUS"] == "Untreated") & (tri["tx_platinum"] == 0) & (tri["tx_xrt"] == 0) & (tri["tx_alkylating"].fillna(0) == 0)
    is_doc_plat_xrt = (tri["TREATMENT_STATUS"] == "Treated") & ((tri["tx_platinum"] == 1) | (tri["tx_xrt"] == 1))
    is_doc_other_tx = (tri["TREATMENT_STATUS"] == "Treated") & (~is_doc_plat_xrt)

    tri["tx_partition"] = np.where(
        is_strict_untx, "Strictly_Untreated",
        np.where(is_doc_plat_xrt, "Documented_Prior_Plat_XRT",
                 np.where(is_doc_other_tx, "Documented_Other_Therapy_No_Plat_XRT", "Unknown_or_Incomplete_Treatment"))
    )
    part_counts = tri["tx_partition"].value_counts().to_dict()
    assert sum(part_counts.values()) == len(tri)

    def build_6_strata(df_tri: pd.DataFrame) -> dict[str, Any]:
        out_s = {}
        age_defs = [
            ("<50 yr", df_tri["age_yr"] < 50),
            ("50–69 yr", (df_tri["age_yr"] >= 50) & (df_tri["age_yr"] < 70)),
            ("≥70 yr", df_tri["age_yr"] >= 70),
        ]
        for albl, amask in age_defs:
            for tlbl, pval in [("Strictly Untreated", "Strictly_Untreated"), ("Prior Platinum/XRT", "Documented_Prior_Plat_XRT")]:
                sub = df_tri[amask & (df_tri["tx_partition"] == pval)]
                ns = len(sub)
                ka, kd, kt = int(sub["pen_chip7_vaf2"].sum()), int(sub["pen_ddr_vaf2"].sum()), int(sub["pen_tier1_vaf2"].sum())
                out_s[f"{albl} {tlbl}"] = {
                    "n_patients": ns,
                    "blood_any_chip7": wilson_pct_dict(int(sub["ch23_blood_chip7"].sum()), ns, dec=1),
                    "blood_ddr": wilson_pct_dict(int(sub["ch23_blood_ddr"].sum()), ns, dec=2),
                    "tissue_pen_any_chip7": wilson_pct_dict(ka, ns, dec=2),
                    "tissue_nnd_any_chip7": nnd_with_ci(ka, ns),
                    "tissue_pen_ddr": wilson_pct_dict(kd, ns, dec=2),
                    "tissue_nnd_ddr": nnd_with_ci(kd, ns),
                    "tissue_pen_tier1": wilson_pct_dict(kt, ns, dec=2),
                    "tissue_nnd_tier1": nnd_with_ci(kt, ns),
                }
        return out_s

    tri_no341 = tri[tri["PATIENT_ID"].isin(ov_ppm1d_covered)].copy()
    observed_strata_6 = {
        "triple_matched_total": len(tri),
        "partition_counts": part_counts,
        "strata": build_6_strata(tri),
        "non_impact341_triple_matched_total": len(tri_no341),
        "non_impact341_strata": build_6_strata(tri_no341),
    }

    # Blood-CH Multivariable Therapy Models (MSK-CH-2020)
    tx_covs_main = ["age_10y", "is_male", "ever_smoker", "tx_platinum", "tx_alkylating", "tx_xrt", "tx_topo_i", "tx_topo_ii", "tx_taxane", "tx_io"]
    c20_tx = c20[c20["lineage"] != "Missing_Cancer_Type"].dropna(subset=tx_covs_main + ["lin_grp", "race_clean"]).copy()
    reg_models = {
        "any_chip7_logit": fit_unpenalized_glm(c20_tx, "any_chip7", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="binomial"),
        "classic_myeloid_logit": fit_unpenalized_glm(c20_tx, "any_classic", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="binomial"),
        "ddr_chip_logit": fit_unpenalized_glm(c20_tx, "any_ddr", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="binomial"),
        "any_chip7_poisson": fit_unpenalized_glm(c20_tx, "any_chip7", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="poisson"),
        "ddr_chip_poisson": fit_unpenalized_glm(c20_tx, "any_ddr", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="poisson"),
    }
    c20_plat = c20[c20["lineage"] != "Missing_Cancer_Type"].dropna(subset=["age_10y", "is_male", "ever_smoker", "tx_carboplatin", "tx_cisplatin", "tx_oxaliplatin", "tx_alkylating", "xrt_tertile", "lin_grp"]).copy()
    c20_plat["xrt_t1"] = (c20_plat["xrt_tertile"] == 1).astype(int)
    c20_plat["xrt_t2"] = (c20_plat["xrt_tertile"] == 2).astype(int)
    c20_plat["xrt_t3"] = (c20_plat["xrt_tertile"] == 3).astype(int)
    reg_models["ddr_platinum_subtype_xrt_dose"] = fit_unpenalized_glm(
        c20_plat, "any_ddr",
        ["age_10y", "is_male", "ever_smoker", "tx_carboplatin", "tx_cisplatin", "tx_oxaliplatin", "tx_alkylating", "xrt_t1", "xrt_t2", "xrt_t3"],
        extra_dummies=["lin_grp"], family="binomial",
    )

    # External Non-MSK Solid-Tumor Somatic Background Context (PCAWG truly deduplicated: non-TCGA N=1,629!)
    external_somatic = {}
    for cname in ["TCGA_32", "OrigiMed", "PCAWG_nonTCGA", "UMich_Met500", "POG570"]:
        covered = [g for g in CHIP_7 if cohort_gene_rates[cname][g].get("panel_covered")]
        msk_som = [cohort_gene_rates["MSK_50K"][g]["pct"] for g in covered]
        ext_som = [cohort_gene_rates[cname][g]["pct"] for g in covered]
        rho_som, p_som = stats.spearmanr(msk_som, ext_som)
        # Leave-one-gene-out sensitivity & Fisher-z approximate CI for transparency (small n=6 or 7 genes)
        loo_map = {}
        for drop_g in covered:
            sub_g = [g for g in covered if g != drop_g]
            rl, _ = stats.spearmanr([cohort_gene_rates["MSK_50K"][g]["pct"] for g in sub_g], [cohort_gene_rates[cname][g]["pct"] for g in sub_g])
            loo_map[drop_g] = round(float(rl), 4)
        n_g = len(covered)
        if abs(rho_som) < 0.999999 and n_g > 3:
            z_r = math.atanh(rho_som)
            se_z = 1.0 / math.sqrt(n_g - 3)
            ci_lo = round(math.tanh(z_r - 1.959964 * se_z), 3)
            ci_hi = round(math.tanh(z_r + 1.959964 * se_z), 3)
        else:
            ci_lo, ci_hi = (1.0, 1.0) if rho_som > 0 else (-1.0, -1.0)
        external_somatic[cname] = {
            "n_solid_patients": cohort_gene_rates[cname]["n_cohort"],
            "n_genes_covered": n_g,
            "spearman_direct_somatic_rho": round(float(rho_som), 4),
            "spearman_direct_somatic_p": float(p_som),
            "spearman_fisher_ci": [ci_lo, ci_hi],
            "loo_rho_by_dropped_gene": loo_map,
            "loo_rho_range": [round(min(loo_map.values()), 3), round(max(loo_map.values()), 3)],
            "loo_rho_without_tp53": round(loo_map["TP53"], 3),
            "by_gene": {g: cohort_gene_rates[cname][g] for g in CHIP_7},
        }
        print(f"  [Ext Background Context] {cname:14s} (N={external_somatic[cname]['n_solid_patients']:5d}, n_genes={n_g}): "
              f"rho={rho_som:.3f} (P={p_som:.4f}, LOO={external_somatic[cname]['loo_rho_range']}, drop-TP53={loo_map['TP53']:.3f})")

    # Empirical Paired Plasma-WBC Benchmarks + Coordinate-Level gnomAD v4.1 Audit (MSK + Magee)
    empirical_plasma, df_magee = compute_empirical_plasma_benchmarks()
    gnomad_audit = run_gnomad_coordinate_audit(ch23_m, df_magee)

    # Supplementary-Only Illustrative Uncalibrated Modeled Sensitivity Grid
    supp_modeled = {"empirical": False, "note": "Illustrative uncalibrated hypothetical sensitivity exercise strictly for Supplementary Material.", "by_gene": {}}

    def modeled_ratio_rhu(f_str: str, b_k: int, b_n: int, s_k: int, s_n: int) -> float:
        pb = Decimal(b_k) / Decimal(b_n)
        ps = Decimal(s_k) / Decimal(s_n)
        f_d = Decimal(f_str)
        val = (f_d * pb) / (f_d * pb + ps) * Decimal(100)
        return float(val.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))

    mm_g = empirical_plasma["magee_pmc12209822"]["by_gene"]
    for g in CHIP_7:
        b_k, b_n = cohort_gene_rates["MSK_CH_2023"][g]["k"], cohort_gene_rates["MSK_CH_2023"][g]["n"]
        s_k, s_n = cohort_gene_rates["MSK_50K"][g]["k"], cohort_gene_rates["MSK_50K"][g]["n"]
        supp_modeled["by_gene"][g] = {
            "infiltration_10pct": modeled_ratio_rhu("0.10", b_k, b_n, s_k, s_n),
            "infiltration_20pct": modeled_ratio_rhu("0.20", b_k, b_n, s_k, s_n),
            "infiltration_30pct": modeled_ratio_rhu("0.30", b_k, b_n, s_k, s_n),
            "infiltration_40pct": modeled_ratio_rhu("0.40", b_k, b_n, s_k, s_n),
            "hypothetical_85pct_scenario": modeled_ratio_rhu("0.85", b_k, b_n, s_k, s_n),
            "empirical_magee_plasma_somatic": mm_g[g]["ch_of_somatic_classified"]["pct"],
        }

    fda_ssed = [
        {
            "assay": "FoundationOne Liquid CDx",
            "pma": "P190032",
            "original_approval_date": "2020-08-26",
            "panel_scope": "324 genes interrogated (311 reported) from peripheral-blood plasma cfDNA",
            "matched_wbc_control": "No (plasma-only cfDNA workflow)",
            "parpi_cdx_context": "FDA-approved plasma CDx for rucaparib (BRCA1/BRCA2) and olaparib (BRCA1, BRCA2, and ATM in mCRPC; broader 14-gene HRR indication resides on tissue CDx)",
            "ssed_chip_limitation_summary": "Approved FDA technical labeling (P190032C) warns that cfDNA alterations may derive from non-tumor somatic clonal hematopoiesis (CHIP), enumerating ASXL1, ATM, CBL, CHEK2, DNMT3A, JAK2, KMT2D, MPL, MYD88, SF3B1, TET2, TP53, and U2AF1, and recommends confirmatory tissue testing when clinically indicated.",
        },
        {
            "assay": "Guardant360 CDx",
            "pma": "P200010",
            "original_approval_date": "2020-08-07",
            "panel_scope": "55-gene original PMA CDx panel from peripheral-blood plasma cfDNA (original SSED P200010B explicitly excluded somatic ATM and CDK12 from its reportable range)",
            "matched_wbc_control": "No (plasma-only cfDNA workflow)",
            "parpi_cdx_context": "Broad solid-tumor liquid biopsy CDx platform (expanded in later commercial iterations); original PMA SSED did not establish plasma HRR/ATM CDx reporting",
            "ssed_chip_limitation_summary": "Approved FDA SSED and labeling note under assay limitations that cfDNA genomic findings may originate from ctDNA, germline alterations, or non-tumor somatic alterations such as CHIP, which cannot be definitively resolved without paired hematopoietic or tissue confirmation.",
        },
    ]

    # Export clean CSVs for independent R 4.5.3 verification (including sw IPW weights & prespecified top-5 indicator!)
    t_cc["lin_prespec5"] = np.where(t_cc["lin_grp"].isin(prespec_top5), t_cc["lin_grp"], "Other_Solid")
    t_cc_doc["lin_prespec5"] = np.where(t_cc_doc["lin_grp"].isin(prespec_top5), t_cc_doc["lin_grp"], "Other_Solid")
    t_car_ddr["lin_prespec5"] = np.where(t_car_ddr["lin_grp"].isin(prespec_top5), t_car_ddr["lin_grp"], "Other_Solid")

    t_cc[["PATIENT_ID", "ch23_blood_ddr", "pen_chip7_vaf2", "pen_classic_vaf2", "pen_ddr_vaf2", "pen_tier1_vaf2", "age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating", "lin_grp", "lin_prespec5", "sw"]].to_csv(R_IN_DIR / "msk_tissue_pen_reg.csv", index=False)
    t_cc_doc[["PATIENT_ID", "pen_ddr_vaf2", "age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating", "lin_grp", "lin_prespec5"]].to_csv(R_IN_DIR / "msk_tissue_pen_doc_tx.csv", index=False)
    t_car_ddr[["PATIENT_ID", "pen_ddr_vaf2", "age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating", "lin_grp", "lin_prespec5", "sw"]].to_csv(R_IN_DIR / "msk_carrier_ddr_cond.csv", index=False)
    t_car_pur[["PATIENT_ID", "pen_chip7_vaf2", "age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating", "purity_10pct", "lin_grp"]].to_csv(R_IN_DIR / "msk_carrier_pen_purity.csv", index=False)
    c20_tx[["PATIENT_ID", "any_chip7", "any_classic", "any_ddr", "age_10y", "is_male", "ever_smoker", "tx_platinum", "tx_alkylating", "tx_xrt", "tx_topo_i", "tx_topo_ii", "tx_taxane", "tx_io", "lin_grp", "race_clean"]].to_csv(R_IN_DIR / "msk_ch20_tx_reg.csv", index=False)
    c20_plat[["PATIENT_ID", "any_ddr", "age_10y", "is_male", "ever_smoker", "tx_carboplatin", "tx_cisplatin", "tx_oxaliplatin", "tx_alkylating", "xrt_t1", "xrt_t2", "xrt_t3", "lin_grp"]].to_csv(R_IN_DIR / "msk_ch20_plat_xrt.csv", index=False)

    master = {
        "study_id": "pancancer-clonal-hematopoiesis-tumor-only-audit",
        "version": "2.0",
        "inventory": inventory,
        "separate_max_bug_audit": bug_audit,
        "blood_vaf_penetration_strata": blood_vaf_strata,
        "cohort_gene_rates": cohort_gene_rates,
        "same_patient_tissue_40869": same_patient_tissue,
        "lineage_tissue_40869": lineage_tissue,
        "vaf_purity_overlap_benchmark": vaf_overlap,
        "biological_controls": controls,
        "tissue_penetration_multivariable_models": tissue_models,
        "observed_tissue_strata_documented_6": observed_strata_6,
        "blood_therapy_regression_models": reg_models,
        "external_non_msk_somatic_context": external_somatic,
        "gnomad_v4_1_audit": gnomad_audit,
        "empirical_paired_plasma_benchmarks": empirical_plasma,
        "supplementary_modeled_sensitivity": supp_modeled,
        "fda_ssed_summaries": fda_ssed,
    }
    out_p = RES_DIR / "master_results.json"
    out_p.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_p} ({out_p.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
