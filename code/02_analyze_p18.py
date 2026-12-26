#!/usr/bin/env python3
"""
Article 64 (v3.2 Rev 1 — Genome Medicine) — Post-Arbitration Surgical Analysis Engine.
Incorporates ALL 16 adopted Route A (DeepSeek Max) & Route B (independent peer audit) forensic fixes:
  1. Strict per-variant joint paired-BAM thresholds ((t_vaf >= thr) & (TUMOR_ALT >= min_alt)) before .any()
  2. Explicit IMPACT-341 exclusion from PPM1D denominators (N = 38,791 covered matched pairs) + non-341 DDR sensitivity
  3. Accurate estimand separation: primary observed tissue threshold crossing & NND, reconstructed patient-gene CH
     attribution fraction, and harmonized variant-level VAF >= 5% & ALT >= 8 sensitivity
  4. Mechanistic decomposition inside linked N=10,029: blood DDR-CH carriage vs unconditional tissue detection vs
     carrier-conditional DDR-CH detectability (proving platinum acts via blood clone expansion while tumor purity
     modulates carrier penetration), plus documented-treatment (N=9,880) and single-specimen purity sensitivities
  5. Strictly documented TREATMENT_STATUS=='Untreated' vs Prior Platinum/XRT across all 6 age x exposure strata
     with complete 22,292 reconciliation (explicitly accounting for Other-Treated and Unknown/Missing rows)
  6. Corrected cancer-type dictionary (Small Cell Lung, Uterine Sarcoma, Small Bowel fixed) + hematologic malignancy
     exclusions across external solid-tumor cohorts (TCGA, PCAWG, POG570)
  7. Empirical paired plasma-WBC benchmarks (Jensen PMC7645740 & Magee PMC12209822 CSV) with BOTH Wilson score and
     patient-clustered bootstrap (1,000 resamples) 95% CIs, exclude.from.drug.rules sensitivity, and exact hotspot
     negative controls (KRAS G12/G13, EGFR L858R, BRAF V600E)
  8. Transparent gnomAD v4.1 per-track PASS union audit separating HGVSp-matched (7,182) vs unmatched/splice (4,801)
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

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
    """Validated solid-tumor lineage dictionary (prefix-safe: NSCLC before SCLC, gallbladder before bladder, cervix before uterine)."""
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
    """Patient-level ratio 95% CI for R = k_pen / (k_pen + k_som) preserving dual-indicator overlap n11.

    Uses Taylor-linearized patient-level variance Var(R) = [n10(1-R)^2 + n01*R^2 + n11(1-2R)^2] / (k_pen+k_som)^2
    transformed on the logit scale when k_pen > 0 and k_som > 0. At zero-event boundaries (k_pen == 0 or
    k_som == 0, where n11 == 0 identically with zero patient overlap), falls back to exact Wilson score CI.
    """
    kp = int(n11 + n10)
    ks = int(n11 + n01)
    denom = kp + ks
    if denom <= 0:
        return {"k": 0, "n": 0, "n11": 0, "pct": None, "ci_lo": None, "ci_hi": None, "method": "none"}
    if kp == 0 or ks == 0:
        d = wilson_pct_dict(kp, denom, dec=dec)
        d["n11"] = int(n11)
        d["method"] = "wilson_zero_overlap_boundary"
        return d
    r = kp / denom
    var_r = (n10 * (1.0 - r) ** 2 + n01 * (r ** 2) + n11 * (1.0 - 2.0 * r) ** 2) / (denom ** 2)
    se_r = math.sqrt(max(0.0, var_r))
    z = 1.959963984540054
    se_logit = se_r / (r * (1.0 - r))
    logit_r = math.log(r / (1.0 - r))
    lo = 1.0 / (1.0 + math.exp(-(logit_r - z * se_logit)))
    hi = 1.0 / (1.0 + math.exp(-(logit_r + z * se_logit)))
    return {
        "k": kp,
        "n": denom,
        "n11": int(n11),
        "pct": round(100.0 * r, dec),
        "ci_lo": round(100.0 * max(0.0, lo), dec),
        "ci_hi": round(100.0 * min(1.0, hi), dec),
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
        # Literal validated G646 frameshift definition (GPT Finding #15)
        return p.startswith("G646") and ("FS" in p or "Frame_Shift" in mt)
    return False


def fit_unpenalized_glm(
    df: pd.DataFrame,
    y_col: str,
    covs: list[str],
    extra_dummies: list[str] | None = None,
    family: str = "binomial",
) -> dict[str, Any]:
    extra_dummies = extra_dummies or []
    d = df.copy()
    y_full = d[y_col].astype(int)
    parts = [d[covs].astype(float)]
    for ec in extra_dummies:
        if ec in d.columns and d[ec].nunique() > 1:
            ev_by_lvl = y_full.groupby(d[ec].astype(str)).sum()
            keep_lvls = set(ev_by_lvl[ev_by_lvl >= 3].index)
            if len(keep_lvls) >= 2:
                col_c = d[ec].astype(str).where(d[ec].astype(str).isin(keep_lvls), "Other_Pooled")
                parts.append(pd.get_dummies(col_c, prefix=ec[:3], drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1)
    y = y_full
    mask = X.notna().all(axis=1) & y.notna()
    X, y = sm.add_constant(X[mask], has_constant="add"), y[mask]
    if family == "poisson":
        res = sm.GLM(y, X, family=sm.families.Poisson()).fit(cov_type="HC0", maxiter=200)
    else:
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=200)
    terms = {}
    for c in covs:
        if c in res.params.index:
            b = float(res.params[c])
            se = float(res.bse[c])
            pv = float(res.pvalues[c])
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
    return {"n": int(len(y)), "events": int(y.sum()), "terms": terms}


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
    pur_col = next((c for c in ["TUMOR_PURITY", "TUMOR_PURTITY", "PURITY"] if c in pt.columns), None)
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


def compute_empirical_plasma_benchmarks() -> dict[str, Any]:
    ext_dir = RAW_DIR / "external_plasma_benchmarks"

    # Benchmark 1: Jensen et al. (PMC7645740, N=69 advanced prostate cancer, VAF >= 2%)
    j_n_pts, j_pts_any_ch, j_pts_parpi_ch = 69, 13, 7
    j_parpi_n_ch, j_parpi_n_som_non_ch, j_parpi_n_germ = 8, 9, 6
    j_parpi_n_som_class = j_parpi_n_ch + j_parpi_n_som_non_ch  # 17
    j_parpi_n_class = j_parpi_n_som_class + j_parpi_n_germ     # 23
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
            "parpi_gene_chip": {**wilson_pct_dict(j_pts_parpi_ch, j_n_pts, dec=1), "gene_breakdown_patients": {"ATM": 5, "BRCA2": 1, "CHEK2": 1}},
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

    def summarize_magee_subset(sub: pd.DataFrame, label: str) -> dict[str, Any]:
        n_ch = int((sub["Variant.Classification"] == "CH").sum())
        n_tu = int((sub["Variant.Classification"] == "Tumor").sum())
        n_ge = int((sub["Variant.Classification"] == "Germline").sum())
        n_un = int((sub["Variant.Classification"] == "Unknown").sum())
        n_som_cl = n_ch + n_tu
        n_cl = n_ch + n_tu + n_ge
        n_rep = int(len(sub))
        assert n_ch <= n_som_cl <= n_cl <= n_rep and n_rep == n_cl + n_un

        # Patient-clustered bootstrap 95% CIs (GPT Finding #13)
        sub_som = sub[sub["Variant.Classification"].isin(["CH", "Tumor"])]
        boot_som = clustered_bootstrap_ci(sub_som["ID"].to_numpy(), (sub_som["Variant.Classification"] == "CH").to_numpy(), n_boot=1000, seed=42, dec=1)
        boot_rep = clustered_bootstrap_ci(sub["ID"].to_numpy(), (sub["Variant.Classification"] == "CH").to_numpy(), n_boot=1000, seed=42, dec=1)

        # Drug-rule-eligible sensitivity (exclude.from.drug.rules == False, GPT Finding #10)
        sub_dr = sub[sub["exclude.from.drug.rules"] == False]
        dr_ch = int((sub_dr["Variant.Classification"] == "CH").sum())
        dr_tu = int((sub_dr["Variant.Classification"] == "Tumor").sum())
        dr_sc = dr_ch + dr_tu
        ex_ch = n_ch - dr_ch

        # Plasma VF >= 2.0% sensitivity
        sub2 = sub[sub["Plasma.Variant.Frequency"] >= 2.0]
        n2_ch = int((sub2["Variant.Classification"] == "CH").sum())
        n2_tu = int((sub2["Variant.Classification"] == "Tumor").sum())
        n2_ge = int((sub2["Variant.Classification"] == "Germline").sum())
        n2_sc = n2_ch + n2_tu
        n2_cl = n2_ch + n2_tu + n2_ge
        n2_rep = int(len(sub2))
        assert n2_ch <= n2_sc <= n2_cl <= n2_rep

        pts_ch = int(sub.loc[sub["Variant.Classification"] == "CH", "ID"].nunique())
        return {
            "label": label,
            "n_ch": n_ch, "n_tumor": n_tu, "n_germline": n_ge, "n_unknown": n_un,
            "n_somatic_classified": n_som_cl, "n_classified": n_cl, "n_reportable": n_rep,
            "monotonicity_pass": bool(n_ch <= n_som_cl <= n_cl <= n_rep),
            "ch_of_somatic_classified": wilson_pct_dict(n_ch, n_som_cl, dec=1),
            "ch_of_somatic_clustered_ci": boot_som,
            "ch_of_reportable": wilson_pct_dict(n_ch, n_rep, dec=1),
            "ch_of_reportable_clustered_ci": boot_rep,
            "unique_patients_with_ch": pts_ch,
            "patient_prevalence_of_16812": wilson_pct_dict(pts_ch, m_n_pts, dec=2),
            "drug_rule_excluded_ch": ex_ch,
            "drug_rule_eligible_ch_of_somatic": wilson_pct_dict(dr_ch, dr_sc, dec=1),
            "plasma_vf_ge2": {
                "n_ch": n2_ch, "n_tumor": n2_tu, "n_somatic_classified": n2_sc, "n_classified": n2_cl, "n_reportable": n2_rep,
                "monotonicity_pass": bool(n2_ch <= n2_sc <= n2_cl <= n2_rep),
                "ch_of_somatic_classified": wilson_pct_dict(n2_ch, n2_sc, dec=1),
                "ch_of_reportable": wilson_pct_dict(n2_ch, n2_rep, dec=1),
            },
        }

    genes_eval = CHIP_7 + ["BRCA2", "BRCA1", "JAK2", "SF3B1", "U2AF1", "KRAS", "BRAF", "EGFR"]
    by_gene = {g: summarize_magee_subset(df_m[df_m["gene"] == g], g) for g in genes_eval}
    aggregates = {
        "ALL_REPORTABLE_PANEL": summarize_magee_subset(df_m, "ALL_REPORTABLE_PANEL"),
        "CANONICAL_CHIP7": summarize_magee_subset(df_m[df_m["gene"].isin(CHIP_7)], "CANONICAL_CHIP7"),
        "TIER1_PARPI_ATM_CHEK2": summarize_magee_subset(df_m[df_m["gene"].isin(["ATM", "CHEK2"])], "TIER1_PARPI_ATM_CHEK2"),
    }

    # Exact hotspot-specific negative controls in Magee CSV (for apples-to-apples Figure 3A!)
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

    # Export clean summary CSV for R Wilson-CI & monotonicity cross-verification (incl. VF>=2%!)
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

    return {"jensen_pmc7645740": jensen, "magee_pmc12209822": magee}


def main() -> None:
    print("=========================================================================")
    print("Article 64 (v3.2 Rev 1) — Post-Arbitration Surgical Audit Engine")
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
    pc_pt, pc_heme = build_patient_gene_matrix(pc_cp, pc_cs, pc_mut, "PCAWG", exclude_heme=True)
    um_pt, um_heme = build_patient_gene_matrix(um_cp, um_cs, um_mut, "UMich_Met500", exclude_heme=True)
    pg_pt, pg_heme = build_patient_gene_matrix(pg_cp, pg_cs, pg_mut, "POG570", exclude_heme=True)

    # Exact MSK overlap reconciliation + External solid-tumor accounting (hematologic excluded!)
    p_ch23, p_ch20, p_m50 = set(ch23_pt["PATIENT_ID"]), set(ch20_pt["PATIENT_ID"]), set(m50_pt["PATIENT_ID"])
    msk_union = p_ch23 | p_ch20 | p_m50
    ch23_m50_ov = p_ch23 & p_m50
    ch23_ch20_ov = p_ch23 & p_ch20
    triple_ov = p_ch23 & p_ch20 & p_m50

    # IMPACT-341 PPM1D panel coverage exclusion (GPT Finding #5)
    ch23_no341_ids = set(ch23_cs.loc[ch23_cs["GENE_PANEL"] != "IMPACT341", "PATIENT_ID"])
    m50_no341_ids = set(m50_cs.loc[m50_cs["GENE_PANEL"] != "IMPACT341", "PATIENT_ID"])
    ov_ppm1d_covered = ch23_m50_ov & ch23_no341_ids & m50_no341_ids
    m50_single_spec_ids = set(m50_cs.groupby("PATIENT_ID").size()[lambda s: s == 1].index)

    pc_proj = pc_pt.get("PROJECT_CODE", pd.Series("", index=pc_pt.index)).astype(str)
    pc_tcga_ov_solid = int(pc_proj.str.contains("-US$", regex=True, na=False).sum())
    non_msk_solid_gross = len(tcga_pt) + len(ori_pt) + len(pc_pt) + len(um_pt) + len(pg_pt)
    non_msk_solid_adj = non_msk_solid_gross - pc_tcga_ov_solid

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
        "pcawg_solid_patients": len(pc_pt),
        "pcawg_heme_excluded": pc_heme,
        "pcawg_solid_tcga_us_flagged": pc_tcga_ov_solid,
        "umich_met500_solid_patients": len(um_pt),
        "pog570_solid_patients": len(pg_pt),
        "pog570_heme_excluded": pg_heme,
        "non_msk_solid_gross_patients": non_msk_solid_gross,
        "non_msk_solid_overlap_adjusted_patients": non_msk_solid_adj,
        "external_plasma_jensen_patients": 69,
        "external_plasma_magee_patients": 16812,
        "gnomad_v4_1_individuals": 807162,
    }
    print(f"[INVENTORY] MSK Unique={len(msk_union):,} (CH23∩M50K={len(ch23_m50_ov):,}, PPM1D-covered={len(ov_ppm1d_covered):,}, triple={len(triple_ov):,}) | "
          f"Non-MSK Solid gross={non_msk_solid_gross:,} (excl heme: TCGA {tcga_heme}, PCAWG {pc_heme}, POG570 {pg_heme}; overlap-adj={non_msk_solid_adj:,})")

    # Cohort gene rates (panel-aware for OrigiMed PPM1D AND MSK IMPACT341 PPM1D!)
    cohort_gene_rates = {}
    for cname, df_c in [
        ("MSK_CH_2023", ch23_pt), ("MSK_CH_2020", ch20_pt), ("MSK_50K", m50_pt),
        ("TCGA_32", tcga_pt), ("OrigiMed", ori_pt), ("PCAWG", pc_pt), ("UMich_Met500", um_pt), ("POG570", pg_pt),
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

    # Blood-VAF-stratified tumor penetration (GPT Finding #6: asc. selection bias transparency!)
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
        # Harmonized variant-level VAF >= 5% & ALT >= 8 sensitivity (GPT Finding #1)
        v_ch5 = int(ve_g["joint_vaf5_alt8"].sum())
        v_sm5 = int(ms_g["harm_vaf5_alt8"].sum())
        same_patient_tissue["by_gene"][g] = {
            "tier": "Tier-1 Actionable" if g in TIER1_GENES else "Tier-2 Myeloid/MRD",
            "n_eligible_patients": n_el,
            "n_blood_carriers": k_bl,
            "blood_prevalence": wilson_pct_dict(k_bl, n_el, dec=2),
            "penetration_vaf2": wilson_pct_dict(k_pen2, k_bl, dec=1),
            "penetration_vaf5": wilson_pct_dict(k_pen5, k_bl, dec=1),
            "n_true_somatic": k_som,
            "somatic_prevalence": wilson_pct_dict(k_som, n_el, dec=2),
            "n_cooccurring_pen2_and_somatic": len(p_pen2 & p_som),
            "reconstructed_ch_attribution_vaf2": wilson_pct_dict(k_pen2, k_pen2 + k_som, dec=2),
            "reconstructed_ch_attribution_vaf2_patient_ratio": patient_ratio_ci_dict(len(p_pen2 & p_som), len(p_pen2 - p_som), len(p_som - p_pen2), dec=2),
            "patient_exclusive_attribution_vaf2": wilson_pct_dict(len(p_pen2 - p_som), len(p_pen2 | p_som), dec=2),
            "harmonized_variant_vaf5_ch_share": wilson_pct_dict(v_ch5, v_ch5 + v_sm5, dec=2),
            "tissue_nnd_vaf2": nnd_with_ci(k_pen2, n_el),
            "tissue_nnd_vaf5": nnd_with_ci(k_pen5, n_el),
        }
        dg = same_patient_tissue["by_gene"][g]
        print(f"  [Same-Pt {n_el:,}] {g:6s}: pen2={k_pen2:3d}/{k_bl:4d} ({dg['penetration_vaf2']['pct']:4.1f}%) | "
              f"attr={dg['reconstructed_ch_attribution_vaf2']['pct']:5.2f}% | harmVAF5={dg['harmonized_variant_vaf5_ch_share']['pct']:5.2f}% | NND={dg['tissue_nnd_vaf2']['nnd']}")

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

    # Complete Lineage Matrix summing to EXACT 40,869 (14 major + Small Cell Lung + Remaining Other Solid!)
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
            kp = len(p_pen_l)
            ks = len(p_som_l)
            n11_l = len(p_pen_l & p_som_l)
            lineage_tissue[lin]["genes"][g] = {
                "k_pen2": kp,
                "k_som": ks,
                "n_cooccurring": n11_l,
                "n_eligible": len(elig_l),
                "attribution_vaf2": wilson_pct_dict(kp, kp + ks, dec=2),
                "attribution_vaf2_patient_ratio": patient_ratio_ci_dict(n11_l, len(p_pen_l - p_som_l), len(p_som_l - p_pen_l), dec=2),
            }
    assert sum(v["n_matched"] for v in lineage_tissue.values()) == len(ch23_m50_ov)

    # Harmonized VAF >= 5% & ALT >= 8 Band Overlap Decay (bands sum exactly to Table 1 harmonized VAF>=5% & ALT>=8 share!)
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
            bands_out[blbl] = {"k_chip_in_tumor": k_ch, "k_true_somatic": k_sm, **wilson_pct_dict(k_ch, k_ch + k_sm, dec=1)}
        # Assert exact band sum == harmonized VAF>=5% & ALT>=8 pooled counts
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

    # Positive & Negative Biological Hotspot Controls (Literal ASXL1 G646fs!)
    controls = {"negative_somatic_hotspots": {}, "positive_chip_hotspots": {}}
    vaf_ov_all = vaf_eval[vaf_eval["PATIENT_ID"].isin(ch23_m50_ov)].copy()
    m50_ov_pt = m50_pt[m50_pt["PATIENT_ID"].isin(ch23_m50_ov)].copy()
    for g, hname in [("KRAS", "KRAS G12/G13"), ("BRAF", "BRAF V600E"), ("EGFR", "EGFR L858R")]:
        sub_ch = vaf_ov_all[(vaf_ov_all["GENE"] == g) & vaf_ov_all["joint_vaf2_alt5"]]
        k_t2 = int(sub_ch[sub_ch.apply(lambda r: is_neg_ctrl_hotspot(g, r.get("PROTEIN_CHANGE")), axis=1)]["PATIENT_ID"].nunique())
        k_sm = int(m50_ov_pt[f"nc_{g}_hot"].sum())
        controls["negative_somatic_hotspots"][hname] = {"k_pen2": k_t2, "k_som": k_sm, "attribution_vaf2": wilson_pct_dict(k_t2, k_t2 + k_sm, dec=3)}
    for g, hname in [("DNMT3A", "DNMT3A R882"), ("PPM1D", "PPM1D Exon 6 Trunc"), ("ASXL1", "ASXL1 G646fs")]:
        elig_h = ov_ppm1d_covered if g == "PPM1D" else ch23_m50_ov
        sub_ch = vaf_ov_all[(vaf_ov_all["GENE"] == g) & vaf_ov_all["joint_vaf2_alt5"] & vaf_ov_all["PATIENT_ID"].isin(elig_h)]
        k_t2 = int(sub_ch[sub_ch.apply(lambda r: is_pos_ctrl_hotspot(g, r.get("PROTEIN_CHANGE"), r.get("MUTATION_TYPE"), r.get("PROTEIN_POS_START")), axis=1)]["PATIENT_ID"].nunique())
        k_sm = int(m50_ov_pt[m50_ov_pt["PATIENT_ID"].isin(elig_h)][f"pc_{g}_hot"].sum())
        controls["positive_chip_hotspots"][hname] = {"k_pen2": k_t2, "k_som": k_sm, "attribution_vaf2": wilson_pct_dict(k_t2, k_t2 + k_sm, dec=1)}

    # Multivariable Models: Blood Carriage vs Unconditional Tissue Detection vs Carrier-Conditional Detectability!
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

    t_link = c20[c20["PATIENT_ID"].isin(p_ch23)].copy()
    t_link["ch23_blood_chip7"] = t_link["PATIENT_ID"].isin(blood_any_23).astype(int)
    t_link["ch23_blood_ddr"] = t_link["PATIENT_ID"].isin(blood_ddr_23).astype(int)
    t_link["pen_chip7_vaf2"] = t_link["PATIENT_ID"].isin(pen_any_2).astype(int)
    t_link["pen_classic_vaf2"] = t_link["PATIENT_ID"].isin(pen_cls_2).astype(int)
    t_link["pen_ddr_vaf2"] = t_link["PATIENT_ID"].isin(pen_ddr_2).astype(int)
    t_link["pen_tier1_vaf2"] = t_link["PATIENT_ID"].isin(pen_t1_2).astype(int)
    t_link["purity_10pct"] = t_link["PATIENT_ID"].map(m50_pur_map) * 10.0
    max_nvaf_any = ve7.groupby("PATIENT_ID")["n_vaf"].max().to_dict()
    max_nvaf_ddr = ve7[ve7["GENE"].isin(DDR_CH)].groupby("PATIENT_ID")["n_vaf"].max().to_dict()
    t_link["max_nvaf_any_10pct"] = t_link["PATIENT_ID"].map(max_nvaf_any) * 10.0
    t_link["max_nvaf_ddr_10pct"] = t_link["PATIENT_ID"].map(max_nvaf_ddr) * 10.0

    tissue_covs = ["age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating"]
    t_nl = t_link[(t_link["lineage"] != "Missing_Cancer_Type")].copy()
    t_cc = t_nl.dropna(subset=tissue_covs + ["lin_grp"]).copy()
    t_cc_doc = t_cc[t_cc["TREATMENT_STATUS"].isin(["Untreated", "Treated"])].copy()
    t_cc_no341 = t_cc[t_cc["PATIENT_ID"].isin(ch23_no341_ids)].copy()
    t_car_ddr = t_cc[t_cc["ch23_blood_ddr"] == 1].copy()
    t_car_ddr_no341 = t_car_ddr[t_car_ddr["PATIENT_ID"].isin(ch23_no341_ids)].copy()
    t_car_pur = t_cc[t_cc["ch23_blood_chip7"] == 1].dropna(subset=["purity_10pct"]).copy()
    t_car_pur_single = t_car_pur[t_car_pur["PATIENT_ID"].isin(m50_single_spec_ids)].copy()

    tissue_models = {
        "cohort_flow": {
            "parent_ch23_ch20_intersection": int(len(t_link)),
            "excluded_missing_lineage": int(len(t_link) - len(t_nl)),
            "after_nonmissing_lineage": int(len(t_nl)),
            "excluded_missing_covariates": int(len(t_nl) - len(t_cc)),
            "complete_case_n": int(len(t_cc)),
            "complete_case_treatment_status_counts": {str(k): int(v) for k, v in t_cc["TREATMENT_STATUS"].fillna("Missing").value_counts().items()},
            "documented_tx_n": int(len(t_cc_doc)),
            "documented_tx_excluded_unknown": int(len(t_cc) - len(t_cc_doc)),
            "documented_tx_in_triple_matched": int(t_cc_doc["PATIENT_ID"].isin(p_m50).sum()),
            "documented_tx_not_in_m50k": int((~t_cc_doc["PATIENT_ID"].isin(p_m50)).sum()),
            "non_impact341_n": int(len(t_cc_no341)),
            "impact341_excluded_in_complete_case": int(len(t_cc) - len(t_cc_no341)),
            "carrier_ddr_n": int(len(t_car_ddr)),
            "carrier_ddr_non_impact341_n": int(len(t_car_ddr_no341)),
            "carrier_any_chip7_in_complete_case": int((t_cc["ch23_blood_chip7"] == 1).sum()),
            "carrier_purity_n": int(len(t_car_pur)),
            "carrier_purity_missing_or_non_m50k": int((t_cc["ch23_blood_chip7"] == 1).sum() - len(t_car_pur)),
            "carrier_purity_single_specimen_n": int(len(t_car_pur_single)),
            "purity_source_field": "MSK-IMPACT-50K clinical_sample.tsv TUMOR_PURITY (first listed specimen per patient)",
        },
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
        "pen_tier1_logit": fit_unpenalized_glm(t_cc, "pen_tier1_vaf2", tissue_covs, extra_dummies=["lin_grp"], family="binomial"),
        "carrier_conditional_pen_purity_logit": fit_unpenalized_glm(t_car_pur, "pen_chip7_vaf2", tissue_covs + ["purity_10pct"], extra_dummies=["lin_grp"], family="binomial"),
        "carrier_conditional_pen_purity_single_spec_logit": fit_unpenalized_glm(t_car_pur_single, "pen_chip7_vaf2", tissue_covs + ["purity_10pct"], extra_dummies=["lin_grp"], family="binomial"),
        "carrier_conditional_pen_purity_blood_vaf_sens_logit": fit_unpenalized_glm(t_car_pur.dropna(subset=["max_nvaf_any_10pct"]), "pen_chip7_vaf2", tissue_covs + ["purity_10pct", "max_nvaf_any_10pct"], extra_dummies=["lin_grp"], family="binomial"),
    }
    print(f"\n[MECHANISTIC DECOMPOSITION: N={len(t_cc):,} (DocTx={len(t_cc_doc):,}, DDR Carriers={len(t_car_ddr):,}, Purity Carriers={len(t_car_pur):,})]")
    for k in ("blood_ddr_carriage_in_linked_logit", "pen_ddr_logit", "pen_ddr_doc_tx_sens_logit", "carrier_ddr_conditional_detect_logit", "carrier_conditional_pen_purity_logit"):
        tm_k = tissue_models[k]["terms"]
        ex = f" | Purity+10%={tm_k['purity_10pct']['est']:.3f}(P={tm_k['purity_10pct']['p']:.3g})" if "purity_10pct" in tm_k else ""
        print(f"  {k:40s}: Age={tm_k['age_10y']['est']:.2f} | Plat={tm_k['tx_platinum']['est']:.2f}(P={tm_k['tx_platinum']['p']:.3g}) | Alk={tm_k['tx_alkylating']['est']:.2f}(P={tm_k['tx_alkylating']['p']:.3g}){ex}")

    # Strictly Documented TREATMENT_STATUS All-6 Age x Exposure Observed Tissue Strata (Complete 22,292 Accounting!)
    tri = t_link[t_link["PATIENT_ID"].isin(p_m50)].copy()
    is_strict_untx = (tri["TREATMENT_STATUS"] == "Untreated") & (tri["tx_platinum"] == 0) & (tri["tx_xrt"] == 0) & (tri["tx_alkylating"].fillna(0) == 0)
    is_doc_plat_xrt = (tri["TREATMENT_STATUS"] == "Treated") & ((tri["tx_platinum"] == 1) | (tri["tx_xrt"] == 1))
    is_doc_other_tx = (tri["TREATMENT_STATUS"] == "Treated") & (~is_doc_plat_xrt)
    is_unknown_tx = ~tri["TREATMENT_STATUS"].isin(["Untreated", "Treated"])

    # Assign mutually exclusive partition of all 22,292 triple-matched patients!
    tri["tx_partition"] = np.where(
        is_strict_untx, "Strictly_Untreated",
        np.where(is_doc_plat_xrt, "Documented_Prior_Plat_XRT",
                 np.where(is_doc_other_tx, "Documented_Other_Therapy_No_Plat_XRT", "Unknown_or_Incomplete_Treatment"))
    )
    part_counts = tri["tx_partition"].value_counts().to_dict()
    assert sum(part_counts.values()) == len(tri)

    observed_strata_6 = {"triple_matched_total": len(tri), "partition_counts": part_counts, "strata": {}}
    age_defs = [("<50 yr", tri["age_yr"] < 50), ("50–69 yr", (tri["age_yr"] >= 50) & (tri["age_yr"] < 70)), ("≥70 yr", tri["age_yr"] >= 70)]
    for albl, amask in age_defs:
        for tlbl, pval in [("Strictly Untreated", "Strictly_Untreated"), ("Prior Platinum/XRT", "Documented_Prior_Plat_XRT")]:
            sub = tri[amask & (tri["tx_partition"] == pval)]
            ns = len(sub)
            ka, kd, kt = int(sub["pen_chip7_vaf2"].sum()), int(sub["pen_ddr_vaf2"].sum()), int(sub["pen_tier1_vaf2"].sum())
            key = f"{albl} {tlbl}"
            observed_strata_6["strata"][key] = {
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
    print(f"\n[STRICTLY DOCUMENTED 6 STRATA PARTITION of N={len(tri):,}]: {part_counts}")
    for k, v in observed_strata_6["strata"].items():
        print(f"  {k:30s} (n={v['n_patients']:4d}): Any7={v['tissue_pen_any_chip7']['pct']:5.2f}% (NND {v['tissue_nnd_any_chip7']['nnd']}) | DDR={v['tissue_pen_ddr']['pct']:5.2f}% ({v['tissue_pen_ddr']['k']}/{v['n_patients']}, NND {v['tissue_nnd_ddr']['nnd']})")

    # Blood-CH Multivariable Therapy Models (MSK-CH-2020)
    tx_covs_main = ["age_10y", "is_male", "ever_smoker", "tx_platinum", "tx_alkylating", "tx_xrt", "tx_topo_i", "tx_topo_ii", "tx_taxane", "tx_io"]
    c20_tx = c20[(c20["lineage"] != "Missing_Cancer_Type")].dropna(subset=tx_covs_main + ["lin_grp", "race_clean"]).copy()
    reg_models = {
        "any_chip7_logit": fit_unpenalized_glm(c20_tx, "any_chip7", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="binomial"),
        "classic_myeloid_logit": fit_unpenalized_glm(c20_tx, "any_classic", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="binomial"),
        "ddr_chip_logit": fit_unpenalized_glm(c20_tx, "any_ddr", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="binomial"),
        "any_chip7_poisson": fit_unpenalized_glm(c20_tx, "any_chip7", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="poisson"),
        "ddr_chip_poisson": fit_unpenalized_glm(c20_tx, "any_ddr", tx_covs_main, extra_dummies=["lin_grp", "race_clean"], family="poisson"),
    }
    c20_plat = c20[(c20["lineage"] != "Missing_Cancer_Type")].dropna(subset=["age_10y", "is_male", "ever_smoker", "tx_carboplatin", "tx_cisplatin", "tx_oxaliplatin", "tx_alkylating", "xrt_tertile", "lin_grp"]).copy()
    c20_plat["xrt_t1"] = (c20_plat["xrt_tertile"] == 1).astype(int)
    c20_plat["xrt_t2"] = (c20_plat["xrt_tertile"] == 2).astype(int)
    c20_plat["xrt_t3"] = (c20_plat["xrt_tertile"] == 3).astype(int)
    reg_models["ddr_platinum_subtype_xrt_dose"] = fit_unpenalized_glm(
        c20_plat, "any_ddr",
        ["age_10y", "is_male", "ever_smoker", "tx_carboplatin", "tx_cisplatin", "tx_oxaliplatin", "tx_alkylating", "xrt_t1", "xrt_t2", "xrt_t3"],
        extra_dummies=["lin_grp"], family="binomial",
    )

    # External Non-MSK Solid-Tumor Somatic Context (Hematologic Excluded!)
    external_somatic = {}
    for cname in ["TCGA_32", "OrigiMed", "PCAWG", "UMich_Met500", "POG570"]:
        covered = [g for g in CHIP_7 if cohort_gene_rates[cname][g].get("panel_covered")]
        msk_som = [cohort_gene_rates["MSK_50K"][g]["pct"] for g in covered]
        ext_som = [cohort_gene_rates[cname][g]["pct"] for g in covered]
        rho_som, p_som = stats.spearmanr(msk_som, ext_som)
        external_somatic[cname] = {
            "n_solid_patients": cohort_gene_rates[cname]["n_cohort"],
            "n_genes_covered": len(covered),
            "spearman_direct_somatic_rho": round(float(rho_som), 4),
            "spearman_direct_somatic_p": float(p_som),
            "by_gene": {g: cohort_gene_rates[cname][g] for g in CHIP_7},
        }
        print(f"  [Ext Solid Context] {cname:14s} (N={external_somatic[cname]['n_solid_patients']:5d}, {len(covered)}/7g): direct somatic rho={rho_som:.3f} (P={p_som:.3f})")

    # gnomAD v4.1 Per-Track PASS Union Audit — Separating HGVSp-Matched (7,182) vs Unmatched/Splice (4,801)
    gnomad_summary = json.loads((RAW_DIR / "gnomad_v4_1/gnomad_v4_1_qc_summary.json").read_text(encoding="utf-8"))
    gnomad_audit = {
        "qc_rule": "Per-track PASS union (EXOME_QC_PASS == 1 OR GENOME_QC_PASS == 1)",
        "qc_summary": gnomad_summary,
        "by_gene": {},
        "chip_mutation_evasion": {},
    }

    def short_prot(hgvsp: str) -> str:
        s = str(hgvsp or "").split(":")[-1].replace("p.", "")
        aa3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*"}
        for k3, k1 in aa3.items():
            s = s.replace(k3, k1)
        return s

    for g in CHIP_7:
        gdf = pd.read_csv(RAW_DIR / f"gnomad_v4_1/gnomad_v4_1_{g}_qc_pass.tsv", sep="\t", low_memory=False)
        gdf["prot_short"] = gdf["HGVSP"].map(short_prot)
        coding_mask = gdf["CONSEQUENCE"].astype(str).str.contains("missense|stop_gained|frameshift|splice_donor|splice_acceptor|inframe", na=False)
        gc = gdf[coding_mask].copy()
        anc_cols = [f"AF_{a}" for a in ANCESTRIES_8]
        gdf["popmax_af"] = gdf[anc_cols].apply(pd.to_numeric, errors="coerce").max(axis=1, skipna=True)
        prot_max_af = gdf.groupby("prot_short")["AF_PASS"].max().to_dict()
        prot_max_popmax = gdf.groupby("prot_short")["popmax_af"].max().to_dict()
        prot_min_popmax = gdf.groupby("prot_short")["popmax_af"].min().to_dict()
        prot_counts = gdf[gdf["prot_short"].notna() & (gdf["prot_short"] != "") & (gdf["prot_short"] != "nan")].groupby("prot_short").size()
        multi_keys = set(prot_counts[prot_counts > 1].index)
        ch_g = ch23_m[ch23_m["GENE"] == g].copy()
        ch_g["gnomad_af_raw"] = ch_g["PROTEIN_CHANGE"].astype(str).map(prot_max_af)
        ch_g["gnomad_popmax_raw"] = ch_g["PROTEIN_CHANGE"].astype(str).map(prot_max_popmax)
        ch_g["gnomad_popmax_min"] = ch_g["PROTEIN_CHANGE"].astype(str).map(prot_min_popmax)
        matched = ch_g[ch_g["gnomad_af_raw"].notna()]
        n_m = len(ch_g)
        n_matched = len(matched)
        n_multi_key = int(matched["PROTEIN_CHANGE"].astype(str).isin(multi_keys).sum())
        n_unmatched = n_m - n_matched
        n_splice = int(ch_g["PROTEIN_CHANGE"].astype(str).str.contains("splice", case=False, na=False).sum())
        ev_glob_m = int((matched["gnomad_af_raw"] < 0.001).sum())
        ev_pop_m = int((matched["gnomad_popmax_raw"] < 0.001).sum())
        ev_pop_min_m = int((matched["gnomad_popmax_min"] < 0.001).sum())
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
        gnomad_audit["chip_mutation_evasion"][g] = {
            "n_msk_ch23_muts": n_m,
            "matched_hgvsp_k": n_matched,
            "matched_hgvsp_pct": round(100.0 * n_matched / max(1, n_m), 1),
            "matched_multi_allele_key_k": n_multi_key,
            "unmatched_k": n_unmatched,
            "n_splice_no_hgvsp": n_splice,
            "max_matched_global_af": round(float(matched["gnomad_af_raw"].max()), 6) if n_matched else 0.0,
            "matched_evade_global_lt_0_1pct_k": ev_glob_m,
            "matched_evade_global_lt_0_1pct_pct": round(100.0 * ev_glob_m / max(1, n_matched), 2),
            "matched_evade_popmax_lt_0_1pct_k": ev_pop_m,
            "matched_evade_popmax_lt_0_1pct_pct": round(100.0 * ev_pop_m / max(1, n_matched), 2),
            "matched_evade_popmax_min_k": ev_pop_min_m,
            "popmax_flagged_ge_0_1pct_k": n_matched - ev_pop_m,
        }

    # Empirical Paired Plasma-WBC Benchmarks (Jensen PMC7645740 & Magee PMC12209822)
    empirical_plasma = compute_empirical_plasma_benchmarks()

    # Supplementary-Only Illustrative Uncalibrated Modeled Sensitivity Grid (STRICTLY NON-EMPIRICAL!)
    def modeled_ratio(p_ch: float, p_sm: float) -> float:
        return round(100.0 * p_ch / (p_ch + p_sm), 1) if (p_ch + p_sm) > 0 else 0.0

    supp_modeled = {"empirical": False, "note": "Illustrative uncalibrated hypothetical sensitivity exercise strictly for Supplementary Material.", "by_gene": {}}
    from decimal import Decimal, ROUND_HALF_UP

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

    # Corrected Public FDA SSED & Approved Labeling Summaries (GPT Finding #14!)
    fda_ssed = [
        {
            "assay": "FoundationOne Liquid CDx",
            "pma": "P190032",
            "original_approval_date": "2020-08-26",
            "panel_scope": "324 genes interrogated (311 reported) from peripheral-blood plasma cfDNA",
            "matched_wbc_control": "No (plasma-only cfDNA workflow)",
            "parpi_cdx_context": "FDA-approved plasma CDx for rucaparib (BRCA1/2) and olaparib (BRCA1, BRCA2, and ATM in mCRPC; broader 14-gene HRR indication resides on tissue CDx)",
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

    # Export Clean CSVs for Expanded Independent R 4.5.3 Cross-Verification
    t_cc[["PATIENT_ID", "ch23_blood_ddr", "pen_chip7_vaf2", "pen_classic_vaf2", "pen_ddr_vaf2", "pen_tier1_vaf2", "age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating", "lin_grp"]].to_csv(R_IN_DIR / "msk_tissue_pen_reg.csv", index=False)
    t_cc_doc[["PATIENT_ID", "pen_ddr_vaf2", "age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating", "lin_grp"]].to_csv(R_IN_DIR / "msk_tissue_pen_doc_tx.csv", index=False)
    t_car_ddr[["PATIENT_ID", "pen_ddr_vaf2", "age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating", "lin_grp"]].to_csv(R_IN_DIR / "msk_carrier_ddr_cond.csv", index=False)
    t_car_pur[["PATIENT_ID", "pen_chip7_vaf2", "age_10y", "is_male", "tx_platinum", "tx_xrt", "tx_alkylating", "purity_10pct", "lin_grp"]].to_csv(R_IN_DIR / "msk_carrier_pen_purity.csv", index=False)
    c20_tx[["PATIENT_ID", "any_chip7", "any_classic", "any_ddr", "age_10y", "is_male", "ever_smoker", "tx_platinum", "tx_alkylating", "tx_xrt", "tx_topo_i", "tx_topo_ii", "tx_taxane", "tx_io", "lin_grp", "race_clean"]].to_csv(R_IN_DIR / "msk_ch20_tx_reg.csv", index=False)
    c20_plat[["PATIENT_ID", "any_ddr", "age_10y", "is_male", "ever_smoker", "tx_carboplatin", "tx_cisplatin", "tx_oxaliplatin", "tx_alkylating", "xrt_t1", "xrt_t2", "xrt_t3", "lin_grp"]].to_csv(R_IN_DIR / "msk_ch20_plat_xrt.csv", index=False)

    master = {
        "study_id": "Article64_v3.2_Rev1_GenomeMedicine",
        "version": "v3.2",
        "target_journal": "Genome Medicine",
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
    print(f"\n[DONE v3.2 Rev 1] Saved {out_p} ({out_p.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
