#!/usr/bin/env python3
"""Merge independent R 4.5.3 verification  into master_results.json across primary, Firth, prespecified, IPW, and plasma benchmarks."""
from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"

master = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
rver = json.loads((RES_DIR / "r_p18_verification.json").read_text(encoding="utf-8"))
tm = master["tissue_penetration_multivariable_models"]
rm = master["blood_therapy_regression_models"]
pm = master["empirical_paired_plasma_benchmarks"]

reg_pairs = [
    ("Linked Blood DDR Carriage: Platinum aOR", tm["blood_ddr_carriage_in_linked_logit"]["terms"]["tx_platinum"], rver["blood_ddr_linked_plat"]),
    ("Linked Blood DDR Carriage: Alkylator aOR", tm["blood_ddr_carriage_in_linked_logit"]["terms"]["tx_alkylating"], rver["blood_ddr_linked_alk"]),
    ("Composite Tissue Any 7-Gene CH: Age (+10 yr) aOR", tm["pen_any_chip7_logit"]["terms"]["age_10y"], rver["tissue_pen_any_age10y"]),
    ("Composite Tissue Classic Myeloid: Platinum aOR", tm["pen_classic_logit"]["terms"]["tx_platinum"], rver["tissue_pen_cls_plat"]),
    ("Composite Tissue DDR Screening Yield: Age (+10 yr) aOR", tm["pen_ddr_logit"]["terms"]["age_10y"], rver["tissue_pen_ddr_age10y"]),
    ("Composite Tissue DDR Screening Yield: Platinum aOR", tm["pen_ddr_logit"]["terms"]["tx_platinum"], rver["tissue_pen_ddr_plat"]),
    ("Composite Tissue DDR Screening Yield: Alkylator aOR", tm["pen_ddr_logit"]["terms"]["tx_alkylating"], rver["tissue_pen_ddr_alk"]),
    ("Composite Tissue DDR Screening Yield: XRT aOR", tm["pen_ddr_logit"]["terms"]["tx_xrt"], rver["tissue_pen_ddr_xrt"]),
    ("Composite Tissue DDR Poisson (HC0): Platinum aPR", tm["pen_ddr_poisson"]["terms"]["tx_platinum"], rver["tissue_pen_ddr_poisson_plat"]),
    ("Composite Tissue DDR (Documented Tx N=9,880): Platinum aOR", tm["pen_ddr_doc_tx_sens_logit"]["terms"]["tx_platinum"], rver["tissue_pen_ddr_doct_plat"]),
    ("Composite Tissue DDR (Documented Tx N=9,880): Alkylator aOR", tm["pen_ddr_doc_tx_sens_logit"]["terms"]["tx_alkylating"], rver["tissue_pen_ddr_doct_alk"]),
    ("Carrier-Conditional DDR Detect: Platinum aOR", tm["carrier_ddr_conditional_detect_logit"]["terms"]["tx_platinum"], rver["carrier_ddr_cond_plat"]),
    ("Carrier-Conditional DDR Detect: Alkylator aOR", tm["carrier_ddr_conditional_detect_logit"]["terms"]["tx_alkylating"], rver["carrier_ddr_cond_alk"]),
    ("Composite Tissue Tier-1: Platinum aOR", tm["pen_tier1_logit"]["terms"]["tx_platinum"], rver["tissue_pen_tier1_plat"]),
    ("Carrier Conditional Purity (+10%): aOR", tm["carrier_conditional_pen_purity_logit"]["terms"]["purity_10pct"], rver["carrier_pen_purity10"]),
    ("Firth Composite Tissue DDR: Platinum aOR (PPL CI)", tm["pen_ddr_firth"]["terms"]["tx_platinum"], rver["firth_tissue_ddr_plat"]),
    ("Firth Documented Tx Tissue DDR: Platinum aOR (PPL CI)", tm["pen_ddr_doc_tx_firth"]["terms"]["tx_platinum"], rver["firth_tissue_ddr_doct_plat"]),
    ("Firth Carrier-Conditional DDR: Platinum aOR (PPL CI)", tm["carrier_ddr_conditional_firth"]["terms"]["tx_platinum"], rver["firth_carrier_ddr_plat"]),
    ("Firth Composite Tissue Tier-1: Platinum aOR (PPL CI)", tm["pen_tier1_firth"]["terms"]["tx_platinum"], rver["firth_tissue_tier1_plat"]),
    ("Prespecified Top-5 Lineage GLM Tissue DDR: Platinum aOR", tm["pen_ddr_prespec5_logit"]["terms"]["tx_platinum"], rver["prespec5_tissue_ddr_glm_plat"]),
    ("Prespecified Top-5 Lineage Firth Tissue DDR: Platinum aOR", tm["pen_ddr_prespec5_firth"]["terms"]["tx_platinum"], rver["prespec5_tissue_ddr_firth_plat"]),
    ("Stabilized IPW Blood DDR Carriage: Platinum aOR", tm["blood_ddr_ipw_logit"]["terms"]["tx_platinum"], rver["ipw_blood_ddr_plat"]),
    ("Stabilized IPW Composite Tissue DDR: Platinum aOR", tm["pen_ddr_ipw_logit"]["terms"]["tx_platinum"], rver["ipw_tissue_ddr_plat"]),
    ("Stabilized IPW Carrier-Conditional DDR: Platinum aOR", tm["carrier_ddr_ipw_logit"]["terms"]["tx_platinum"], rver["ipw_carrier_ddr_plat"]),
    ("Stabilized IPW Composite Tissue Tier-1: Platinum aOR", tm["pen_tier1_ipw_logit"]["terms"]["tx_platinum"], rver["ipw_tissue_tier1_plat"]),
    ("Blood Classic Myeloid (MSK-CH-2020): Platinum aOR", rm["classic_myeloid_logit"]["terms"]["tx_platinum"], rver["blood_cls_plat"]),
    ("Blood DDR-CH (MSK-CH-2020): Platinum aOR", rm["ddr_chip_logit"]["terms"]["tx_platinum"], rver["blood_ddr_plat"]),
    ("Blood DDR-CH (MSK-CH-2020): XRT aOR", rm["ddr_chip_logit"]["terms"]["tx_xrt"], rver["blood_ddr_xrt"]),
    ("Blood DDR-CH Poisson (HC0): Platinum aPR", rm["ddr_chip_poisson"]["terms"]["tx_platinum"], rver["blood_ddr_poisson_plat"]),
    ("Blood DDR Subtype: Carboplatin aOR", rm["ddr_platinum_subtype_xrt_dose"]["terms"]["tx_carboplatin"], rver["blood_ddr_carbo"]),
    ("Blood DDR Subtype: Oxaliplatin aOR", rm["ddr_platinum_subtype_xrt_dose"]["terms"]["tx_oxaliplatin"], rver["blood_ddr_oxali"]),
    ("Blood DDR Subtype: Cisplatin aOR", rm["ddr_platinum_subtype_xrt_dose"]["terms"]["tx_cisplatin"], rver["blood_ddr_cis"]),
    ("Blood DDR XRT 3rd EQD Tertile aOR", rm["ddr_platinum_subtype_xrt_dose"]["terms"]["xrt_t3"], rver["blood_ddr_xrt_t3"]),
]

parity = []
for lbl, py_d, r_d in reg_pairs:
    d_est = round(abs(float(py_d["est"]) - float(r_d["est"])), 5)
    d_lo = round(abs(float(py_d["ci_lo"]) - float(r_d["ci_lo"])), 5)
    d_hi = round(abs(float(py_d["ci_hi"]) - float(r_d["ci_hi"])), 5)
    d_se = round(abs(float(py_d["se"]) - float(r_d["se"])), 5)
    mx = max(d_est, d_lo, d_hi, d_se)
    ok = mx <= 0.001
    parity.append({
        "metric": lbl, "type": "regression",
        "py_est": py_d["est"], "r_est": r_d["est"],
        "py_ci": [py_d["ci_lo"], py_d["ci_hi"]], "r_ci": [r_d["ci_lo"], r_d["ci_hi"]],
        "max_abs_diff_est_ci_se": mx, "pass": ok,
    })
    print(f"  [{'PASS' if ok else 'FAIL'}] {lbl:58s} est={py_d['est']:.4f}/{r_d['est']:.4f} max|Δ|={mx:.5f}")

# Check ALL 21 prespecified non-clustered closed-form plasma Wilson CIs (all-LOD & VAF >= 2%)
pw = rver["plasma_wbc_wilson"]
pl_checks = [
    ("Jensen PARPi Variant CH/Somatic (Wilson)", pm["jensen_pmc7645740"]["variant_level_parpi_genes"]["ch_of_somatic_classified"], pw["Jensen_PMC7645740__Variant_PARPi_Genes"]["ch_of_somatic"]),
    ("Jensen PARPi Variant CH/Reportable (Wilson)", pm["jensen_pmc7645740"]["variant_level_parpi_genes"]["ch_of_all_reportable"], pw["Jensen_PMC7645740__Variant_PARPi_Genes"]["ch_of_reportable"]),
    ("Magee ALL Somatic CH (Wilson)", pm["magee_pmc12209822"]["aggregates"]["ALL_REPORTABLE_PANEL"]["ch_of_somatic_classified"], pw["Magee_PMC12209822__ALL_REPORTABLE_PANEL"]["ch_of_somatic"]),
]
for g in ["DNMT3A", "TET2", "ASXL1", "PPM1D", "CHEK2", "ATM", "TP53", "BRCA2", "BRCA1"]:
    pl_checks.append((f"Magee {g} All-LOD CH/Somatic (Wilson)", pm["magee_pmc12209822"]["by_gene"][g]["ch_of_somatic_classified"], pw[f"Magee_PMC12209822__{g}"]["ch_of_somatic"]))
    pl_checks.append((f"Magee {g} VAF ≥2% CH/Somatic (Wilson)", pm["magee_pmc12209822"]["by_gene"][g]["plasma_vf_ge2"]["ch_of_somatic_classified"], pw[f"Magee_VF2__{g}"]["ch_of_somatic"]))

for lbl, py_d, r_d in pl_checks:
    mx = round(max(abs(py_d["pct"] - r_d["pct"]), abs(py_d["ci_lo"] - r_d["ci_lo"]), abs(py_d["ci_hi"] - r_d["ci_hi"])), 5)
    ok = mx <= 0.001
    parity.append({
        "metric": lbl, "type": "plasma_wilson",
        "py_est": py_d["pct"], "r_est": r_d["pct"],
        "py_ci": [py_d["ci_lo"], py_d["ci_hi"]], "r_ci": [r_d["ci_lo"], r_d["ci_hi"]],
        "max_abs_diff_est_ci_se": mx, "pass": ok,
    })

assert all(x["pass"] for x in parity), "Parity check exceeded tolerance!"
master["r_verification"] = rver
master["python_r_parity"] = parity
(RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
mx_all = max(x["max_abs_diff_est_ci_se"] for x in parity)
print(f"\nMERGED {len(parity)}/{len(parity)} Python–R parity checks (33 regression + 21 plasma Wilson; max |Δ| = {mx_all:.5f})!")
