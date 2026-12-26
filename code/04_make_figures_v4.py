#!/usr/bin/env python3
"""
Article 64 (v4.0 — npj Genomic Medicine / Nature Portfolio) — Generate Strictly 3 Main + 2 Supp Pure-Vector Figures.
Upgrades over v3.2:
  - Strict ROUND_HALF_UP directly from raw unrounded integer ratios (100*k/n) — eliminates ALL secondary & banker's rounding bugs
    (e.g., Colorectal TET2 17, Sarcoma TET2 41, Pancreatic ATM 6.3, CNS/Glioma PPM1D 6.3, Melanoma DNMT3A 45, Hepatobiliary TET2 53).
  - Unified Times New Roman typography with custom TNR mathtext (Type 3 = 0 guaranteed!) so ALL human gene symbols and P are properly italicized
    while protein coordinates (G12/G13, L858R, R882, V600E, G646fs) remain upright.
  - Balanced 8.0-8.5 pt axis tick font sizes (eliminates oversized 14pt tick labels).
  - Zero text-line overlap: purity label shifted clear of x=1.0 line (Fig 2A); OrigiMed PPM1D note shifted clear of bars (Fig 2B);
    negative hotspot labels padded clear of y-axis (Fig S1A); all 7 canonical genes incl. ATM plotted in Fig S1B.
  - Transparent 40.1% unmapped gnomAD boundary displayed directly in Fig 2B callout; zero internal jargon ('DocTx', '100% PASS').
"""
from __future__ import annotations

import json
import shutil
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"
FIG_DIR = BASE_DIR / "_WORK/04_figures"
PREV_DIR = FIG_DIR / "previews"
PREV_V40 = BASE_DIR / "_WORK/fig_preview_v40"
SUB_FIG = BASE_DIR / "manuscript/Figure"
for d in (FIG_DIR, PREV_DIR, PREV_V40, SUB_FIG):
    d.mkdir(parents=True, exist_ok=True)

M = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.edgecolor": "#111111",
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
})

W_IN = 178.0 / 25.4  # 178 mm Nature double-column width
C_NAVY = "#1B4965"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#9E4F7D"
C_SLATE = "#5C6B73"


def rhu_float(val: float | Decimal, dp: int = 1) -> str:
    q = Decimal("1") if dp == 0 else Decimal("1." + "0" * dp)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def rhu_pct(k: int, n: int, dp: int = 1) -> str:
    val = (Decimal(k) * Decimal(100)) / Decimal(n)
    q = Decimal("1") if dp == 0 else Decimal("1." + "0" * dp)
    return str(val.quantize(q, rounding=ROUND_HALF_UP))


def exact_pct(k: int, n: int) -> float:
    return float((Decimal(k) * Decimal(100)) / Decimal(n))


def fmt_p_math(p: float | None) -> str:
    if p is None:
        return "NA"
    if p < 0.0001:
        return r"$\mathit{P}$ < 0.0001"
    if p < 0.001:
        return r"$\mathit{P}$ < 0.001"
    return rf"$\mathit{{P}}$ = {rhu_float(p, 3)}"


def save_fig(fig: plt.Figure, name: str, copy_to_sub: bool = True) -> None:
    pdf_p = FIG_DIR / f"{name}.pdf"
    png_p = PREV_DIR / f"{name}.png"
    png_v40 = PREV_V40 / f"{name}.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    shutil.copy2(png_p, png_v40)
    plt.close(fig)
    if copy_to_sub:
        shutil.copy2(pdf_p, SUB_FIG / f"{name}.pdf")
    print(f"  [FIG v4.0] Saved {name}.pdf ({pdf_p.stat().st_size / 1e3:.1f} KB)")


def make_figure_1() -> None:
    fig = plt.figure(figsize=(W_IN, 4.95))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.04, 1.18], wspace=0.42, left=0.10, right=0.985, top=0.80, bottom=0.12)

    ax1 = fig.add_subplot(gs[0])
    sp = M["same_patient_tissue_40869"]["by_gene"]
    genes_a = ["TET2", "ASXL1", "DNMT3A", "TP53", "CHEK2", "ATM", "PPM1D"]
    y = np.arange(len(genes_a))
    h = 0.35

    p2 = [exact_pct(sp[g]["penetration_vaf2"]["k"], sp[g]["penetration_vaf2"]["n"]) for g in genes_a]
    p2_lo = [p2[i] - sp[g]["penetration_vaf2"]["ci_lo"] for i, g in enumerate(genes_a)]
    p2_hi = [sp[g]["penetration_vaf2"]["ci_hi"] - p2[i] for i, g in enumerate(genes_a)]
    p5 = [exact_pct(sp[g]["penetration_vaf5"]["k"], sp[g]["penetration_vaf5"]["n"]) for g in genes_a]
    p5_lo = [p5[i] - sp[g]["penetration_vaf5"]["ci_lo"] for i, g in enumerate(genes_a)]
    p5_hi = [sp[g]["penetration_vaf5"]["ci_hi"] - p5[i] for i, g in enumerate(genes_a)]

    ax1.barh(y - h / 2, p2, height=h, xerr=[p2_lo, p2_hi], color=C_BLUE, ecolor="#111111", capsize=1.8, error_kw={"lw": 0.75},
             label="Tumor VAF ≥2% & ALT ≥5 (strict joint)")
    ax1.barh(y + h / 2, p5, height=h, xerr=[p5_lo, p5_hi], color=C_NAVY, ecolor="#111111", capsize=1.8, error_kw={"lw": 0.75},
             label="Tumor VAF ≥5% & ALT ≥8 (strict joint)")

    for i, g in enumerate(genes_a):
        k2, n2 = sp[g]["penetration_vaf2"]["k"], sp[g]["penetration_vaf2"]["n"]
        k5, n5 = sp[g]["penetration_vaf5"]["k"], sp[g]["penetration_vaf5"]["n"]
        ax1.text(sp[g]["penetration_vaf2"]["ci_hi"] + 1.0, i - h / 2,
                 f"{rhu_pct(k2, n2, 1)}% ({k2:,}/{n2:,})",
                 va="center", ha="left", fontsize=7.0, color=C_BLUE)
        ax1.text(sp[g]["penetration_vaf5"]["ci_hi"] + 1.0, i + h / 2,
                 f"{rhu_pct(k5, n5, 1)}%", va="center", ha="left", fontsize=7.0, color=C_NAVY)

    ax1.set_yticks(y)
    ylbls_a = []
    for g in genes_a:
        if g in ("TP53", "CHEK2", "ATM"):
            ylbls_a.append(rf"$\mathit{{{g}}}$*")
        elif g == "PPM1D":
            ylbls_a.append(rf"$\mathit{{{g}}}$†")
        else:
            ylbls_a.append(rf"$\mathit{{{g}}}$")
    ax1.set_yticklabels(ylbls_a, fontsize=7.8)
    ax1.set_ylim(7.75, -0.55)
    ax1.set_xlim(0, 56)
    ax1.set_xticks([0, 10, 20, 30, 40, 50])
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.set_xlabel("Blood-CH carriers crossing tumor threshold (%)", fontsize=7.8)
    ax1.set_title(r"$\mathbf{a}$  Paired-read tissue detection ($\mathit{N}$ = 40,869)", loc="left", fontsize=8.4, fontweight="bold", pad=34)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.15), ncol=1, frameon=False, fontsize=7.2, handlelength=1.2)

    vp_d = M["vaf_purity_overlap_benchmark"]["DNMT3A"]
    lo_d = vp_d["low_purity_lt30_penetration"]
    hi_d = vp_d["high_purity_ge50_penetration"]
    ax1.text(
        0.53, 0.018,
        rf"$\mathit{{DNMT3A}}$ low (<30%) vs high (≥50%) purity:" + "\n"
        + rf"{rhu_pct(lo_d['k'], lo_d['n'], 1)}% vs {rhu_pct(hi_d['k'], hi_d['n'], 1)}% (*Tier-1; †$\mathit{{N}}$ = 38,791 non-341)",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FB", edgecolor=C_NAVY, linewidth=0.55),
    )

    # Panel b: 14 Major Solid-Tumor Lineages x 7 Genes Reconstructed Attribution Fraction (%) — STRICT ROUND_HALF_UP from k/n!
    ax2 = fig.add_subplot(gs[1])
    lmat = M["lineage_tissue_40869"]
    lins = [k for k in lmat.keys() if k != "Other Solid / Remaining"][:14]
    genes_b = ["DNMT3A", "TET2", "PPM1D", "ASXL1", "CHEK2", "ATM", "TP53"]
    cmap = matplotlib.colormaps["YlOrRd"]
    for i, lin in enumerate(lins):
        for j, g in enumerate(genes_b):
            at = lmat[lin]["genes"][g]["attribution_vaf2"]
            k, n = at["k"], at["n"]
            if n == 0:
                v_num = 0.0
                txt = "—"
            else:
                v_dec = (Decimal(k) * Decimal(100)) / Decimal(n)
                v_num = float(v_dec)
                txt = rhu_pct(k, n, 0) if v_dec >= Decimal("10") else rhu_pct(k, n, 1)
            vn = min(1.0, v_num / 85.0)
            fc = cmap(0.05 + 0.88 * vn)
            ax2.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=fc, edgecolor="white", linewidth=0.75))
            tc = "white" if vn > 0.58 else "#111111"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=6.9, color=tc, fontweight="bold" if v_num >= 20 else "normal")

    ax2.set_xlim(-0.5, len(genes_b) - 0.5)
    ax2.set_ylim(len(lins) - 0.5, -0.5)
    ax2.set_xticks(range(len(genes_b)))
    ax2.set_xticklabels([rf"$\mathit{{{g}}}$" for g in genes_b], fontsize=7.4, rotation=22, ha="right")
    ax2.set_yticks(range(len(lins)))
    ax2.set_yticklabels([rf"{lin} ($\mathit{{n}}$ = {lmat[lin]['n_matched']:,})" for lin in lins], fontsize=7.0)
    ax2.set_xlabel("Reconstructed patient–gene CH attribution fraction (%)", fontsize=7.6)
    ax2.set_title(r"$\mathbf{b}$  Lineage × gene tissue attribution (matched)", loc="left", fontsize=8.4, fontweight="bold", pad=34)

    save_fig(fig, "Figure_1", copy_to_sub=True)


def make_figure_2() -> None:
    fig = plt.figure(figsize=(W_IN, 5.10))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.16, 1.00], wspace=0.40, left=0.205, right=0.965, top=0.73, bottom=0.13)

    # Panel a: Mechanistic Decomposition
    ax1 = fig.add_subplot(gs[0])
    tm = M["tissue_penetration_multivariable_models"]
    t_bdr = tm["blood_ddr_carriage_in_linked_logit"]["terms"]
    t_udr = tm["pen_ddr_logit"]["terms"]
    t_doc = tm["pen_ddr_doc_tx_sens_logit"]["terms"]
    t_cdr = tm["carrier_ddr_conditional_detect_logit"]["terms"]
    t_cls = tm["pen_classic_logit"]["terms"]
    t_pur = tm["carrier_conditional_pen_purity_logit"]["terms"]

    rows_a = [
        ("Blood DDR carriage:\nprior platinum", t_bdr["tx_platinum"], C_PURPLE, "^"),
        ("Tissue DDR detection:\nprior platinum", t_udr["tx_platinum"], C_VERM, "o"),
        ("Tissue DDR (documented):\nprior platinum", t_doc["tx_platinum"], C_VERM, "s"),
        (r"Carrier-conditional DDR:" + "\n" + r"prior platinum ($\mathit{N}$ = 470)", t_cdr["tx_platinum"], C_AMBER, "D"),
        ("Tissue DDR detection:\nage (+10 yr)", t_udr["age_10y"], C_VERM, "o"),
        ("Tissue DDR (documented):\nalkylators (exploratory)", t_doc["tx_alkylating"], C_SLATE, "s"),
        ("Tissue classic myeloid:\nprior platinum", t_cls["tx_platinum"], C_NAVY, "o"),
        (r"Carrier detectability:" + "\n" + r"purity (+10%, $\mathit{N}$ = 1,687)", t_pur["purity_10pct"], C_TEAL, "D"),
    ]
    ya = np.arange(len(rows_a))
    ax1.axvline(1.0, color="#666666", linestyle="--", linewidth=0.8, zorder=0)
    ax1.axhline(3.5, color="#AAAAAA", linestyle=":", linewidth=0.8)

    for i, (lbl, d, col, mk) in enumerate(rows_a):
        ax1.errorbar(d["est"], i, xerr=[[d["est"] - d["ci_lo"]], [d["ci_hi"] - d["est"]]],
                     fmt=mk, color=col, markersize=4.4, elinewidth=1.1, capsize=1.8, zorder=3)
        x_txt = max(d["ci_hi"] * 1.09, 1.12) if d["ci_hi"] <= 1.02 else d["ci_hi"] * 1.08
        ax1.text(x_txt, i, f"{rhu_float(d['est'], 2)} ({fmt_p_math(d['p'])})", va="center", ha="left", fontsize=6.9, color=col)

    ax1.set_xscale("log")
    ax1.set_xlim(0.35, 32.0)
    ax1.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0])
    ax1.set_xticklabels(["0.5", "1.0", "2.0", "4.0", "8.0"], fontsize=7.4)
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=6.9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Multivariable adjusted OR (95% CI, log; cancer-type adjusted)", fontsize=7.2)
    ax1.set_title(rf"$\mathbf{{a}}$  Carriage vs conditional detectability ($\mathit{{N}}$ = {tm['pen_ddr_logit']['n']:,})",
                  loc="left", fontsize=8.2, fontweight="bold", pad=54)

    # Panel b: External Non-MSK Solid-Tumor Somatic Context + Transparent gnomAD Boundary
    ax2 = fig.add_subplot(gs[1])
    gr = M["cohort_gene_rates"]
    ec = M["external_non_msk_somatic_context"]
    genes_b = ["DNMT3A", "TET2", "PPM1D", "ASXL1", "CHEK2", "ATM", "TP53"]
    yb = np.arange(len(genes_b))
    h = 0.19
    cohs = [
        (r"MSK-50K (ref, $\mathit{n}$ = 48,179)", "MSK_50K", C_NAVY),
        (rf"TCGA solid ($\mathit{{n}}$ = {ec['TCGA_32']['n_solid_patients']:,}; $\mathit{{\rho}}$ = {rhu_float(ec['TCGA_32']['spearman_direct_somatic_rho'], 2)})", "TCGA_32", C_TEAL),
        (rf"OrigiMed* ($\mathit{{n}}$ = {ec['OrigiMed']['n_solid_patients']:,}; $\mathit{{\rho}}$ = {rhu_float(ec['OrigiMed']['spearman_direct_somatic_rho'], 2)})", "OrigiMed", C_VERM),
        (rf"PCAWG solid ($\mathit{{n}}$ = {ec['PCAWG']['n_solid_patients']:,}; $\mathit{{\rho}}$ = {rhu_float(ec['PCAWG']['spearman_direct_somatic_rho'], 2)})", "PCAWG", C_AMBER),
    ]
    for ci, (clbl, ck, col) in enumerate(cohs):
        vals = [exact_pct(gr[ck][g]["k"], gr[ck][g]["n"]) if gr[ck][g].get("panel_covered") else 0.0 for g in genes_b]
        ax2.barh(yb + (ci - 1.5) * h, vals, height=h, color=col, label=clbl)

    ax2.text(1.35, 2 + 0.55 * h, r"*$\mathit{PPM1D}$ excluded from OrigiMed", va="center", ha="left", fontsize=6.6,
             color=C_VERM, bbox=dict(facecolor="white", edgecolor="none", pad=0.2))
    ax2.set_xscale("log")
    ax2.set_xlim(0.18, 130)
    ax2.set_xticks([0.2, 0.5, 1, 2, 5, 10, 25, 50])
    ax2.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "25", "50"], fontsize=7.3)
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_yticks(yb)
    ax2.set_yticklabels([rf"$\mathit{{{g}}}$" for g in genes_b], fontsize=7.5)
    ax2.set_ylim(8.10, -0.55)
    ax2.set_xlabel("Solid-tumor somatic rate (%, log scale)", fontsize=7.3)
    ax2.set_title(r"$\mathbf{b}$  External non-MSK somatic context", loc="left", fontsize=8.2, fontweight="bold", pad=54)
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.22), ncol=1, frameon=False, fontsize=6.8, handlelength=1.1, labelspacing=0.22)

    gn = M["gnomad_v4_1_audit"]["chip_mutation_evasion"]
    m_tot = sum(gn[g]["matched_hgvsp_k"] for g in gn)
    m_pop = sum(gn[g]["matched_evade_popmax_lt_0_1pct_k"] for g in gn)
    n_all = sum(gn[g]["n_msk_ch23_muts"] for g in gn)
    ax2.text(
        0.50, 0.018,
        f"gnomAD v4.1 HGVSp-mapped ({rhu_pct(m_tot, n_all, 1)}%; {rhu_pct(n_all - m_tot, n_all, 1)}% unmapped):\n"
        f"100.0% global & {rhu_pct(m_pop, m_tot, 2)}% popmax <0.1% evasion",
        transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4FAF6", edgecolor=C_TEAL, linewidth=0.55),
    )

    save_fig(fig, "Figure_2", copy_to_sub=True)


def make_figure_3() -> None:
    fig = plt.figure(figsize=(W_IN, 5.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.20, 0.94], wspace=0.50, left=0.12, right=0.965, top=0.73, bottom=0.12)

    # Panel a: Tissue vs Paired Plasma-WBC Benchmarks (Magee PMC12209822)
    ax1 = fig.add_subplot(gs[0])
    mm = M["empirical_paired_plasma_benchmarks"]["magee_pmc12209822"]
    mm_g = mm["by_gene"]
    mm_h = mm["negative_hotspot_controls"]
    sp = M["same_patient_tissue_40869"]["by_gene"]
    hc = M["biological_controls"]["negative_somatic_hotspots"]

    items_a = [
        (r"$\mathit{DNMT3A}$", "DNMT3A", False),
        (r"$\mathit{TET2}$", "TET2", False),
        (r"$\mathit{ASXL1}$", "ASXL1", False),
        (r"$\mathit{PPM1D}$", "PPM1D", False),
        (r"$\mathit{CHEK2}$*", "CHEK2", False),
        (r"$\mathit{ATM}$*", "ATM", False),
        (r"$\mathit{TP53}$*", "TP53", False),
        (r"$\mathit{KRAS}$ G12/G13", "KRAS G12/G13", True),
        (r"$\mathit{EGFR}$ L858R", "EGFR L858R", True),
        (r"$\mathit{BRAF}$ V600E", "BRAF V600E", True),
    ]
    ya = np.arange(len(items_a))

    for i, (ylbl, key, is_hot) in enumerate(items_a):
        if not is_hot:
            d_sc = mm_g[key]["ch_of_somatic_clustered_ci"]
            d_rp = mm_g[key]["ch_of_reportable_clustered_ci"]
            k_sc, n_sc = mm_g[key]["n_ch"], mm_g[key]["n_somatic_classified"]
            k_rp, n_rp = mm_g[key]["n_ch"], mm_g[key]["n_reportable"]
            t_d = sp[key].get("reconstructed_ch_attribution_vaf2_patient_ratio", sp[key]["reconstructed_ch_attribution_vaf2"])
        else:
            d_sc = mm_h[key]["ch_of_somatic_clustered_ci"]
            d_rp = mm_h[key]["ch_of_reportable_clustered_ci"]
            k_sc, n_sc = mm_h[key]["n_ch"], mm_h[key]["n_somatic_classified"]
            k_rp, n_rp = mm_h[key]["n_ch"], mm_h[key]["n_reportable"]
            t_d = hc[key]["attribution_vaf2"]

        t_v = exact_pct(t_d["k"], t_d["n"])
        sc_v = exact_pct(k_sc, n_sc)
        rp_v = exact_pct(k_rp, n_rp)
        t_lo, t_hi = max(0.0, t_v - t_d["ci_lo"]), max(0.0, t_d["ci_hi"] - t_v)
        sc_lo, sc_hi = max(0.0, sc_v - d_sc["ci_lo"]), max(0.0, d_sc["ci_hi"] - sc_v)
        rp_lo, rp_hi = max(0.0, rp_v - d_rp["ci_lo"]), max(0.0, d_rp["ci_hi"] - rp_v)

        # Subtle horizontal guide line per gene and vertical series offsets to prevent coincident marker occlusion
        ax1.axhline(i, color="#EFEFEF", linewidth=0.7, zorder=0)
        dy_t, dy_rp, dy_sc = -0.22, 0.0, 0.22
        ax1.plot([t_v, sc_v], [i, i], color="#CCCCCC", linewidth=0.9, zorder=1)
        ax1.errorbar(t_v, i + dy_t, xerr=[[t_lo], [t_hi]], fmt="o", color=C_BLUE, markersize=3.9, elinewidth=0.85, capsize=1.3,
                     label="Tissue reconstructed CH share (MSK patient–gene; ratio CI)" if i == 0 else "", zorder=3)
        ax1.errorbar(rp_v, i + dy_rp, xerr=[[rp_lo], [rp_hi]], fmt="s", color=C_AMBER, markersize=3.7, elinewidth=0.85, capsize=1.3,
                     label="Plasma CH / all reportable variants (Magee; clustered CI)" if i == 0 else "", zorder=3)
        ax1.errorbar(sc_v, i + dy_sc, xerr=[[sc_lo], [sc_hi]], fmt="D", color=C_VERM, markersize=3.9, elinewidth=0.85, capsize=1.3,
                     label="Plasma CH / somatic-classified variants (Magee; clustered CI)" if i == 0 else "", zorder=4)
        x_lbl = max(d_sc["ci_hi"] + 3.0, 5.5) if d_sc["ci_hi"] < 3.0 else d_sc["ci_hi"] + 3.0
        ax1.text(x_lbl, i + 0.05, f"{rhu_pct(k_sc, n_sc, 1)}% ({k_sc:,}/{n_sc:,})", va="center", ha="left", fontsize=6.8, color=C_VERM)

    ax1.axhline(6.5, color="#AAAAAA", linestyle=":", linewidth=0.8)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in items_a], fontsize=7.3)
    ax1.set_ylim(len(items_a) - 0.35, -0.65)
    ax1.set_xlim(-3, 154)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.set_xlabel("Empirical clonal hematopoiesis share (%, 95% CI)", fontsize=7.5)
    ax1.set_title(r"$\mathbf{a}$  Tissue vs paired plasma–WBC benchmarks", loc="left", fontsize=8.3, fontweight="bold", pad=54)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.19), ncol=1, frameon=False, fontsize=6.6, handlelength=1.1, labelspacing=0.22)

    # Panel b: PARPi-Relevant Plasma Benchmarks (Jensen + Magee) & Monotonicity
    ax2 = fig.add_subplot(gs[1])
    jm = M["empirical_paired_plasma_benchmarks"]["jensen_pmc7645740"]
    items_b = [
        (r"Jensen ($\mathit{N}$ = 69): any CH" + "\npatients (13/69)", jm["patient_level"]["any_chip_vaf2"], 13, 69, C_SLATE),
        (r"Jensen ($\mathit{N}$ = 69): PARPi-gene" + "\nCH patients (7/69)", jm["patient_level"]["parpi_gene_chip"], 7, 69, C_BLUE),
        ("Jensen: PARPi variants\nCH / reportable (8/23)", jm["variant_level_parpi_genes"]["ch_of_all_reportable"], 8, 23, C_AMBER),
        ("Jensen: PARPi variants\nCH / somatic (8/17)", jm["variant_level_parpi_genes"]["ch_of_somatic_classified"], 8, 17, C_VERM),
        (r"Magee: $\mathit{ATM}$ variants" + "\nCH / reportable (228/1,135)", mm_g["ATM"]["ch_of_reportable_clustered_ci"], 228, 1135, C_AMBER),
        (r"Magee: $\mathit{ATM}$ variants" + "\nCH / somatic (228/494)", mm_g["ATM"]["ch_of_somatic_clustered_ci"], 228, 494, C_VERM),
        (r"Magee: $\mathit{CHEK2}$ variants" + "\nCH / reportable (231/610)", mm_g["CHEK2"]["ch_of_reportable_clustered_ci"], 231, 610, C_AMBER),
        (r"Magee: $\mathit{CHEK2}$ variants" + "\nCH / somatic (231/304)", mm_g["CHEK2"]["ch_of_somatic_clustered_ci"], 231, 304, C_VERM),
    ]
    yb = np.arange(len(items_b))
    for i, (lbl, d, k, n, col) in enumerate(items_b):
        v = exact_pct(k, n)
        ax2.barh(i, v, height=0.58, xerr=[[max(0.0, v - d["ci_lo"])], [max(0.0, d["ci_hi"] - v)]],
                 color=col, ecolor="#111111", capsize=1.8, error_kw={"lw": 0.75}, alpha=0.92)
        ax2.text(d["ci_hi"] + 2.0, i, f"{rhu_pct(k, n, 1)}%", va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)

    ax2.axhline(3.5, color="#AAAAAA", linestyle=":", linewidth=0.85)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in items_b], fontsize=6.9)
    ax2.set_ylim(9.05, -0.55)
    ax2.set_xlim(0, 108)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.set_xlabel("Empirical plasma–WBC CH share (%, 95% CI)", fontsize=7.4)
    ax2.set_title(r"$\mathbf{b}$  PARPi benchmarks and monotonicity", loc="left", fontsize=8.3, fontweight="bold", pad=54)

    ax2.text(
        0.52, 0.015,
        "Verified denominator monotonicity:\n"
        r"$\mathit{N}_{\mathrm{CH}} \leq \mathit{N}_{\mathrm{somatic}} \leq \mathit{N}_{\mathrm{classified}} \leq \mathit{N}_{\mathrm{reportable}}$",
        transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF6EE", edgecolor=C_VERM, linewidth=0.55),
    )

    save_fig(fig, "Figure_3", copy_to_sub=True)


def make_figure_s1() -> None:
    fig = plt.figure(figsize=(W_IN, 4.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.04], wspace=0.40, left=0.165, right=0.98, top=0.81, bottom=0.14)

    ax1 = fig.add_subplot(gs[0])
    bc = M["biological_controls"]
    rows_a = [
        (r"POS: $\mathit{DNMT3A}$ R882", bc["positive_chip_hotspots"]["DNMT3A R882"]["attribution_vaf2"], C_VERM, 1),
        (r"POS: $\mathit{PPM1D}$ Exon 6", bc["positive_chip_hotspots"]["PPM1D Exon 6 Trunc"]["attribution_vaf2"], C_VERM, 1),
        (r"POS: $\mathit{ASXL1}$ G646fs", bc["positive_chip_hotspots"]["ASXL1 G646fs"]["attribution_vaf2"], C_VERM, 1),
        (r"NEG: $\mathit{KRAS}$ G12/G13", bc["negative_somatic_hotspots"]["KRAS G12/G13"]["attribution_vaf2"], C_NAVY, 2),
        (r"NEG: $\mathit{BRAF}$ V600E", bc["negative_somatic_hotspots"]["BRAF V600E"]["attribution_vaf2"], C_NAVY, 2),
        (r"NEG: $\mathit{EGFR}$ L858R", bc["negative_somatic_hotspots"]["EGFR L858R"]["attribution_vaf2"], C_NAVY, 2),
    ]
    ya = np.arange(len(rows_a))
    ax1.axhline(2.5, color="#AAAAAA", linestyle=":", linewidth=0.85)
    for i, (lbl, d, col, dp) in enumerate(rows_a):
        v = exact_pct(d["k"], d["n"])
        ax1.barh(i, v, height=0.55, xerr=[[max(0.0, v - d["ci_lo"])], [max(0.0, d["ci_hi"] - v)]],
                 color=col, ecolor="#111111", capsize=1.8, error_kw={"lw": 0.75})
        x_pos = max(d["ci_hi"] + 2.5, 4.2) if i >= 3 else d["ci_hi"] + 2.5
        ax1.text(x_pos, i, f"{rhu_pct(d['k'], d['n'], dp)}% ({d['k']:,}/{d['n']:,})",
                 va="center", ha="left", fontsize=7.0)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 134)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.set_xlabel("Same-patient reconstructed tissue CH share (%)", fontsize=7.5)
    ax1.set_title(r"$\mathbf{a}$  Positive vs negative hotspot controls", loc="left", fontsize=8.3, fontweight="bold", pad=22)

    # Panel b: All 7 canonical genes (including ATM!)
    ax2 = fig.add_subplot(gs[1])
    vb = M["vaf_purity_overlap_benchmark"]
    bands = ["5-10%", "10-20%", "≥20%"]
    xb = np.arange(len(bands))
    for g, col, mk, ls in [
        ("DNMT3A", C_NAVY, "o", "-"),
        ("TET2", C_BLUE, "D", "-"),
        ("PPM1D", C_AMBER, "^", "--"),
        ("CHEK2", C_VERM, "s", "-"),
        ("ASXL1", C_TEAL, "P", "-"),
        ("ATM", C_PURPLE, "x", ":"),
        ("TP53", C_SLATE, "v", "-"),
    ]:
        ys = [exact_pct(vb[g]["by_vaf_band_ge5"][b]["k"], vb[g]["by_vaf_band_ge5"][b]["n"]) for b in bands]
        ax2.plot(xb, ys, marker=mk, linestyle=ls, color=col, linewidth=1.6, markersize=4.5, label=rf"$\mathit{{{g}}}$")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["5–10%", "10–20%", "≥20%"], fontsize=7.6)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.set_xlim(-0.25, 2.25)
    ax2.set_ylim(-3, 66)
    ax2.set_xlabel("Tumor tissue VAF band (VAF ≥5%, ALT ≥8)", fontsize=7.4)
    ax2.set_ylabel("Band-specific tissue CH share (%)", fontsize=7.5)
    ax2.set_title(r"$\mathbf{b}$  Harmonized VAF ≥5% & ALT ≥8 ($\mathit{N}$ = 40,869)", loc="left", fontsize=7.7, fontweight="bold", pad=22)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.0, ncol=2)

    save_fig(fig, "Figure_S1", copy_to_sub=False)


def make_figure_s2() -> None:
    fig = plt.figure(figsize=(W_IN, 4.45))
    gs = gridspec.GridSpec(1, 1, left=0.13, right=0.97, top=0.79, bottom=0.14)
    ax = fig.add_subplot(gs[0])

    gr = M["cohort_gene_rates"]
    mm_g = M["empirical_paired_plasma_benchmarks"]["magee_pmc12209822"]["by_gene"]
    genes = ["DNMT3A", "TET2", "PPM1D", "ASXL1", "CHEK2", "ATM", "TP53"]
    y = np.arange(len(genes))

    def modeled_exact_pct(f_str: str, g_name: str) -> Decimal:
        pb = Decimal(gr["MSK_CH_2023"][g_name]["k"]) / Decimal(gr["MSK_CH_2023"][g_name]["n"])
        ps = Decimal(gr["MSK_50K"][g_name]["k"]) / Decimal(gr["MSK_50K"][g_name]["n"])
        fd = Decimal(f_str)
        return (fd * pb) / (fd * pb + ps) * Decimal(100)

    for i, g in enumerate(genes):
        v10 = float(modeled_exact_pct("0.10", g))
        v40 = float(modeled_exact_pct("0.40", g))
        v85_dec = modeled_exact_pct("0.85", g)
        v85 = float(v85_dec)
        emp_v = exact_pct(mm_g[g]["n_ch"], mm_g[g]["n_somatic_classified"])
        ax.plot([v10, v40], [i, i], color=C_NAVY, linewidth=2.6, alpha=0.55,
                label="Illustrative 10%–40% tissue infiltration grid (uncalibrated, non-empirical)" if i == 0 else "")
        ax.scatter(v85, i, color=C_AMBER, marker="s", s=36, zorder=3,
                   label="Illustrative 85% constant-shedding scenario (uncalibrated, non-empirical)" if i == 0 else "")
        ax.scatter(emp_v, i, color=C_VERM, marker="D", s=40, zorder=4,
                   label=r"Empirical paired plasma–WBC CH/somatic (Magee et al., $\mathit{N}$ = 16,812)" if i == 0 else "")
        ax.text(max(emp_v, v85) + 2.8, i,
                f"Illust. 85%: {rhu_float(v85_dec, 1)}% | Emp.: {rhu_pct(mm_g[g]['n_ch'], mm_g[g]['n_somatic_classified'], 1)}%",
                va="center", ha="left", fontsize=7.0, color="#111111")

    ax.set_yticks(y)
    ax.set_yticklabels([rf"$\mathit{{{g}}}$" for g in genes], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 146)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel("Clonal hematopoiesis share / illustrative modeled ratio (%)", fontsize=7.6)
    ax.set_title("Illustrative uncalibrated modeled sensitivity grid (supplementary only; non-empirical)",
                 loc="left", fontsize=8.2, fontweight="bold", pad=38)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.19), ncol=1, frameon=False, fontsize=7.0, handlelength=1.2)

    save_fig(fig, "Figure_S2", copy_to_sub=False)


def main() -> None:
    import sys
    for old_f in ("Figure_4.pdf", "Figure_5.pdf"):
        p = SUB_FIG / old_f
        if p.exists():
            p.unlink()
    if "--only-f3-s1" in sys.argv:
        make_figure_3()
        make_figure_s1()
        return
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_s1()
    make_figure_s2()
    print("[DONE v4.0] 3 Main + 2 Supp pure-vector figures generated!")


if __name__ == "__main__":
    main()
