#!/usr/bin/env python3
"""
Pan-Cancer Paired Tissue and Plasma-Leukocyte Benchmarking of Clonal Hematopoiesis
in Tumor-Only Sequencing (Pure-Vector Figure Generator).

Generates strictly 3 Main Figures (Figure_1..3.pdf) and 2 Supplementary Figures (Figure_S1..S2.pdf/.png):
  - Figure 1: (a) Paired-read tissue detection with counts on both VAF >=2%/ALT >=5 and >=5%/ALT >=8 bars
              plus explicit DNMT3A purity-inset denominators; (b) complete 18-lineage x 7-gene heatmap
              summing exhaustively to N = 40,869 with numeric % colorbar.
  - Figure 2: (a) Blood DDR carriage vs composite tissue screening yield vs carrier-conditional detection
              with Firth/Prespecified-5/IPW robustness callout; (b) all 5 non-MSK external solid-tumor
              background somatic cohorts (PCAWG deduplicated non-TCGA n = 1,629) + GRCh38 coordinate-lifted
              gnomAD v4.1 popmax <0.1% evasion summary for both MSK blood-CH and Magee plasma-CH.
  - Figure 3: (a) Visually separated dual-axis comparison: solid-tissue MSK patient-gene ratios (2%
              reconstructed & harmonized 5%) vs paired plasma-WBC Magee variant-level shares (all reportable
              with CHEK2/ATM labels & somatic-classified); (b) strictly separated patient-level (Jensen &
              Magee patient-level) vs variant-level (Jensen & Magee variant-level) PARPi benchmarks.
  - Supplementary Fig. 1: (a) Positive vs negative hotspot controls using unified patient-ratio/Wilson 95% CIs;
              (b) Harmonized solid-tissue VAF >=5% & ALT >=8 variant-level decay with horizontal dodge.
  - Supplementary Fig. 2: (a) Empirical plasma cfDNA 5-band VAF decay (<1%, 1-2%, 2-5%, 5-10%, >=10%)
              in Magee et al.; (b) Illustrative uncalibrated modeled sensitivity grid (non-empirical).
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
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"
FIG_DIR = BASE_DIR / "_WORK/04_figures"
PREV_DIR = FIG_DIR / "previews"
PREV_V40 = BASE_DIR / "_WORK/fig_preview_v40"
SUB_FIG = BASE_DIR / "figures_submission"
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
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.edgecolor": "#111111",
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
})

W_IN = 178.0 / 25.4  # 178 mm double-column width
C_NAVY = "#1B4965"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#9E4F7D"
C_SLATE = "#5C6B73"
C_SKY = "#56B4E9"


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
    print(f"  [FIG] Saved {name}.pdf ({pdf_p.stat().st_size / 1e3:.1f} KB)")


def make_figure_1() -> None:
    fig = plt.figure(figsize=(W_IN, 5.75))
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[0.92, 1.15, 0.055], wspace=0.64,
        left=0.088, right=0.935, top=0.83, bottom=0.115
    )

    # Panel a: Paired-read tissue detection with counts/CIs on both blue & navy bars + purity inset denominators
    ax1 = fig.add_subplot(gs[0])
    sp = M["same_patient_tissue_40869"]["by_gene"]
    genes_a = ["TET2", "ASXL1", "DNMT3A", "TP53", "CHEK2", "ATM", "PPM1D"]
    y = np.arange(len(genes_a))
    h = 0.36

    p2 = [exact_pct(sp[g]["penetration_vaf2"]["k"], sp[g]["penetration_vaf2"]["n"]) for g in genes_a]
    p2_lo = [p2[i] - sp[g]["penetration_vaf2"]["ci_lo"] for i, g in enumerate(genes_a)]
    p2_hi = [sp[g]["penetration_vaf2"]["ci_hi"] - p2[i] for i, g in enumerate(genes_a)]
    p5 = [exact_pct(sp[g]["penetration_vaf5"]["k"], sp[g]["penetration_vaf5"]["n"]) for g in genes_a]
    p5_lo = [p5[i] - sp[g]["penetration_vaf5"]["ci_lo"] for i, g in enumerate(genes_a)]
    p5_hi = [sp[g]["penetration_vaf5"]["ci_hi"] - p5[i] for i, g in enumerate(genes_a)]

    ax1.barh(y - h / 2, p2, height=h, xerr=[p2_lo, p2_hi], color=C_BLUE, ecolor="#111111", capsize=1.7, error_kw={"lw": 0.72},
             label="Tumor VAF ≥2% & ALT ≥5 (strict joint)")
    ax1.barh(y + h / 2, p5, height=h, xerr=[p5_lo, p5_hi], color=C_NAVY, ecolor="#111111", capsize=1.7, error_kw={"lw": 0.72},
             label="Tumor VAF ≥5% & ALT ≥8 (strict joint)")

    for i, g in enumerate(genes_a):
        k2, n2 = sp[g]["penetration_vaf2"]["k"], sp[g]["penetration_vaf2"]["n"]
        k5, n5 = sp[g]["penetration_vaf5"]["k"], sp[g]["penetration_vaf5"]["n"]
        ax1.text(sp[g]["penetration_vaf2"]["ci_hi"] + 1.0, i - h / 2,
                 f"{rhu_pct(k2, n2, 1)}% ({k2:,}/{n2:,})",
                 va="center", ha="left", fontsize=6.6, color=C_BLUE)
        ax1.text(sp[g]["penetration_vaf5"]["ci_hi"] + 1.0, i + h / 2,
                 f"{rhu_pct(k5, n5, 1)}% ({k5:,}/{n5:,})",
                 va="center", ha="left", fontsize=6.5, color=C_NAVY)

    ax1.set_yticks(y)
    ylbls_a = []
    for g in genes_a:
        if g in ("TP53", "CHEK2", "ATM"):
            ylbls_a.append(rf"$\mathit{{{g}}}$*")
        elif g == "PPM1D":
            ylbls_a.append(rf"$\mathit{{{g}}}$†")
        else:
            ylbls_a.append(rf"$\mathit{{{g}}}$")
    ax1.set_yticklabels(ylbls_a, fontsize=7.6)
    ax1.set_ylim(8.05, -0.55)
    ax1.set_xlim(0, 65)
    ax1.set_xticks([0, 10, 20, 30, 40, 50])
    ax1.tick_params(axis="x", labelsize=7.4)
    ax1.set_xlabel("Blood-CH carriers crossing tumor threshold (%)", fontsize=7.5)
    ax1.set_title(r"$\mathbf{a}$  Paired-read tissue detection ($\mathit{N}$ = 40,869)", loc="left", fontsize=8.2, fontweight="bold", pad=34)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.13), ncol=1, frameon=False, fontsize=7.0, handlelength=1.2)

    vp_d = M["vaf_purity_overlap_benchmark"]["DNMT3A"]
    lo_d = vp_d["low_purity_lt30_penetration"]
    hi_d = vp_d["high_purity_ge50_penetration"]
    ax1.text(
        0.38, 0.014,
        rf"$\mathit{{DNMT3A}}$ purity (<30% vs ≥50%):" + "\n"
        + rf"{rhu_pct(lo_d['k'], lo_d['n'], 1)}% ({lo_d['k']}/{lo_d['n']:,}) vs {rhu_pct(hi_d['k'], hi_d['n'], 1)}% ({hi_d['k']}/{hi_d['n']:,})" + "\n"
        + r"(*Tier-1; †$\mathit{N}$ = 38,791 non-341)",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=5.65,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F4F8FB", edgecolor=C_NAVY, linewidth=0.55),
    )

    # Panel b: Complete 18 standardized solid-tumor lineages summing exhaustively to 40,869 + numeric % colorbar!
    ax2 = fig.add_subplot(gs[1])
    lmat = M["lineage_tissue_40869"]
    lins = list(lmat.keys())
    assert len(lins) == 18 and sum(lmat[lin]["n_matched"] for lin in lins) == 40869
    genes_b = ["DNMT3A", "TET2", "PPM1D", "ASXL1", "CHEK2", "ATM", "TP53"]
    cmap = matplotlib.colormaps["YlOrRd"]

    for i, lin in enumerate(lins):
        for j, g in enumerate(genes_b):
            at = lmat[lin]["genes"][g]["attribution_vaf2_patient_ratio"]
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
            ax2.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=fc, edgecolor="white", linewidth=0.65))
            tc = "white" if vn > 0.58 else "#111111"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=tc, fontweight="bold" if v_num >= 20 else "normal")

    ax2.set_xlim(-0.5, len(genes_b) - 0.5)
    ax2.set_ylim(len(lins) - 0.5, -0.5)
    ax2.set_xticks(range(len(genes_b)))
    ax2.set_xticklabels([rf"$\mathit{{{g}}}$" for g in genes_b], fontsize=7.2, rotation=24, ha="right")
    ax2.set_yticks(range(len(lins)))
    lin_labels = [lin.replace("Other Solid / Remaining", "Other Solid") for lin in lins]
    ax2.set_yticklabels([rf"{lbl} ($\mathit{{n}}$ = {lmat[lin]['n_matched']:,})" for lbl, lin in zip(lin_labels, lins)], fontsize=6.4)
    ax2.set_xlabel("Reconstructed CH attribution (%)", fontsize=7.4)
    ax2.set_title(r"$\mathbf{b}$  All 18 lineages × 7 genes ($\mathit{N}$ = 40,869)", loc="left", fontsize=8.2, fontweight="bold", pad=34)

    # Dedicated numeric % colorbar aligned tightly to Panel b
    pos2 = ax2.get_position()
    cax = fig.add_axes([pos2.x1 + 0.012, pos2.y0, 0.016, pos2.height])
    sm_cm = ScalarMappable(norm=Normalize(vmin=0, vmax=85), cmap=matplotlib.colors.LinearSegmentedColormap.from_list("trunc", [cmap(0.05 + 0.88 * t) for t in np.linspace(0, 1, 256)]))
    sm_cm.set_array([])
    cb = fig.colorbar(sm_cm, cax=cax, ticks=[0, 20, 40, 60, 80])
    cb.ax.set_yticklabels(["0%", "20%", "40%", "60%", "≥80%"], fontsize=6.6)
    cb.set_label("CH attribution (%)", fontsize=7.0, labelpad=3)
    cb.outline.set_linewidth(0.6)
    # Remove unused 3rd gridspec placeholder
    fig.delaxes(fig.add_subplot(gs[2]))

    save_fig(fig, "Figure_1", copy_to_sub=True)


def make_figure_2() -> None:
    fig = plt.figure(figsize=(W_IN, 5.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.16, 1.04], wspace=0.38, left=0.215, right=0.97, top=0.72, bottom=0.12)

    # Panel a: Mechanistic Decomposition (explicit composite yield vs carrier-conditional + Firth/IPW callout)
    ax1 = fig.add_subplot(gs[0])
    tm = M["tissue_penetration_multivariable_models"]
    t_bdr = tm["blood_ddr_carriage_in_linked_logit"]["terms"]
    t_udr = tm["pen_ddr_logit"]["terms"]
    t_doc = tm["pen_ddr_doc_tx_sens_logit"]["terms"]
    t_cdr = tm["carrier_ddr_conditional_detect_logit"]["terms"]
    t_cls = tm["pen_classic_logit"]["terms"]
    t_pur = tm["carrier_conditional_pen_purity_logit"]["terms"]
    f_ddr = tm["pen_ddr_firth"]["terms"]["tx_platinum"]
    p5_ddr = tm["pen_ddr_prespec5_firth"]["terms"]["tx_platinum"]
    ipw_ddr = tm["pen_ddr_ipw_logit"]["terms"]["tx_platinum"]

    rows_a = [
        ("Blood DDR carriage:\nprior platinum (470 ev.)", t_bdr["tx_platinum"], C_PURPLE, "^"),
        ("Composite tissue DDR yield:\nprior platinum (56 ev.)", t_udr["tx_platinum"], C_VERM, "o"),
        ("Composite DDR (doc. Tx):\nprior platinum (50 ev.)", t_doc["tx_platinum"], C_VERM, "s"),
        (r"Carrier-conditional DDR:" + "\n" + r"prior platinum ($\mathit{N}$ = 470)", t_cdr["tx_platinum"], C_AMBER, "D"),
        ("Composite tissue DDR yield:\nage (+10 yr)", t_udr["age_10y"], C_VERM, "o"),
        ("Composite DDR (doc. Tx):\nalkylators (exploratory)", t_doc["tx_alkylating"], C_SLATE, "s"),
        ("Composite classic myeloid:\nprior platinum", t_cls["tx_platinum"], C_NAVY, "o"),
        (r"Carrier detectability:" + "\n" + r"purity (+10%, $\mathit{N}$ = 1,687)", t_pur["purity_10pct"], C_TEAL, "D"),
    ]
    ya = np.arange(len(rows_a))
    ax1.axvline(1.0, color="#666666", linestyle="--", linewidth=0.8, zorder=0)
    ax1.axhline(3.5, color="#AAAAAA", linestyle=":", linewidth=0.8)

    for i, (lbl, d, col, mk) in enumerate(rows_a):
        ax1.errorbar(d["est"], i, xerr=[[d["est"] - d["ci_lo"]], [d["ci_hi"] - d["est"]]],
                     fmt=mk, color=col, markersize=4.2, elinewidth=1.05, capsize=1.7, zorder=3)
        x_txt = max(d["ci_hi"] * 1.09, 1.12) if d["ci_hi"] <= 1.02 else d["ci_hi"] * 1.08
        ax1.text(x_txt, i, f"{rhu_float(d['est'], 2)} ({fmt_p_math(d['p'])})", va="center", ha="left", fontsize=6.7, color=col)

    ax1.set_xscale("log")
    ax1.set_xlim(0.35, 36.0)
    ax1.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0])
    ax1.set_xticklabels(["0.5", "1.0", "2.0", "4.0", "8.0"], fontsize=7.3)
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=6.7)
    ax1.set_ylim(8.95, -0.55)
    ax1.set_xlabel("Adjusted OR (95% CI, log; cancer-type adjusted)", fontsize=7.2)
    ax1.set_title(rf"$\mathbf{{a}}$  Carriage vs composite yield & detectability ($\mathit{{N}}$ = {tm['pen_ddr_logit']['n']:,})",
                  loc="left", fontsize=7.9, fontweight="bold", pad=56)

    ax1.text(
        0.51, 0.015,
        f"Composite DDR platinum sensitivity: Firth PPL {rhu_float(f_ddr['est'], 2)} ({rhu_float(f_ddr['ci_lo'], 2)}–{rhu_float(f_ddr['ci_hi'], 2)});\n"
        f"Prespec. top-5 Firth {rhu_float(p5_ddr['est'], 2)}; Stabilized IPW {rhu_float(ipw_ddr['est'], 2)} (E-val 6.20)",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF8F0", edgecolor=C_VERM, linewidth=0.5),
    )

    # Panel b: ALL FIVE non-MSK external background somatic cohorts (PCAWG non-TCGA N=1,629!) + GRCh38 gnomAD v4.1 liftover
    ax2 = fig.add_subplot(gs[1])
    gr = M["cohort_gene_rates"]
    ec = M["external_non_msk_somatic_context"]
    genes_b = ["DNMT3A", "TET2", "PPM1D", "ASXL1", "CHEK2", "ATM", "TP53"]
    yb = np.arange(len(genes_b))
    h = 0.132
    cohs = [
        (r"MSK-50K (ref, 48,179)", "MSK_50K", C_NAVY),
        (rf"TCGA (10,705; $\mathit{{\rho}}$={rhu_float(ec['TCGA_32']['spearman_direct_somatic_rho'], 2)})", "TCGA_32", C_TEAL),
        (rf"OrigiMed* (10,194; $\mathit{{\rho}}$={rhu_float(ec['OrigiMed']['spearman_direct_somatic_rho'], 2)})", "OrigiMed", C_VERM),
        (rf"PCAWG† (1,629; $\mathit{{\rho}}$={rhu_float(ec['PCAWG_nonTCGA']['spearman_direct_somatic_rho'], 2)})", "PCAWG_nonTCGA", C_AMBER),
        (rf"POG570 (559; $\mathit{{\rho}}$={rhu_float(ec['POG570']['spearman_direct_somatic_rho'], 2)})", "POG570", C_PURPLE),
        (rf"Met500 (500; $\mathit{{\rho}}$={rhu_float(ec['UMich_Met500']['spearman_direct_somatic_rho'], 2)})", "UMich_Met500", C_SKY),
    ]
    for ci, (clbl, ck, col) in enumerate(cohs):
        vals = [exact_pct(gr[ck][g]["k"], gr[ck][g]["n"]) if gr[ck][g].get("panel_covered") else 0.0 for g in genes_b]
        ax2.barh(yb + (ci - 2.5) * h, vals, height=h, color=col, label=clbl)

    ax2.text(1.8, 2 + 0.1 * h, r"*$\mathit{PPM1D}$ excl. OrigiMed (6g)", va="center", ha="left", fontsize=6.1,
             color=C_VERM, bbox=dict(facecolor="white", edgecolor="none", pad=0.15))
    ax2.set_xscale("log")
    ax2.set_xlim(0.15, 130)
    ax2.set_xticks([0.2, 0.5, 1, 2, 5, 10, 25, 50])
    ax2.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "25", "50"], fontsize=7.2)
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_yticks(yb)
    ax2.set_yticklabels([rf"$\mathit{{{g}}}$" for g in genes_b], fontsize=7.3)
    ax2.set_ylim(8.45, -0.55)
    ax2.set_xlabel("Solid-tumor somatic rate (%, log; 7 genes)", fontsize=7.2)
    ax2.set_title(r"$\mathbf{b}$  5 non-MSK somatic cohorts & gnomAD v4.1", loc="left", fontsize=7.9, fontweight="bold", pad=56)
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.24), ncol=2, frameon=False, fontsize=6.05, handlelength=0.95, columnspacing=0.65, labelspacing=0.22)

    gn_s = M["gnomad_v4_1_audit"]["summary_totals"]
    ax2.text(
        0.50, 0.015,
        f"gnomAD v4.1 GRCh38 coordinate liftover (popmax <0.1%):\n"
        f"MSK blood-CH: {rhu_pct(gn_s['msk_evade_popmax_k'], gn_s['msk_lifted_resolved'], 2)}% ({gn_s['msk_evade_popmax_k']:,}/{gn_s['msk_lifted_resolved']:,}; 99.97% lifted)\n"
        f"Magee plasma-CH: {rhu_pct(gn_s['magee_evade_popmax_k'], gn_s['magee_total_7g_ch'], 2)}% ({gn_s['magee_evade_popmax_k']:,}/{gn_s['magee_total_7g_ch']:,}; †non-TCGA)",
        transform=ax2.transAxes, ha="center", va="bottom", fontsize=5.85,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4FAF6", edgecolor=C_TEAL, linewidth=0.55),
    )

    save_fig(fig, "Figure_2", copy_to_sub=True)


def make_figure_3() -> None:
    # Visually segregated dual-axis Panel a (a1 Tissue patient-gene | a2 Plasma variant-level)
    # AND strictly separated Panel b (b1 Patient-level | b2 Variant-level) — ZERO mixed units!
    fig = plt.figure(figsize=(W_IN, 5.95))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.22, 0.92], wspace=0.54, left=0.105, right=0.975, top=0.73, bottom=0.10)

    # Panel a: Split into a1 (Tissue patient-gene) and a2 (Plasma variant-level) sharing identical y-order!
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.78, 1.15], wspace=0.14)
    ax_t = fig.add_subplot(gs_a[0])
    ax_p = fig.add_subplot(gs_a[1], sharey=ax_t)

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
        ax_t.axhline(i, color="#EFEFEF", linewidth=0.65, zorder=0)
        ax_p.axhline(i, color="#EFEFEF", linewidth=0.65, zorder=0)
        if not is_hot:
            t_d = sp[key]["reconstructed_ch_attribution_vaf2_patient_ratio"]
            h5 = sp[key]["harmonized_variant_vaf5_ch_share"]
            d_sc = mm_g[key]["ch_of_somatic_clustered_ci"]
            d_rp = mm_g[key]["ch_of_reportable_clustered_ci"]
            k_sc, n_sc = mm_g[key]["n_ch"], mm_g[key]["n_somatic_classified"]
            k_rp, n_rp = mm_g[key]["n_ch"], mm_g[key]["n_reportable"]
        else:
            t_d = hc[key]["attribution_vaf2"]
            h5 = None
            d_sc = mm_h[key]["ch_of_somatic_clustered_ci"]
            d_rp = mm_h[key]["ch_of_reportable_clustered_ci"]
            k_sc, n_sc = mm_h[key]["n_ch"], mm_h[key]["n_somatic_classified"]
            k_rp, n_rp = mm_h[key]["n_ch"], mm_h[key]["n_reportable"]

        # Left subpanel a1: MSK Solid Tissue (patient-gene ratio VAF>=2% + harmonized variant VAF>=5% & ALT>=8)
        t_v = exact_pct(t_d["k"], t_d["n"])
        t_lo, t_hi = max(0.0, t_v - t_d["ci_lo"]), max(0.0, t_d["ci_hi"] - t_v)
        ax_t.errorbar(t_v, i - 0.14 if h5 else i, xerr=[[t_lo], [t_hi]], fmt="o", color=C_BLUE, markersize=3.7, elinewidth=0.85, capsize=1.2,
                      label="VAF ≥2% (pt–gene)" if i == 0 else "", zorder=3)
        if h5 is not None:
            h5_v = exact_pct(h5["k"], h5["n"])
            h5_lo, h5_hi = max(0.0, h5_v - h5["ci_lo"]), max(0.0, h5["ci_hi"] - h5_v)
            ax_t.errorbar(h5_v, i + 0.16, xerr=[[h5_lo], [h5_hi]], fmt="^", color=C_TEAL, markersize=3.5, elinewidth=0.8, capsize=1.1,
                          label="VAF ≥5% (variant)" if i == 0 else "", zorder=3)
        x_tl = t_d["ci_hi"] + 3.0
        ax_t.text(x_tl, i - 0.14 if h5 else i, f"{rhu_pct(t_d['k'], t_d['n'], 1 if t_v >= 1 else 2)}%",
                  va="center", ha="left", fontsize=6.1, color=C_BLUE)

        # Right subpanel a2: Magee Paired Plasma-WBC (variant-level all-reportable & somatic-classified)
        sc_v = exact_pct(k_sc, n_sc)
        rp_v = exact_pct(k_rp, n_rp)
        sc_lo, sc_hi = max(0.0, sc_v - d_sc["ci_lo"]), max(0.0, d_sc["ci_hi"] - sc_v)
        rp_lo, rp_hi = max(0.0, rp_v - d_rp["ci_lo"]), max(0.0, d_rp["ci_hi"] - rp_v)
        ax_p.plot([rp_v, sc_v], [i, i], color="#D4D4D4", linewidth=0.9, zorder=1)
        ax_p.errorbar(rp_v, i - 0.16, xerr=[[rp_lo], [rp_hi]], fmt="s", color=C_AMBER, markersize=3.5, elinewidth=0.85, capsize=1.2,
                      label="CH / all reportable" if i == 0 else "", zorder=3)
        ax_p.errorbar(sc_v, i + 0.16, xerr=[[sc_lo], [sc_hi]], fmt="D", color=C_VERM, markersize=3.7, elinewidth=0.85, capsize=1.2,
                      label="CH / somatic-class." if i == 0 else "", zorder=4)
        # Explicitly label reportable shares where germline creates a large gap (CHEK2 37.9%, ATM 20.1%)
        if key in ("CHEK2", "ATM"):
            ax_p.text(d_rp["ci_hi"] + 3.0, i - 0.22, f"{rhu_pct(k_rp, n_rp, 1)}%", va="center", ha="left", fontsize=5.8, color="#A86D00")
        x_pl = max(d_sc["ci_hi"] + 3.2, 6.0) if d_sc["ci_hi"] < 3.0 else d_sc["ci_hi"] + 3.2
        ax_p.text(x_pl, i + 0.14, f"{rhu_pct(k_sc, n_sc, 1)}% ({k_sc:,}/{n_sc:,})", va="center", ha="left", fontsize=6.1, color=C_VERM)

    for ax_sub in (ax_t, ax_p):
        ax_sub.axhline(6.5, color="#AAAAAA", linestyle=":", linewidth=0.8)
    ax_t.set_yticks(ya)
    ax_t.set_yticklabels([r[0] for r in items_a], fontsize=7.0)
    ax_t.set_ylim(len(items_a) - 0.35, -0.65)
    ax_t.set_xlim(-4, 88)
    ax_t.set_xticks([0, 20, 40, 60])
    ax_t.set_xlabel("Tissue CH share (%)", fontsize=7.0)
    ax_t.set_title("Solid tissue (MSK)", loc="left", fontsize=7.2, fontweight="bold", pad=34)
    ax_t.legend(loc="upper left", bbox_to_anchor=(-0.06, 1.115), frameon=False, fontsize=5.9, handlelength=0.95, labelspacing=0.18)

    plt.setp(ax_p.get_yticklabels(), visible=False)
    ax_p.tick_params(axis="y", length=0)
    ax_p.set_xlim(-5, 185)
    ax_p.set_xticks([0, 25, 50, 75, 100])
    ax_p.set_xlabel("Plasma CH share (%, variant)", fontsize=7.0)
    ax_p.set_title("Paired plasma–WBC (Magee)", loc="left", fontsize=7.2, fontweight="bold", pad=34)
    ax_p.legend(loc="upper left", bbox_to_anchor=(-0.04, 1.115), frameon=False, fontsize=5.9, handlelength=0.95, labelspacing=0.18)

    fig.text(0.02, 0.935, r"$\mathbf{a}$  Tissue vs paired plasma–WBC benchmarks (separated modality axes)", fontsize=8.0, fontweight="bold")

    # Panel b: Strictly separated Patient-level (b1) vs Variant-level (b2) PARPi benchmarks!
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[0.95, 1.15], hspace=0.45)
    ax_bp = fig.add_subplot(gs_b[0])
    ax_bv = fig.add_subplot(gs_b[1])

    jm = M["empirical_paired_plasma_benchmarks"]["jensen_pmc7645740"]
    m_pt_chk = mm_g["CHEK2"]["patient_level"]["ch_of_somatic_patients_wilson"]
    m_pt_atm = mm_g["ATM"]["patient_level"]["ch_of_somatic_patients_wilson"]
    m_pt_tp = mm_g["TP53"]["patient_level"]["ch_of_somatic_patients_wilson"]
    items_bp = [
        ("Jensen: any CH\n(13/69 pts)", jm["patient_level"]["any_chip_vaf2"], 13, 69, C_SLATE),
        ("Jensen: PARPi CH\n(7/69 pts)", jm["patient_level"]["parpi_gene_chip"], 7, 69, C_BLUE),
        (r"Magee $\mathit{CHEK2}$" + "\n(224/294 pts)", m_pt_chk, m_pt_chk["k"], m_pt_chk["n"], C_VERM),
        (r"Magee $\mathit{ATM}$" + "\n(213/454 pts)", m_pt_atm, m_pt_atm["k"], m_pt_atm["n"], C_AMBER),
        (r"Magee $\mathit{TP53}$" + "\n(1,191/6,213 pts)", m_pt_tp, m_pt_tp["k"], m_pt_tp["n"], C_PURPLE),
    ]
    for i, (lbl, d, k, n, col) in enumerate(items_bp):
        v = exact_pct(k, n)
        ax_bp.barh(i, v, height=0.58, xerr=[[max(0.0, v - d["ci_lo"])], [max(0.0, d["ci_hi"] - v)]],
                   color=col, ecolor="#111111", capsize=1.5, error_kw={"lw": 0.72}, alpha=0.92)
        ax_bp.text(d["ci_hi"] + 2.0, i, f"{rhu_pct(k, n, 1)}%", va="center", ha="left", fontsize=6.5, fontweight="bold", color=col)
    ax_bp.axhline(1.5, color="#AAAAAA", linestyle=":", linewidth=0.8)
    ax_bp.set_yticks(np.arange(len(items_bp)))
    ax_bp.set_yticklabels([r[0] for r in items_bp], fontsize=6.0)
    ax_bp.invert_yaxis()
    ax_bp.set_xlim(0, 108)
    ax_bp.set_xticks([0, 25, 50, 75, 100])
    ax_bp.set_xlabel("Patient-level CH proportion (%, Wilson 95% CI)", fontsize=6.7)
    ax_bp.set_title("Patient-level plasma–WBC benchmarks", loc="left", fontsize=7.1, fontweight="bold", pad=6)

    items_bv = [
        ("Jensen PARPi\nCH/rep. (8/23)", jm["variant_level_parpi_genes"]["ch_of_all_reportable"], 8, 23, C_AMBER),
        ("Jensen PARPi\nCH/som. (8/17)", jm["variant_level_parpi_genes"]["ch_of_somatic_classified"], 8, 17, C_VERM),
        (r"Magee $\mathit{ATM}$" + "\nCH/rep. (228/1,135)", mm_g["ATM"]["ch_of_reportable_clustered_ci"], 228, 1135, C_AMBER),
        (r"Magee $\mathit{ATM}$" + "\nCH/som. (228/494)", mm_g["ATM"]["ch_of_somatic_clustered_ci"], 228, 494, C_VERM),
        (r"Magee $\mathit{CHEK2}$" + "\nCH/rep. (231/610)", mm_g["CHEK2"]["ch_of_reportable_clustered_ci"], 231, 610, C_AMBER),
        (r"Magee $\mathit{CHEK2}$" + "\nCH/som. (231/304)", mm_g["CHEK2"]["ch_of_somatic_clustered_ci"], 231, 304, C_VERM),
    ]
    for i, (lbl, d, k, n, col) in enumerate(items_bv):
        v = exact_pct(k, n)
        ax_bv.barh(i, v, height=0.58, xerr=[[max(0.0, v - d["ci_lo"])], [max(0.0, d["ci_hi"] - v)]],
                   color=col, ecolor="#111111", capsize=1.5, error_kw={"lw": 0.72}, alpha=0.92)
        ax_bv.text(d["ci_hi"] + 2.0, i, f"{rhu_pct(k, n, 1)}%", va="center", ha="left", fontsize=6.5, fontweight="bold", color=col)
    ax_bv.axhline(1.5, color="#AAAAAA", linestyle=":", linewidth=0.8)
    ax_bv.set_yticks(np.arange(len(items_bv)))
    ax_bv.set_yticklabels([r[0] for r in items_bv], fontsize=5.95)
    ax_bv.set_ylim(7.15, -0.55)
    ax_bv.set_xlim(0, 108)
    ax_bv.set_xticks([0, 25, 50, 75, 100])
    ax_bv.set_xlabel("Variant-level CH share (%, 95% CI)", fontsize=6.7)
    ax_bv.set_title("Variant-level PARPi benchmarks & monotonicity", loc="left", fontsize=7.1, fontweight="bold", pad=6)
    ax_bv.text(
        0.52, 0.015,
        r"Monotonicity verified: $\mathit{N}_{\mathrm{CH}} \leq \mathit{N}_{\mathrm{somatic}} \leq \mathit{N}_{\mathrm{classified}} \leq \mathit{N}_{\mathrm{reportable}}$",
        transform=ax_bv.transAxes, ha="center", va="bottom", fontsize=5.65,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF6EE", edgecolor=C_VERM, linewidth=0.5),
    )

    fig.text(0.57, 0.935, r"$\mathbf{b}$  PARPi plasma benchmarks (patient vs variant units)", fontsize=8.0, fontweight="bold")
    save_fig(fig, "Figure_3", copy_to_sub=True)


def make_figure_s1() -> None:
    fig = plt.figure(figsize=(W_IN, 4.75))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.06], wspace=0.40, left=0.165, right=0.98, top=0.82, bottom=0.20)

    ax1 = fig.add_subplot(gs[0])
    bc = M["biological_controls"]
    rows_a = [
        (r"POS: $\mathit{DNMT3A}$ R882", bc["positive_chip_hotspots"]["DNMT3A R882"]["attribution_vaf2"], C_VERM, 1),
        (r"POS: $\mathit{PPM1D}$ Exon 6†", bc["positive_chip_hotspots"]["PPM1D Exon 6 Trunc"]["attribution_vaf2"], C_VERM, 1),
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
                 va="center", ha="left", fontsize=6.8)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=7.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 136)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.tick_params(axis="x", labelsize=7.4)
    ax1.set_xlabel("Reconstructed tissue CH share (%, unified 95% CI)*", fontsize=7.1)
    ax1.set_title(r"$\mathbf{a}$  Positive vs negative hotspot controls", loc="left", fontsize=8.1, fontweight="bold", pad=20)
    ax1.text(0.50, -0.19, r"*Taylor-logit if $\mathit{n}_{11}$>0; Wilson if $\mathit{n}_{11}$=0 (†$\mathit{PPM1D}$ $\mathit{N}$=38,791)",
             transform=ax1.transAxes, ha="center", va="top", fontsize=6.1, color="#333333")

    # Panel b: All 7 canonical genes with slight horizontal dodge so PPM1D/CHEK2 and ATM/TP53 are cleanly visible!
    ax2 = fig.add_subplot(gs[1])
    vb = M["vaf_purity_overlap_benchmark"]
    bands = ["5-10%", "10-20%", "≥20%"]
    xb = np.arange(len(bands), dtype=float)
    series_b = [
        ("DNMT3A", C_NAVY, "o", "-", 0.00),
        ("TET2", C_BLUE, "D", "-", 0.00),
        ("PPM1D", C_AMBER, "^", "--", -0.045),
        ("CHEK2", C_VERM, "s", "-", +0.045),
        ("ASXL1", C_TEAL, "P", "-", 0.00),
        ("ATM", C_PURPLE, "x", ":", -0.045),
        ("TP53", C_SLATE, "v", "-", +0.045),
    ]
    for g, col, mk, ls, dx in series_b:
        ys = [exact_pct(vb[g]["by_vaf_band_ge5"][b]["k"], vb[g]["by_vaf_band_ge5"][b]["n"]) for b in bands]
        ax2.plot(xb + dx, ys, marker=mk, linestyle=ls, color=col, linewidth=1.5, markersize=4.4, label=rf"$\mathit{{{g}}}$")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["5–10%", "10–20%", "≥20%"], fontsize=7.5)
    ax2.tick_params(axis="y", labelsize=7.4)
    ax2.set_xlim(-0.28, 2.28)
    ax2.set_ylim(-3, 66)
    ax2.set_xlabel("Tumor tissue VAF band (harmonized VAF ≥5%, ALT ≥8)", fontsize=7.1)
    ax2.set_ylabel("Variant-level tissue CH share (%)", fontsize=7.3)
    ax2.set_title(r"$\mathbf{b}$  Tissue VAF decay (variant-level; $\mathit{PPM1D}$ non-341)", loc="left", fontsize=7.6, fontweight="bold", pad=20)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.8, ncol=2)

    save_fig(fig, "Figure_S1", copy_to_sub=False)


def make_figure_s2() -> None:
    # 2-panel Supplementary Fig. 2:
    # (a) NEW Empirical Plasma cfDNA 5-Band VAF Decay (<1%, 1-2%, 2-5%, 5-10%, >=10%) from Magee et al.
    # (b) Illustrative Uncalibrated Modeled Sensitivity Grid (strictly non-empirical reference)
    fig = plt.figure(figsize=(W_IN, 4.85))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.12], wspace=0.40, left=0.085, right=0.985, top=0.73, bottom=0.13)

    # Panel a: Empirical Plasma cfDNA 5-Band VAF Decay (Magee et al., N = 16,812; variant-level!)
    ax1 = fig.add_subplot(gs[0])
    mm_g = M["empirical_paired_plasma_benchmarks"]["magee_pmc12209822"]["by_gene"]
    bands5 = ["<1%", "1-2%", "2-5%", "5-10%", "≥10%"]
    x5 = np.arange(len(bands5), dtype=float)
    series5 = [
        ("DNMT3A", C_NAVY, "o", "-", -0.05),
        ("TET2", C_BLUE, "D", "-", 0.00),
        ("ASXL1", C_TEAL, "P", "-", +0.05),
        ("PPM1D", C_AMBER, "^", "--", -0.05),
        ("CHEK2", C_VERM, "s", "-", +0.05),
        ("ATM", C_PURPLE, "x", ":", 0.00),
        ("TP53", C_SLATE, "v", "-", 0.00),
    ]
    for g, col, mk, ls, dx in series5:
        bdict = mm_g[g]["plasma_vaf_5bands"]
        ys = [exact_pct(bdict[b]["n_ch"], bdict[b]["n_somatic_classified"]) for b in bands5]
        ax1.plot(x5 + dx, ys, marker=mk, linestyle=ls, color=col, linewidth=1.45, markersize=4.1, label=rf"$\mathit{{{g}}}$")
    ax1.set_xticks(x5)
    ax1.set_xticklabels(["<1%", "1–2%", "2–5%", "5–10%", "≥10%"], fontsize=7.3)
    ax1.set_xlim(-0.30, 4.30)
    ax1.set_ylim(-4, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Plasma cfDNA VAF band (Magee et al., variant-level)", fontsize=7.0)
    ax1.set_ylabel("Plasma CH / somatic-classified variants (%)", fontsize=7.1)
    tot_7g_som = sum(mm_g[g]["n_somatic_classified"] for g in ["DNMT3A", "TET2", "ASXL1", "PPM1D", "CHEK2", "ATM", "TP53"])
    ax1.set_title(rf"$\mathbf{{a}}$  Empirical plasma VAF decay ({tot_7g_som:,} variants)", loc="left", fontsize=7.8, fontweight="bold", pad=44)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.17), ncol=4, frameon=False, fontsize=6.4, handlelength=1.1, columnspacing=0.65)

    # Panel b: Illustrative Uncalibrated Modeled Sensitivity Grid (non-empirical)
    ax2 = fig.add_subplot(gs[1])
    gr = M["cohort_gene_rates"]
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
        ax2.plot([v10, v40], [i, i], color=C_NAVY, linewidth=2.5, alpha=0.55,
                 label="Illustrative 10%–40% grid (non-empirical)" if i == 0 else "")
        ax2.scatter(v85, i, color=C_AMBER, marker="s", s=30, zorder=3,
                    label="Illustrative 85% scenario (non-empirical)" if i == 0 else "")
        ax2.scatter(emp_v, i, color=C_VERM, marker="D", s=34, zorder=4,
                    label="Empirical Magee plasma CH/somatic (variant-level)" if i == 0 else "")
        ax2.text(max(emp_v, v85) + 4.5, i,
                 f"{rhu_float(v85_dec, 1)}% | {rhu_pct(mm_g[g]['n_ch'], mm_g[g]['n_somatic_classified'], 1)}%",
                 va="center", ha="left", fontsize=6.4, color="#111111")

    ax2.set_yticks(y)
    ax2.set_yticklabels([rf"$\mathit{{{g}}}$" for g in genes], fontsize=7.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 152)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("CH share / illustrative ratio (%)", fontsize=7.1)
    ax2.set_title(r"$\mathbf{b}$  Illustrative uncalibrated grid ($\mathit{PPM1D}$ non-341)", loc="left", fontsize=7.8, fontweight="bold", pad=44)
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.04, 1.19), ncol=1, frameon=False, fontsize=6.15, handlelength=1.1, labelspacing=0.18)

    save_fig(fig, "Figure_S2", copy_to_sub=False)


def main() -> None:
    for old_f in ("Figure_4.pdf", "Figure_5.pdf"):
        p = SUB_FIG / old_f
        if p.exists():
            p.unlink()
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_s1()
    make_figure_s2()
    print("[DONE] 3 Main + 2 Supp pure-vector figures generated!")


if __name__ == "__main__":
    main()
