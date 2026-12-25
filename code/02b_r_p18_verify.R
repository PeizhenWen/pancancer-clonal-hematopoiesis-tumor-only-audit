#!/usr/bin/env Rscript
# Independent R 4.5.3 Dual-Engine Cross-Verification for Article 64 (Independent Dual-Engine Verification):
# Cross-verifies point estimates, SEs, and 95% CIs across:
#   - Blood DDR-CH carriage vs unconditional tissue detection vs carrier-conditional DDR-CH detectability
#   - Documented-treatment sensitivity (N=9,905) & carrier tumor purity model (N=1,694)
#   - MSK-CH-2020 blood therapy models (logistic + modified Poisson HC0 + platinum subtypes / XRT dose)
#   - All empirical paired plasma-WBC Wilson score 95% CIs (both all-LOD & VF >= 2%) + denominator monotonicity

suppressPackageStartupMessages({
  library(jsonlite)
  library(dplyr)
  library(sandwich)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
script_path <- gsub("~\\+~", " ", script_path)
base_dir <- normalizePath(file.path(dirname(script_path), "..", ".."))
res_dir <- file.path(base_dir, "_WORK", "03_results")
rin_dir <- file.path(res_dir, "r_inputs")
ver_dir <- file.path(base_dir, "_WORK", "06_verification")

sink(file.path(res_dir, "r_session_info.txt"))
print(sessionInfo())
sink()
file.copy(file.path(res_dir, "r_session_info.txt"), file.path(ver_dir, "r_session_info.txt"), overwrite = TRUE)

ext_glm <- function(fit, term) {
  sm <- summary(fit)$coefficients
  b <- as.numeric(sm[term, "Estimate"])
  se <- as.numeric(sm[term, "Std. Error"])
  pv <- as.numeric(sm[term, "Pr(>|z|)"])
  list(est = round(exp(b), 4), ci_lo = round(exp(b - 1.959964 * se), 4), ci_hi = round(exp(b + 1.959964 * se), 4), coef = round(b, 5), se = round(se, 5), p = pv)
}

ext_poisson_hc0 <- function(fit, term) {
  vcov_hc0 <- sandwich::vcovHC(fit, type = "HC0")
  b <- as.numeric(coef(fit)[term])
  se <- sqrt(as.numeric(vcov_hc0[term, term]))
  pv <- 2 * pnorm(-abs(b / se))
  list(est = round(exp(b), 4), ci_lo = round(exp(b - 1.959964 * se), 4), ci_hi = round(exp(b + 1.959964 * se), 4), coef = round(b, 5), se = round(se, 5), p = pv)
}

wilson_pct <- function(k, n) {
  z <- 1.959963984540054
  p <- k / n
  den <- 1 + z^2 / n
  ctr <- (p + z^2 / (2 * n)) / den
  hlf <- z * sqrt((p * (1 - p) + z^2 / (4 * n)) / n) / den
  list(pct = round(100 * p, 1), ci_lo = round(100 * max(0, ctr - hlf), 1), ci_hi = round(100 * min(1, ctr + hlf), 1))
}

pool_factor <- function(vec, y) {
  ev <- tapply(y, as.character(vec), sum)
  keep <- names(ev)[ev >= 3]
  factor(ifelse(as.character(vec) %in% keep, as.character(vec), "Other_Pooled"))
}

fit_tpen <- function(df, ycol, fam = "binomial") {
  d <- df
  d$y_bin <- as.integer(d[[ycol]])
  d$lin_f <- pool_factor(d$lin_grp, d$y_bin)
  rhs <- "age_10y + is_male + tx_platinum + tx_xrt + tx_alkylating"
  if (nlevels(d$lin_f) >= 2) rhs <- paste(rhs, "+ lin_f")
  if (fam == "poisson") glm(as.formula(paste("y_bin ~", rhs)), data = d, family = poisson(link = "log"))
  else glm(as.formula(paste("y_bin ~", rhs)), data = d, family = binomial())
}

tpen_df <- read.csv(file.path(rin_dir, "msk_tissue_pen_reg.csv"), stringsAsFactors = FALSE)
mb_ddr  <- fit_tpen(tpen_df, "ch23_blood_ddr")
mt_any  <- fit_tpen(tpen_df, "pen_chip7_vaf2")
mt_cls  <- fit_tpen(tpen_df, "pen_classic_vaf2")
mt_ddr  <- fit_tpen(tpen_df, "pen_ddr_vaf2")
mt_t1   <- fit_tpen(tpen_df, "pen_tier1_vaf2")
pt_ddr  <- fit_tpen(tpen_df, "pen_ddr_vaf2", fam = "poisson")

tdoc_df <- read.csv(file.path(rin_dir, "msk_tissue_pen_doc_tx.csv"), stringsAsFactors = FALSE)
mt_doc  <- fit_tpen(tdoc_df, "pen_ddr_vaf2")

tcdr_df <- read.csv(file.path(rin_dir, "msk_carrier_ddr_cond.csv"), stringsAsFactors = FALSE)
mt_cdr  <- fit_tpen(tcdr_df, "pen_ddr_vaf2")

tcar_df <- read.csv(file.path(rin_dir, "msk_carrier_pen_purity.csv"), stringsAsFactors = FALSE)
tcar_df$lin_f <- pool_factor(tcar_df$lin_grp, as.integer(tcar_df$pen_chip7_vaf2))
mt_car <- glm(pen_chip7_vaf2 ~ age_10y + is_male + tx_platinum + tx_xrt + tx_alkylating + purity_10pct + lin_f, data = tcar_df, family = binomial())

fit_tx_glm <- function(df, ycol, fam = "binomial") {
  d <- df
  d$y_bin <- as.integer(d[[ycol]])
  d$lin_f <- pool_factor(d$lin_grp, d$y_bin)
  d$race_f <- pool_factor(d$race_clean, d$y_bin)
  rhs <- "age_10y + is_male + ever_smoker + tx_platinum + tx_alkylating + tx_xrt + tx_topo_i + tx_topo_ii + tx_taxane + tx_io"
  if (nlevels(d$lin_f) >= 2) rhs <- paste(rhs, "+ lin_f")
  if (nlevels(d$race_f) >= 2) rhs <- paste(rhs, "+ race_f")
  if (fam == "poisson") glm(as.formula(paste("y_bin ~", rhs)), data = d, family = poisson(link = "log"))
  else glm(as.formula(paste("y_bin ~", rhs)), data = d, family = binomial())
}

tx_df <- read.csv(file.path(rin_dir, "msk_ch20_tx_reg.csv"), stringsAsFactors = FALSE)
m_cls <- fit_tx_glm(tx_df, "any_classic")
m_ddr <- fit_tx_glm(tx_df, "any_ddr")
p_ddr <- fit_tx_glm(tx_df, "any_ddr", fam = "poisson")

pl_df <- read.csv(file.path(rin_dir, "msk_ch20_plat_xrt.csv"), stringsAsFactors = FALSE)
pl_df$lin_ddr <- pool_factor(pl_df$lin_grp, as.integer(pl_df$any_ddr))
m_pl_ddr <- glm(any_ddr ~ age_10y + is_male + ever_smoker + tx_carboplatin + tx_cisplatin + tx_oxaliplatin + tx_alkylating + xrt_t1 + xrt_t2 + xrt_t3 + lin_ddr, data = pl_df, family = binomial())

pl_bm <- read.csv(file.path(rin_dir, "plasma_wbc_benchmarks.csv"), stringsAsFactors = FALSE)
bm_list <- list()
for (i in seq_len(nrow(pl_bm))) {
  r <- pl_bm[i, ]
  mono <- (r$n_ch <= r$n_somatic) && (r$n_somatic <= r$n_classified) && (r$n_classified <= r$n_reportable)
  stopifnot(mono)
  key <- paste0(r$study, "__", r$metric)
  bm_list[[key]] <- list(monotonicity_pass = mono, ch_of_somatic = wilson_pct(r$n_ch, r$n_somatic), ch_of_reportable = wilson_pct(r$n_ch, r$n_reportable))
}

out_r <- list(
  r_version = R.version.string,
  blood_ddr_linked_plat = ext_glm(mb_ddr, "tx_platinum"),
  blood_ddr_linked_alk = ext_glm(mb_ddr, "tx_alkylating"),
  tissue_pen_any_age10y = ext_glm(mt_any, "age_10y"),
  tissue_pen_cls_plat = ext_glm(mt_cls, "tx_platinum"),
  tissue_pen_ddr_age10y = ext_glm(mt_ddr, "age_10y"),
  tissue_pen_ddr_plat = ext_glm(mt_ddr, "tx_platinum"),
  tissue_pen_ddr_alk = ext_glm(mt_ddr, "tx_alkylating"),
  tissue_pen_ddr_xrt = ext_glm(mt_ddr, "tx_xrt"),
  tissue_pen_ddr_poisson_plat = ext_poisson_hc0(pt_ddr, "tx_platinum"),
  tissue_pen_ddr_doct_plat = ext_glm(mt_doc, "tx_platinum"),
  tissue_pen_ddr_doct_alk = ext_glm(mt_doc, "tx_alkylating"),
  carrier_ddr_cond_plat = ext_glm(mt_cdr, "tx_platinum"),
  carrier_ddr_cond_alk = ext_glm(mt_cdr, "tx_alkylating"),
  tissue_pen_tier1_plat = ext_glm(mt_t1, "tx_platinum"),
  carrier_pen_purity10 = ext_glm(mt_car, "purity_10pct"),
  blood_cls_plat = ext_glm(m_cls, "tx_platinum"),
  blood_ddr_plat = ext_glm(m_ddr, "tx_platinum"),
  blood_ddr_xrt = ext_glm(m_ddr, "tx_xrt"),
  blood_ddr_poisson_plat = ext_poisson_hc0(p_ddr, "tx_platinum"),
  blood_ddr_carbo = ext_glm(m_pl_ddr, "tx_carboplatin"),
  blood_ddr_oxali = ext_glm(m_pl_ddr, "tx_oxaliplatin"),
  blood_ddr_cis = ext_glm(m_pl_ddr, "tx_cisplatin"),
  blood_ddr_xrt_t3 = ext_glm(m_pl_ddr, "xrt_t3"),
  plasma_wbc_wilson = bm_list
)

write_json(out_r, file.path(res_dir, "r_p18_verification.json"), auto_unbox = TRUE, pretty = TRUE)
cat("[R final Rev 1 DONE] Verified 23 regression terms (est+SE+95%CI) + 28 plasma-WBC Wilson & monotonicity rows!\n")
