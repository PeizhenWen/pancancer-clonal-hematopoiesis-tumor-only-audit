#!/usr/bin/env Rscript
# Independent R 4.5.3 Dual-Engine Cross-Verification :
# Cross-verifies point estimates, SEs, and 95% CIs across:
#   - Primary unpenalized multivariable GLMs (logistic & modified Poisson HC0)
#   - Documented-treatment sensitivity (N = 9,880) & carrier tumor purity model (N = 1,687)
#   - Firth bias-reduced penalized logistic regression (Jeffreys invariant prior + profile penalized likelihood 95% CIs)
#   - Prespecified non-outcome-driven top-5 solid-tumor lineage stratification models
#   - Stabilized inverse probability weighted (IPW) sensitivity models (HC0 sandwich SEs)
#   - MSK-CH-2020 blood therapy models (logistic + modified Poisson HC0 + platinum subtypes / XRT dose)
#   - All empirical paired plasma-WBC closed-form Wilson score 95% CIs (all-LOD & VAF >= 2%) + denominator monotonicity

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

ext_hc0 <- function(fit, term) {
  vcov_hc0 <- sandwich::vcovHC(fit, type = "HC0")
  b <- as.numeric(coef(fit)[term])
  se <- sqrt(as.numeric(vcov_hc0[term, term]))
  pv <- 2 * pnorm(-abs(b / se))
  list(est = round(exp(b), 4), ci_lo = round(exp(b - 1.959964 * se), 4), ci_hi = round(exp(b + 1.959964 * se), 4), coef = round(b, 5), se = round(se, 5), p = pv)
}

# Exact Firth bias-reduced penalized logistic regression (Jeffreys invariant prior + profile penalized likelihood CI)
fit_firth_r <- function(X, y, term_name) {
  n <- nrow(X)
  p <- ncol(X)
  beta <- rep(0.0, p)

  pen_ll <- function(b) {
    eta <- pmin(pmax(as.vector(X %*% b), -25.0), 25.0)
    pi_v <- 1.0 / (1.0 + exp(-eta))
    w <- pmin(pmax(pi_v * (1.0 - pi_v), 1e-12), 0.25)
    XtWX <- crossprod(X, X * w)
    det_info <- determinant(XtWX, logarithm = TRUE)
    if (det_info$sign <= 0) return(-Inf)
    ll <- sum(y * log(pmax(pi_v, 1e-15)) + (1.0 - y) * log(pmax(1.0 - pi_v, 1e-15)))
    as.numeric(ll + 0.5 * det_info$modulus)
  }

  ll_cur <- pen_ll(beta)
  for (it in seq_len(100)) {
    eta <- pmin(pmax(as.vector(X %*% beta), -25.0), 25.0)
    pi_v <- 1.0 / (1.0 + exp(-eta))
    w <- pmin(pmax(pi_v * (1.0 - pi_v), 1e-12), 0.25)
    XtWX <- crossprod(X, X * w)
    inv_I <- solve(XtWX)
    h <- w * rowSums((X %*% inv_I) * X)
    U_star <- as.vector(crossprod(X, y - pi_v + h * (0.5 - pi_v)))
    step <- as.vector(inv_I %*% U_star)
    mx <- max(abs(step))
    if (mx > 5.0) step <- step * (5.0 / mx)
    sc <- 1.0
    while (sc > 1e-6) {
      b_new <- beta + sc * step
      ll_new <- pen_ll(b_new)
      if (ll_new >= ll_cur - 1e-10) {
        beta <- b_new
        ll_cur <- ll_new
        break
      }
      sc <- sc * 0.5
    }
    if (max(abs(sc * step)) < 1e-8) break
  }

  eta <- pmin(pmax(as.vector(X %*% beta), -25.0), 25.0)
  pi_v <- 1.0 / (1.0 + exp(-eta))
  w <- pmin(pmax(pi_v * (1.0 - pi_v), 1e-12), 0.25)
  inv_I <- solve(crossprod(X, X * w))
  se <- sqrt(diag(inv_I))
  j <- which(colnames(X) == term_name)
  bj <- as.numeric(beta[j])
  sej <- as.numeric(se[j])
  z <- 1.959963984540054

  max_pl_fixed <- function(val) {
    mask <- setdiff(seq_len(p), j)
    b <- beta
    b[j] <- val
    ll_c <- pen_ll(b)
    for (it in seq_len(60)) {
      eta_ <- pmin(pmax(as.vector(X %*% b), -25.0), 25.0)
      pi_ <- 1.0 / (1.0 + exp(-eta_))
      w_ <- pmin(pmax(pi_ * (1.0 - pi_), 1e-12), 0.25)
      XtWX_ <- crossprod(X, X * w_)
      inv_f <- solve(XtWX_)
      h_ <- w_ * rowSums((X %*% inv_f) * X)
      U_ <- as.vector(crossprod(X, y - pi_ + h_ * (0.5 - pi_)))
      st <- as.vector(solve(XtWX_[mask, mask, drop = FALSE], U_[mask]))
      mx_ <- max(abs(st))
      if (mx_ > 5.0) st <- st * (5.0 / mx_)
      sc <- 1.0
      while (sc > 1e-5) {
        bn <- b
        bn[mask] <- bn[mask] + sc * st
        lln <- pen_ll(bn)
        if (lln >= ll_c - 1e-10) {
          b <- bn
          ll_c <- lln
          break
        }
        sc <- sc * 0.5
      }
      if (max(abs(sc * st)) < 1e-7) break
    }
    ll_c
  }

  crit <- ll_cur - 0.5 * z^2
  f_prof <- function(v) max_pl_fixed(v) - crit
  lo_lo <- bj - 2.5 * sej
  while (f_prof(lo_lo) > 0 && lo_lo > bj - 15.0) lo_lo <- lo_lo - 2.0 * sej
  ci_b_lo <- uniroot(f_prof, c(lo_lo, bj), tol = 1e-5)$root
  hi_hi <- bj + 2.5 * sej
  while (f_prof(hi_hi) > 0 && hi_hi < bj + 15.0) hi_hi <- hi_hi + 2.0 * sej
  ci_b_hi <- uniroot(f_prof, c(bj, hi_hi), tol = 1e-5)$root
  ll0 <- max_pl_fixed(0.0)
  p_pl <- as.numeric(pchisq(max(0.0, 2.0 * (ll_cur - ll0)), df = 1, lower.tail = FALSE))

  list(
    est = round(exp(bj), 4),
    ci_lo = round(exp(ci_b_lo), 4),
    ci_hi = round(exp(ci_b_hi), 4),
    coef = round(bj, 5),
    se = round(sej, 5),
    p = p_pl
  )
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

fit_tpen <- function(df, ycol, fam = "binomial", use_prespec = FALSE, use_weights = FALSE) {
  d <- df
  d$y_bin <- as.integer(d[[ycol]])
  if (use_prespec) {
    d$lin_f <- factor(as.character(d$lin_prespec5))
  } else {
    d$lin_f <- pool_factor(d$lin_grp, d$y_bin)
  }
  rhs <- "age_10y + is_male + tx_platinum + tx_xrt + tx_alkylating"
  if (nlevels(d$lin_f) >= 2) rhs <- paste(rhs, "+ lin_f")
  fml <- as.formula(paste("y_bin ~", rhs))
  if (fam == "poisson") {
    glm(fml, data = d, family = poisson(link = "log"))
  } else if (use_weights) {
    suppressWarnings(glm(fml, data = d, family = binomial(), weights = d$sw))
  } else {
    glm(fml, data = d, family = binomial())
  }
}

build_X_tpen <- function(df, ycol, use_prespec = FALSE) {
  d <- df
  d$y_bin <- as.integer(d[[ycol]])
  if (use_prespec) {
    d$lin_f <- factor(as.character(d$lin_prespec5))
  } else {
    d$lin_f <- pool_factor(d$lin_grp, d$y_bin)
  }
  rhs <- "age_10y + is_male + tx_platinum + tx_xrt + tx_alkylating"
  if (nlevels(d$lin_f) >= 2) rhs <- paste(rhs, "+ lin_f")
  model.matrix(as.formula(paste("~", rhs)), data = d)
}

tpen_df <- read.csv(file.path(rin_dir, "msk_tissue_pen_reg.csv"), stringsAsFactors = FALSE)
mb_ddr  <- fit_tpen(tpen_df, "ch23_blood_ddr")
mt_any  <- fit_tpen(tpen_df, "pen_chip7_vaf2")
mt_cls  <- fit_tpen(tpen_df, "pen_classic_vaf2")
mt_ddr  <- fit_tpen(tpen_df, "pen_ddr_vaf2")
mt_t1   <- fit_tpen(tpen_df, "pen_tier1_vaf2")
pt_ddr  <- fit_tpen(tpen_df, "pen_ddr_vaf2", fam = "poisson")
mt_ddr_pre5 <- fit_tpen(tpen_df, "pen_ddr_vaf2", use_prespec = TRUE)

# Stabilized IPW models (HC0 sandwich SEs)
ipw_bddr <- fit_tpen(tpen_df, "ch23_blood_ddr", use_weights = TRUE)
ipw_ddr  <- fit_tpen(tpen_df, "pen_ddr_vaf2", use_weights = TRUE)
ipw_t1   <- fit_tpen(tpen_df, "pen_tier1_vaf2", use_weights = TRUE)

tdoc_df <- read.csv(file.path(rin_dir, "msk_tissue_pen_doc_tx.csv"), stringsAsFactors = FALSE)
mt_doc  <- fit_tpen(tdoc_df, "pen_ddr_vaf2")

tcdr_df <- read.csv(file.path(rin_dir, "msk_carrier_ddr_cond.csv"), stringsAsFactors = FALSE)
mt_cdr  <- fit_tpen(tcdr_df, "pen_ddr_vaf2")
ipw_cdr <- fit_tpen(tcdr_df, "pen_ddr_vaf2", use_weights = TRUE)

# Firth penalized logistic models (profile penalized likelihood 95% CIs)
firth_ddr_plat     <- fit_firth_r(build_X_tpen(tpen_df, "pen_ddr_vaf2"), as.integer(tpen_df$pen_ddr_vaf2), "tx_platinum")
firth_ddr_doc_plat <- fit_firth_r(build_X_tpen(tdoc_df, "pen_ddr_vaf2"), as.integer(tdoc_df$pen_ddr_vaf2), "tx_platinum")
firth_cdr_plat     <- fit_firth_r(build_X_tpen(tcdr_df, "pen_ddr_vaf2"), as.integer(tcdr_df$pen_ddr_vaf2), "tx_platinum")
firth_t1_plat      <- fit_firth_r(build_X_tpen(tpen_df, "pen_tier1_vaf2"), as.integer(tpen_df$pen_tier1_vaf2), "tx_platinum")
firth_ddr_pre5     <- fit_firth_r(build_X_tpen(tpen_df, "pen_ddr_vaf2", TRUE), as.integer(tpen_df$pen_ddr_vaf2), "tx_platinum")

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
  tissue_pen_ddr_poisson_plat = ext_hc0(pt_ddr, "tx_platinum"),
  tissue_pen_ddr_doct_plat = ext_glm(mt_doc, "tx_platinum"),
  tissue_pen_ddr_doct_alk = ext_glm(mt_doc, "tx_alkylating"),
  carrier_ddr_cond_plat = ext_glm(mt_cdr, "tx_platinum"),
  carrier_ddr_cond_alk = ext_glm(mt_cdr, "tx_alkylating"),
  tissue_pen_tier1_plat = ext_glm(mt_t1, "tx_platinum"),
  carrier_pen_purity10 = ext_glm(mt_car, "purity_10pct"),
  firth_tissue_ddr_plat = firth_ddr_plat,
  firth_tissue_ddr_doct_plat = firth_ddr_doc_plat,
  firth_carrier_ddr_plat = firth_cdr_plat,
  firth_tissue_tier1_plat = firth_t1_plat,
  prespec5_tissue_ddr_glm_plat = ext_glm(mt_ddr_pre5, "tx_platinum"),
  prespec5_tissue_ddr_firth_plat = firth_ddr_pre5,
  ipw_blood_ddr_plat = ext_hc0(ipw_bddr, "tx_platinum"),
  ipw_tissue_ddr_plat = ext_hc0(ipw_ddr, "tx_platinum"),
  ipw_carrier_ddr_plat = ext_hc0(ipw_cdr, "tx_platinum"),
  ipw_tissue_tier1_plat = ext_hc0(ipw_t1, "tx_platinum"),
  blood_cls_plat = ext_glm(m_cls, "tx_platinum"),
  blood_ddr_plat = ext_glm(m_ddr, "tx_platinum"),
  blood_ddr_xrt = ext_glm(m_ddr, "tx_xrt"),
  blood_ddr_poisson_plat = ext_hc0(p_ddr, "tx_platinum"),
  blood_ddr_carbo = ext_glm(m_pl_ddr, "tx_carboplatin"),
  blood_ddr_oxali = ext_glm(m_pl_ddr, "tx_oxaliplatin"),
  blood_ddr_cis = ext_glm(m_pl_ddr, "tx_cisplatin"),
  blood_ddr_xrt_t3 = ext_glm(m_pl_ddr, "xrt_t3"),
  plasma_wbc_wilson = bm_list
)

write_json(out_r, file.path(res_dir, "r_p18_verification.json"), auto_unbox = TRUE, pretty = TRUE)
cat("[R DONE] Verified 33 regression terms (primary + Firth + prespecified-5 + IPW) + 28 plasma-WBC Wilson & monotonicity rows!\n")
