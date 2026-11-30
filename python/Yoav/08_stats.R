# 08_stats.R: statistics for RQ1 (teammates vs. opponents, same pair) on one cRQA run, Team trials only.
#
# Primary measure: lagRR_2s. Four parts:
#  1. Within-pair contrast: for each pair that had both roles, mean over its teammate windows minus mean over its
#     opponent windows. Reported: mean, 95 % CI, share of pairs > 0 with a sign (binomial) test as in Zamm et al.
#     (2021), and Cohen's d_z (mean / SD of the differences).
#  2. Permutation test (the p-value that does not assume independent pairs): within every session and block, the
#     team labels of the participants are shuffled (team sizes kept), roles are recomputed, and the within-pair
#     contrast is computed again; 10 000 shuffles. p = share of shuffles with a contrast at least as large (two-sided:
#     in absolute value). Every person stays in the same session, block and trials; only who was a teammate changes.
#  3. Mixed model: lagRR_2s ~ role + block + random intercepts for session, pair and both participants. Random
#     effects whose variance is estimated as zero (singular fit) are dropped one at a time, smallest first, until the
#     fit is not singular. Role tested with a likelihood-ratio test (ML fit).
#  4. Tapping as a covariate (if taps.csv exists, from scripts/tap_rates.py): the final model plus the pair's mean
#     tap rate and its tap synchrony (both z-scored). Does the role effect stay?
#  5. Non-partner surrogates (if nonpartner.csv exists, from 06b_crqa_nonpartner.R): for each real pair, its mean as
#     teammates and as opponents minus the mean of all non-partner pairings of its two members.
#  6. Blinded blocks (secondary, exploratory; if derivatives/crqa/blinded_blocks.csv exists, from
#     scripts/blinded_blocks.py): in one block per session players were not told who was on their team. A pair has one
#     role per block, so this is tested in the mixed model, not within pairs: role x blinded interaction (LRT), the
#     role effect in each kind of block, and the same with the team arrangement (HL/B1/B2/B3) as a covariate
#     (blinded blocks are never HL).
#
# Usage (on UCloud): Rscript 08_stats.R final_10hz_roi_occ_s02-09 [n_permutations] [taps run folder]
# Output: <run folder>/summary/stats.csv (one row per result), everything printed.

suppressMessages({
  library(data.table)
  library(lme4)
})
setDTthreads(1)
args <- commandArgs(trailingOnly = TRUE)
run <- if (length(args) >= 1) args[1] else "final_10hz_roi_occ_m4_s02-09"   # main analysis (m = 4)
n_perm <- if (length(args) >= 2) as.integer(args[2]) else 10000
taps_run <- if (length(args) >= 3) args[3] else "final_10hz_roi_occ_s02-09"   # taps are the same for every ROI
root <- Sys.getenv("RT_CRQA_ROOT", "/work/YoavLevy#3923/derivatives/crqa")
dir <- file.path(root, run)
dir.create(file.path(dir, "summary"), showWarnings = FALSE)
set.seed(97)
out <- list()
# (argument names that no result column starts with: R would otherwise match "p = " to "part")
add <- function(.part, .what, ...) out[[length(out) + 1]] <<- data.table(run = run, part = .part, what = .what, ...)

d <- fread(file.path(dir, "results.csv"))[kind == "real" & condition == "joint"]
w <- fread(file.path(dir, "windows.csv"))[condition == "joint", .(session, window_id, team_a, team_b)]
d <- merge(d, w, by = c("session", "window_id"))
d[, `:=`(pair_id = paste(session, pair), block = factor(round),
         role = factor(role, levels = c("opponents", "teammates")))]
cat(run, ":", nrow(d), "Team windows,", uniqueN(d$pair_id), "pairs\n")

# --- 1. Within-pair contrast ------------------------------------------------------------------------------------
contrast <- function(dt, roles) {   # roles: logical vector, TRUE = teammates
  pm <- dt[, .(v = mean(lagRR_2s)), by = .(pair_id, mate = roles)]
  wide <- dcast(pm, pair_id ~ mate, value.var = "v")
  if (!all(c("TRUE", "FALSE") %in% names(wide))) return(NA_real_)
  diff <- wide[["TRUE"]] - wide[["FALSE"]]
  diff[!is.na(diff)]
}
diff <- contrast(d, d$role == "teammates")
n <- length(diff); m <- mean(diff); se <- sd(diff) / sqrt(n)
sign_test <- binom.test(sum(diff > 0), n)
add("1 within-pair", "teammates - opponents", n_pairs = n, estimate = m, lo = m - qt(0.975, n - 1) * se,
    hi = m + qt(0.975, n - 1) * se, share_positive = mean(diff > 0), d_z = m / sd(diff), p = sign_test$p.value,
    test = "sign test (binomial)")
cat(sprintf("1. teammates - opponents: %d pairs, mean %+.3f [%+.3f, %+.3f], %d of %d positive (sign test p = %.2g), d_z = %.2f\n",
            n, m, m - qt(0.975, n - 1) * se, m + qt(0.975, n - 1) * se, sum(diff > 0), n, sign_test$p.value, m / sd(diff)))

# --- 2. Permutation test over team assignments ------------------------------------------------------------------
# team of each participant in each session x block (must be the same in all trials of the block)
teams <- unique(rbind(d[, .(session, round, participant = participant_a, team = team_a)],
                      d[, .(session, round, participant = participant_b, team = team_b)]))
stopifnot(!anyDuplicated(teams[, .(session, round, participant)]))   # one team per person and block
teams[, key := paste(session, round, participant)]
key_a <- match(d[, paste(session, round, participant_a)], teams$key)
key_b <- match(d[, paste(session, round, participant_b)], teams$key)
stopifnot(all(d$role == ifelse(teams$team[key_a] == teams$team[key_b], "teammates", "opponents")))
observed <- mean(diff)
groups <- split(seq_len(nrow(teams)), teams[, paste(session, round)])
perm <- vapply(seq_len(n_perm), function(k) {
  shuffled <- teams$team
  for (g in groups) shuffled[g] <- shuffled[g][sample.int(length(g))]   # shuffle labels within session x block
  mean(contrast(d, shuffled[key_a] == shuffled[key_b]))
}, numeric(1))
p_two <- (1 + sum(abs(perm) >= abs(observed))) / (n_perm + 1)
p_one <- (1 + sum(perm >= observed)) / (n_perm + 1)
add("2 permutation", "teammates - opponents", n_pairs = n, estimate = observed, lo = quantile(perm, 0.025),
    hi = quantile(perm, 0.975), p = p_two, test = sprintf("%d shuffles of team labels; two-sided (one-sided p = %.2g)", n_perm, p_one))
cat(sprintf("2. permutation (%d shuffles of team labels within session x block): observed %+.3f, shuffles %+.3f +- %.3f (95 %% of shuffles: %+.3f to %+.3f); p two-sided = %.2g, one-sided = %.2g\n",
            n_perm, observed, mean(perm), sd(perm), quantile(perm, 0.025), quantile(perm, 0.975), p_two, p_one))

# --- 3. Mixed model, dropping zero-variance random effects --------------------------------------------------------
random <- c("session", "pair_id", "participant_a", "participant_b")
fit <- function(fixed, rand, data) {
  f <- as.formula(paste("lagRR_2s ~", fixed, "+", paste0("(1|", rand, ")", collapse = " + ")))
  suppressMessages(lmer(f, data = data, REML = FALSE))
}
repeat {
  m1 <- fit("role + block", random, d)
  if (!isSingular(m1) || length(random) == 1) break
  vc <- as.data.table(VarCorr(m1))[grp %in% random]
  drop <- vc$grp[which.min(vc$vcov)]
  cat("   singular: dropping (1|", drop, ") with variance ", signif(min(vc$vcov), 2), "\n", sep = "")
  random <- setdiff(random, drop)
}
m0 <- fit("block", random, d)
lrt <- anova(m0, m1)
co <- summary(m1)$coefficients["roleteammates", ]
add("3 mixed model", "teammates - opponents", n_windows = nrow(d), estimate = co[["Estimate"]],
    lo = co[["Estimate"]] - 1.96 * co[["Std. Error"]], hi = co[["Estimate"]] + 1.96 * co[["Std. Error"]],
    p = lrt$`Pr(>Chisq)`[2], test = sprintf("LRT chisq = %.1f; random: %s; singular: %s", lrt$Chisq[2],
                                            paste(random, collapse = " "), isSingular(m1)))
cat(sprintf("3. mixed model, random intercepts: %s (singular: %s)\n   role %+.3f (SE %.3f), LRT chisq(1) = %.1f, p = %.2g\n",
            paste(random, collapse = ", "), isSingular(m1), co[["Estimate"]], co[["Std. Error"]], lrt$Chisq[2],
            lrt$`Pr(>Chisq)`[2]))
print(as.data.table(VarCorr(m1))[, .(group = grp, variance = signif(vcov, 3), sd = signif(sdcor, 3))])   # print(VarCorr()) fails with lme4 2.1 on R 4.3

# --- 4. Tapping as a covariate ----------------------------------------------------------------------------------
taps_file <- file.path(root, taps_run, "taps.csv")
if (file.exists(taps_file)) {
  taps <- fread(taps_file)[condition == "joint"]
  dt <- merge(d, taps[, .(session, pair, round, trial, tap_rate_pair, tap_sync)],
              by = c("session", "pair", "round", "trial"))[!is.na(tap_sync)]
  dt[, `:=`(tap_rate_z = as.numeric(scale(tap_rate_pair)), tap_sync_z = as.numeric(scale(tap_sync)))]
  cat(sprintf("4. tapping (%d of %d windows with tap data): mean tap rate %.2f/s; tap synchrony teammates %.3f, opponents %.3f\n",
              nrow(dt), nrow(d), mean(dt$tap_rate_pair), dt[role == "teammates", mean(tap_sync)],
              dt[role == "opponents", mean(tap_sync)]))
  base <- fit("role + block", random, dt)
  cov <- fit("role + block + tap_rate_z + tap_sync_z", random, dt)
  cov0 <- fit("block + tap_rate_z + tap_sync_z", random, dt)
  lrt_cov <- anova(cov0, cov)
  b <- summary(base)$coefficients["roleteammates", ]
  cc <- summary(cov)$coefficients
  add("4 tapping", "role without tap covariates", n_windows = nrow(dt), estimate = b[["Estimate"]],
      lo = b[["Estimate"]] - 1.96 * b[["Std. Error"]], hi = b[["Estimate"]] + 1.96 * b[["Std. Error"]])
  add("4 tapping", "role with tap rate + tap synchrony", n_windows = nrow(dt), estimate = cc["roleteammates", "Estimate"],
      lo = cc["roleteammates", "Estimate"] - 1.96 * cc["roleteammates", "Std. Error"],
      hi = cc["roleteammates", "Estimate"] + 1.96 * cc["roleteammates", "Std. Error"], p = lrt_cov$`Pr(>Chisq)`[2],
      test = "LRT for role, tap covariates in both models")
  for (v in c("tap_rate_z", "tap_sync_z")) {
    add("4 tapping", paste("coefficient of", v), n_windows = nrow(dt), estimate = cc[v, "Estimate"],
        lo = cc[v, "Estimate"] - 1.96 * cc[v, "Std. Error"], hi = cc[v, "Estimate"] + 1.96 * cc[v, "Std. Error"])
  }
  cat(sprintf("   role without taps %+.3f; with tap rate + synchrony %+.3f (LRT p = %.2g); tap rate %+.3f, tap synchrony %+.3f per SD\n",
              b[["Estimate"]], cc["roleteammates", "Estimate"], lrt_cov$`Pr(>Chisq)`[2], cc["tap_rate_z", "Estimate"],
              cc["tap_sync_z", "Estimate"]))
} else cat("4. no", taps_file, "- skipped\n")

# --- 5. Real pairs vs. non-partner surrogates ---------------------------------------------------------------------
np_file <- file.path(dir, "nonpartner.csv")
if (file.exists(np_file)) {
  np <- fread(np_file)
  person <- rbind(np[, .(participant = participant_a, lagRR_2s)], np[, .(participant = participant_b, lagRR_2s)])
  ref <- person[, .(v = mean(lagRR_2s)), by = participant]       # each person's mean with all non-partners
  real <- d[, .(v = mean(lagRR_2s)), by = .(pair_id, participant_a, participant_b, role)]
  real[, null := (ref$v[match(participant_a, ref$participant)] + ref$v[match(participant_b, ref$participant)]) / 2]
  cat(sprintf("5. non-partner pairs: %d windows, mean lagRR %.3f (real Team windows: %.3f)\n", nrow(np),
              mean(np$lagRR_2s), mean(d$lagRR_2s)))
  for (r in c("teammates", "opponents")) {
    x <- real[role == r, v - null]
    n <- length(x); m <- mean(x); se <- sd(x) / sqrt(n); st <- binom.test(sum(x > 0), n)
    add("5 non-partner", paste(r, "- non-partner"), n_pairs = n, estimate = m, lo = m - qt(0.975, n - 1) * se,
        hi = m + qt(0.975, n - 1) * se, share_positive = mean(x > 0), d_z = m / sd(x), p = st$p.value,
        test = "sign test (binomial)")
    cat(sprintf("   %s - non-partner: %d pairs, mean %+.3f [%+.3f, %+.3f], %d of %d positive (sign test p = %.2g)\n",
                r, n, m, m - qt(0.975, n - 1) * se, m + qt(0.975, n - 1) * se, sum(x > 0), n, st$p.value))
  }
} else cat("5. no", np_file, "- skipped\n")

# --- 6. Blinded blocks (secondary) --------------------------------------------------------------------------------
bl_file <- file.path(root, "blinded_blocks.csv")
if (file.exists(bl_file)) {
  db <- merge(d, fread(bl_file), by = c("session", "round"))
  db[, `:=`(blinded = factor(blinded, levels = c(FALSE, TRUE)), arrangement = factor(arrangement))]
  cat(sprintf("6. blinded blocks: %d of %d Team windows in blinded blocks\n", db[blinded == TRUE, .N], nrow(db)))
  ci <- function(co, term) c(co[term, "Estimate"], co[term, "Estimate"] - 1.96 * co[term, "Std. Error"],
                             co[term, "Estimate"] + 1.96 * co[term, "Std. Error"])
  for (cov in c("", " + arrangement")) {
    m1b <- fit(paste0("role * blinded + block", cov), random, db)
    m0b <- fit(paste0("role + blinded + block", cov), random, db)
    lrt_b <- anova(m0b, m1b)
    co <- summary(m1b)$coefficients
    x <- ci(co, "roleteammates:blindedTRUE")
    add("6 blinded", paste0("role x blinded interaction", if (nzchar(cov)) " (with arrangement)" else ""),
        n_windows = nrow(db), estimate = x[1], lo = x[2], hi = x[3], p = lrt_b$`Pr(>Chisq)`[2],
        test = sprintf("LRT chisq = %.2f; singular: %s", lrt_b$Chisq[2], isSingular(m1b)))
    cat(sprintf("   interaction%s: %+.3f [%+.3f, %+.3f], LRT chisq(1) = %.2f, p = %.2g (singular: %s)\n",
                if (nzchar(cov)) " (with arrangement)" else "", x[1], x[2], x[3], lrt_b$Chisq[2],
                lrt_b$`Pr(>Chisq)`[2], isSingular(m1b)))
  }
  for (b in c(FALSE, TRUE)) {
    sub <- db[blinded == b]
    x <- ci(summary(fit("role + block", random, sub))$coefficients, "roleteammates")
    add("6 blinded", paste("teammates - opponents in", if (b) "blinded blocks" else "other blocks"),
        n_windows = nrow(sub), estimate = x[1], lo = x[2], hi = x[3])
    cat(sprintf("   %s: teammates - opponents %+.3f [%+.3f, %+.3f], %d windows\n",
                if (b) "blinded blocks" else "other blocks", x[1], x[2], x[3], nrow(sub)))
  }
} else cat("6. no", bl_file, "- skipped\n")

fwrite(rbindlist(out, fill = TRUE), file.path(dir, "summary", "stats.csv"))
cat("saved", file.path(dir, "summary", "stats.csv"), "\n")
