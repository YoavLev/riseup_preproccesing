# 06b_crqa_nonpartner.R: non-partner surrogate pairs (as in Zamm et al., 2021: each person re-paired with people who
# were not their partners).
#
# Here a non-partner is someone from ANOTHER session: they never played at the same time and never shared a screen or
# a moment. For every two people from different sessions and every Team trial slot (block r, trial t), A's envelope
# in their session's trial (r, t) is paired with B's envelope in B's session's trial (r, t), cut to the shorter one.
# Everything else is as in 06_crqa.R: the same z-scoring, embedding and radius (taken from 06_crqa.R's
# parameters.csv of the same run, so real and non-partner pairs are measured with the same ruler), minimum line,
# Theiler window and lagRR_2s.
#
# Usage (on UCloud, after 06_crqa.R):
#   RT_CRQA_SUFFIX=10hz_roi_occ RT_CRQA_TAG=_s02-09 Rscript 06b_crqa_nonpartner.R session02,...,session09 [cores]
# Output: derivatives/crqa/final_<suffix><tag>/nonpartner.csv (one row per non-partner pair and trial slot)

suppressMessages({
  library(crqa)
  library(data.table)
  library(parallel)
  library(Matrix)
})
setDTthreads(1)

args <- commandArgs(trailingOnly = TRUE)
sessions <- strsplit(args[1], ",")[[1]]
cores <- if (length(args) >= 2) as.integer(args[2]) else 8
suffix <- Sys.getenv("RT_CRQA_SUFFIX", "10hz_roi_occ")
root <- Sys.getenv("RT_CRQA_ROOT", "/work/YoavLevy#3923/derivatives/crqa")
out <- file.path(root, paste0("final_", suffix, Sys.getenv("RT_CRQA_TAG", "")))
RNGkind("L'Ecuyer-CMRG")
set.seed(97)

# --- Settings: the same as 06_crqa.R ----------------------------------------------------------------------------
parameters <- fread(file.path(out, "parameters.csv"))
radius <- parameters$radius[1]
fs <- parameters$fs[1]
mindiagline <- parameters$mindiagline[1]
embed <- parameters$embed[1]
delay <- parameters$delay[1]
band <- round(2 * fs)                      # lagRR: +-2 s

# --- One envelope per person and Team trial ----------------------------------------------------------------------
# In a Team trial all six play at the same time, so a person's envelope is the same in every window they are part
# of (up to one sample at the ends): take it from the first window where they appear.
envelope_of <- list()
people <- list()
for (s in sessions) {
  dir <- file.path(root, paste0(s, "_", suffix))
  w <- fread(file.path(dir, "windows.csv"))[condition == "joint"]
  e <- fread(file.path(dir, "envelopes.csv"))[window_id %in% w$window_id]
  for (k in seq_len(nrow(w))) {
    x <- e[window_id == w$window_id[k]]
    for (side in c("a", "b")) {
      who <- w[[paste0("participant_", side)]][k]
      key <- paste(s, who, w$round[k], w$trial[k])
      if (is.null(envelope_of[[key]])) envelope_of[[key]] <- x[[paste0("x_", side)]]
    }
  }
  people[[s]] <- unique(c(w$participant_a, w$participant_b))
  cat(s, ":", length(people[[s]]), "people\n")
}
slots <- unique(rbindlist(lapply(sessions, function(s) {
  fread(file.path(root, paste0(s, "_", suffix), "windows.csv"))[condition == "joint", .(round, trial)]
})))

# --- All pairs of people from different sessions, every trial slot ------------------------------------------------
who <- rbindlist(lapply(names(people), function(s) data.table(session = s, participant = people[[s]])))
pairs <- CJ(i = seq_len(nrow(who)), j = seq_len(nrow(who)))[i < j]
pairs <- pairs[who$session[i] != who$session[j]]
jobs <- pairs[, .(session_a = who$session[i], participant_a = who$participant[i],
                  session_b = who$session[j], participant_b = who$participant[j])]
jobs <- jobs[, slots[, .(round, trial)], by = names(jobs)]
cat(nrow(pairs), "non-partner pairs x", nrow(slots), "trial slots =", nrow(jobs), "cRQA jobs\n")

measure <- function(xa, xb) {
  xa <- as.numeric(scale(xa)); xb <- as.numeric(scale(xb))    # z-scored per window, as in 06_crqa.R
  r <- crqa(xa, xb, delay = delay, embed = embed, radius = radius, rescale = 0, normalize = 0,
            mindiagline = mindiagline, minvertline = mindiagline, tw = 0, whiteline = FALSE, recpt = FALSE,
            side = "both", method = "crqa", metric = "euclidean", datatype = "continuous")
  n <- nrow(r$RP)
  nz <- summary(r$RP)
  lag <- nz$j - nz$i
  in_band <- sum(abs(lag) <= band)
  cells <- sum(n - abs(-band:band))
  data.table(n_samples = n, RR = r$RR, DET = r$DET, lagRR_2s = 100 * in_band / cells)
}

t0 <- Sys.time()
computed <- mclapply(seq_len(nrow(jobs)), function(k) {
  j <- jobs[k]
  xa <- envelope_of[[paste(j$session_a, j$participant_a, j$round, j$trial)]]
  xb <- envelope_of[[paste(j$session_b, j$participant_b, j$round, j$trial)]]
  if (is.null(xa) || is.null(xb)) return(NULL)                # this slot is missing for one of them
  n <- min(length(xa), length(xb))
  cbind(j, measure(xa[1:n], xb[1:n]))
}, mc.cores = cores)
failed <- sapply(computed, inherits, "try-error")
if (any(failed)) stop(sum(failed), " jobs failed, e.g. ", computed[[which(failed)[1]]])
result <- rbindlist(computed)
fwrite(result, file.path(out, "nonpartner.csv"))
cat(nrow(result), "non-partner windows saved to", file.path(out, "nonpartner.csv"), "|",
    round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
print(result[, .(windows = .N, RR = mean(RR), DET = mean(DET), lagRR_2s = mean(lagRR_2s))], digits = 4)
