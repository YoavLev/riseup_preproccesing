# embedding_check.R: does the envelope need an embedding dimension above 1? The usual check before (c)RQA
# (Coco et al., 2021; Scheurich et al., 2019 report delay and dimension found this way):
#   1. delay: the first minimum of the average mutual information (AMI) of the series with itself (tseriesChaos);
#   2. dimension: false nearest neighbours (FNN; Kennel et al., 1992) at that delay, for m = 1 ... 6. For every point
#      of the embedded series its single nearest neighbour is found (not closer than 1 s in time: Theiler window).
#      The pair is "false" if adding the next dimension pulls them apart: the new coordinate differs by more than
#      rt = 10 times their distance, or their new distance is more than 2 SD of the series. A dimension is supported
#      when the share of false neighbours drops to a few % and stops dropping.
#   (tseriesChaos::false.nearest() counts every pair within a fixed distance instead of the nearest neighbour; its
#   result depends on that distance, so the nearest-neighbour version is computed here directly.)
# Run on a random sample of real windows (one person's envelope, z-scored, as in 06_crqa.R).
#
# Usage (on UCloud):  Rscript scripts/embedding_check.R final_10hz_roi_occ_s02-09 [n_windows] [cores]
# Output: <run folder>/embedding_check.csv, summary printed.

suppressMessages({
  library(data.table)
  library(tseriesChaos)
  library(parallel)
})
args <- commandArgs(trailingOnly = TRUE)
run <- if (length(args) >= 1) args[1] else "final_10hz_roi_occ_s02-09"
n_windows <- if (length(args) >= 2) as.integer(args[2]) else 100
cores <- if (length(args) >= 3) as.integer(args[3]) else 8
root <- Sys.getenv("RT_CRQA_ROOT", "/work/YoavLevy#3923/derivatives/crqa")
dir <- file.path(root, run)
suffix <- sub("_s[0-9-]+$", "", sub("^final_", "", run))
fs <- fread(file.path(dir, "parameters.csv"))$fs[1]
m_max <- 6
RNGkind("L'Ecuyer-CMRG")
set.seed(97)

# share of false nearest neighbours [%] for m = 1 ... m_max (Kennel et al., 1992)
fnn_kennel <- function(x, m_max, d, theiler, rt = 10, atol = 2) {
  sapply(seq_len(m_max), function(m) {
    n <- length(x) - m * d                                    # points that also have the (m+1)-th coordinate
    E <- sapply(seq_len(m), function(k) x[(1:n) + (k - 1) * d])
    D <- as.matrix(dist(E))
    D[abs(outer(1:n, 1:n, "-")) <= theiler] <- Inf            # no neighbours closer than the Theiler window in time
    nn <- max.col(-D, ties.method = "first")                  # nearest neighbour of each point
    r <- D[cbind(1:n, nn)]
    extra <- abs(x[(1:n) + m * d] - x[nn + m * d])            # distance added by the next coordinate
    100 * mean(extra / r > rt | sqrt(r^2 + extra^2) / sd(x) > atol)
  })
}

windows <- fread(file.path(dir, "windows.csv"))[condition %in% c("joint", "individual")]
pick <- windows[sample(.N, min(n_windows, .N))]
result <- rbindlist(mclapply(seq_len(nrow(pick)), function(k) {
  w <- pick[k]
  e <- fread(file.path(root, paste0(w$session, "_", suffix), "envelopes.csv"))[window_id == w$window_id]
  x <- as.numeric(scale(e$x_a))
  ami <- as.numeric(mutual(x, lag.max = round(5 * fs), plot = FALSE))     # lags 0 ... 5 s
  # first local minimum of the AMI (lag in samples; ami[1] is lag 0)
  dips <- which(diff(sign(diff(ami))) > 0) + 1
  delay <- if (length(dips)) dips[1] - 1 else which.min(ami) - 1
  data.table(session = w$session, window_id = w$window_id, condition = w$condition, delay_samples = delay,
             delay_s = delay / fs, m = seq_len(m_max), fnn_percent = fnn_kennel(x, m_max, max(delay, 1), round(fs)))
}, mc.cores = cores))
fwrite(result, file.path(dir, "embedding_check.csv"))

d <- unique(result[, .(window_id, session, delay_samples, delay_s)])
cat(nrow(d), "windows; AMI delay: median", median(d$delay_samples), "samples (", median(d$delay_s), "s ), IQR",
    paste(quantile(d$delay_samples, c(0.25, 0.75)), collapse = "-"), "samples\n")
cat("false nearest neighbours [%] by embedding dimension (median and IQR over windows):\n")
print(result[, .(median = round(median(fnn_percent, na.rm = TRUE), 1),
                 q25 = round(quantile(fnn_percent, 0.25, na.rm = TRUE), 1),
                 q75 = round(quantile(fnn_percent, 0.75, na.rm = TRUE), 1)), by = m])
