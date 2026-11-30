"""QA figures of the ROI pipeline (04b_roi_envelope -> 05_windows -> 06_crqa.R), for a slide deck.

One session and one typical pair are shown step by step: the ROI electrodes, raw EEG -> per-electrode envelopes ->
ROI envelope, the processing before cRQA (25 Hz -> 10 Hz, no smoothing; the earlier 1 Hz smoothing for comparison),
the embedding check (m = 4, delay 0.5 s), tapping per role,
the pair's envelopes, cross-recurrence
plots (teammates, opponents, surrogate), and summaries over all sessions (lag profiles, per-pair differences,
spike shares). The example windows are "typical": their lagRR_2s is the closest to their role's median, so they
are not the best-looking ones.

The figures also check the pipeline: the cRQA envelope (CRQA_SFREQ) is recomputed here from the saved 25 Hz envelope
and compared
with what 05_windows saved, and RR / lagRR_2s of the example windows are recomputed and compared with 06_crqa.R.
The differences are written to qa_numbers.json.

Output: <OUT_ROOT>/roi_review/qa_deck/*.png and qa_numbers.json (figures and aggregate numbers only).

Usage (on UCloud, in the riseup_roi folder):
    uv run python python/Yoav/scripts/qa_roi_figures.py [session]      (default session03)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import hilbert, welch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402  (also puts rt_bids on the path)
import rt_bids  # noqa: E402

mne.set_log_level("error")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

SESSION = sys.argv[1] if len(sys.argv) > 1 else "session03"
ROI = cfg.ROI_MAIN
BAND = cfg.ROI_BANDS.get(ROI, cfg.ALPHA_BAND)
SUFFIX = (f"smooth{cfg.CRQA_SMOOTH_HZ:g}hz_" if cfg.CRQA_SMOOTH_HZ else "") + f"{cfg.CRQA_SFREQ:g}hz"   # e.g. 10hz
TAG = "_m4_s02-09"                                    # main cRQA run: sessions 02-09, m = 4 (occipital ROIs only)
SESSIONS = "sessions 02-09, m = 4"
OLD_SMOOTH_HZ = 1.0                                   # the earlier smoothing, shown for comparison only
FS = cfg.CRQA_SFREQ                                   # rate of the cRQA windows (10 Hz)
FS_ENV = cfg.ENVELOPE_SFREQ                           # rate of the saved envelopes (25 Hz)
OUT = cfg.OUT_ROOT / "roi_review" / "qa_deck"
OUT.mkdir(parents=True, exist_ok=True)
ROLE_COLOUR = {"teammates": "#0072B2", "opponents": "#D55E00", "solo": "#E69F00", "baseline": "#999999",
               "surrogate": "#555555"}
ROI_COLOUR = {"roi_occ": "#009E73", "roi_mot_l": "#CC79A7", "roi_mot_r": "#56B4E9", "roi_occ_emg": "#999999"}
qa = {"session": SESSION, "roi": ROI}


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)


def band_pass(inst, band):
    """The band-pass of 04/04b: zero-phase FIR with 1 Hz slopes."""
    return inst.filter(*band, picks="all", l_trans_bandwidth=cfg.SPATIAL_FILTER_TRANSITION,
                       h_trans_bandwidth=cfg.SPATIAL_FILTER_TRANSITION)


def smooth(raw, hz=OLD_SMOOTH_HZ):
    """The earlier smoothing of 05_windows (no longer used): zero-phase FIR low-pass, Hamming, slope half the cut-off."""
    return raw.filter(None, hz, picks="all", h_trans_bandwidth=hz / 2,
                      method="fir", phase="zero", fir_window="hamming", fir_design="firwin")


def final_dir(roi):
    """cRQA results of an ROI: the sessions 02-09 run if there is one, else the sessions 02-06 run."""
    for tag in (TAG, "_s02-09", ""):                  # main run, else m = 1 over 02-09, else m = 1 over 02-06
        folder = cfg.CRQA_ROOT / f"final_{SUFFIX}_{roi}{tag}"
        if folder.exists():
            return folder
    raise FileNotFoundError(f"no cRQA results for {roi}")


def run_label(roi):
    """Sessions and embedding of the cRQA run used for an ROI, for axis labels."""
    p = pd.read_csv(final_dir(roi) / "parameters.csv").iloc[0]
    return f"sessions {p['sessions'].split()[0][-2:]}-{p['sessions'].split()[-1][-2:]}, m = {int(p['embed'])}"


def clean_seconds(sub, raw, t_session):
    """Time in a participant's clean recording (s from its first sample) of a session time."""
    k = rt_bids.from_session_time(cfg.bdf_path(sub), [t_session])[0]
    return float((k - raw.first_samp) / raw.info["sfreq"])


def zscore(x):
    return (x - x.mean()) / x.std(ddof=1)            # as R's scale()


def recurrence(xa, xb, radius):
    """Cross-recurrence matrix as in 06_crqa.R (z-scored, embedded with EMBED points DELAY samples apart, Euclidean):
    row i = A's state starting at sample i, column j = B's."""
    za, zb = zscore(xa), zscore(xb)
    n = min(len(za), len(zb)) - (EMBED - 1) * DELAY
    d2 = np.zeros((n, n))
    for k in range(EMBED):
        d2 += (za[k * DELAY:k * DELAY + n, None] - zb[None, k * DELAY:k * DELAY + n]) ** 2
    return np.sqrt(d2) <= radius


def lag_rr(rp, band_samples):
    """% recurrence on the diagonals within +-band_samples of lag 0 (lagRR_2s in 06_crqa.R)."""
    n = len(rp)
    rec = sum(np.trace(rp, offset=k) for k in range(-band_samples, band_samples + 1))
    cells = sum(n - abs(k) for k in range(-band_samples, band_samples + 1))
    return 100 * rec / cells


def annotation_spans(raw, prefix):
    """(start, end) in seconds from the first sample of annotations whose description starts with prefix."""
    ann = raw.annotations
    offset = raw.first_time if ann.orig_time is not None else 0.0
    return [(o - offset, o - offset + d) for o, d, desc in zip(ann.onset, ann.duration, ann.description)
            if desc.startswith(prefix)]


# --- The example: one typical teammates window of a pair that also played as opponents -----------------------------
final = final_dir(ROI)
win_dir = cfg.CRQA_ROOT / f"{SESSION}_{SUFFIX}_{ROI}"
results = pd.read_csv(final / "results.csv")
PARAMS = pd.read_csv(final / "parameters.csv").iloc[0]
RADIUS, EMBED, DELAY = float(PARAMS["radius"]), int(PARAMS["embed"]), int(PARAMS["delay"])
windows = pd.read_csv(win_dir / "windows.csv")
envelopes = pd.read_csv(win_dir / "envelopes.csv")

real = results[(results["session"] == SESSION) & (results["kind"] == "real")
               & (results["bad_fraction_a"] == 0) & (results["bad_fraction_b"] == 0)]
roles_of_pair = real.groupby("pair")["role"].agg(set)
switched = [p for p, r in roles_of_pair.items() if {"teammates", "opponents"} <= r]


def typical(rows, role):
    """The window whose lagRR_2s is closest to the median of its role (over all real windows of this session)."""
    median = real.loc[real["role"] == role, "lagRR_2s"].median()
    return rows.iloc[(rows["lagRR_2s"] - median).abs().argsort().iloc[0]]


team = typical(real[real["pair"].isin(switched) & (real["role"] == "teammates")], "teammates")
PAIR, A, B = team["pair"], team["participant_a"], team["participant_b"]
opp = typical(real[(real["pair"] == PAIR) & (real["role"] == "opponents")], "opponents")
sur_win = windows[(windows["pair"] == PAIR) & (windows["condition"] == "joint") & (windows["trial"] == team["trial"])
                  & (windows["round"] != team["round"])].iloc[0]


def series(window_id):
    s = envelopes[envelopes["window_id"] == window_id]
    return s["x_a"].to_numpy(), s["x_b"].to_numpy()


team_win = windows[windows["window_id"] == team["window_id"]].iloc[0]
qa["example"] = {"pair": PAIR, "teammates": f"joint r{team['round']} t{team['trial']}",
                 "opponents": f"joint r{opp['round']} t{opp['trial']}",
                 "surrogate_b_from": f"joint r{sur_win['round']} t{sur_win['trial']}", "radius": RADIUS,
                 "embed": EMBED, "delay_samples": DELAY}
print("example:", qa["example"], flush=True)

# --- 1. ROI electrodes on the cap -----------------------------------------------------------------------------------
clean_a = mne.io.read_raw(cfg.out_dir(A) / f"{A}_clean_raw.fif", preload=False)
info = clean_a.copy().pick("eeg").info
fig, ax = plt.subplots(figsize=(6, 6))
mne.viz.plot_sensors(info, kind="topomap", show_names=True, axes=ax, show=False, pointsize=40)
xy = ax.collections[0].get_offsets()                 # sensor positions as drawn, in info's channel order
for name, channels in cfg.ROIS.items():
    if name.endswith("_emg"):
        continue
    idx = [info.ch_names.index(c) for c in channels]
    ax.scatter(xy[idx, 0], xy[idx, 1], s=420, color=ROI_COLOUR[name], alpha=0.45, zorder=1,
               label=f"{name}: {' '.join(channels)}")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=10)
ax.set_title("ROIs on the 27-electrode cap")
save(fig, "01_roi_layout.png")

# --- 2. Raw EEG -> per-electrode envelopes -> ROI envelope (4 s of the teammates trial) ----------------------------
channels = cfg.ROIS[ROI]
t0 = clean_seconds(A, clean_a, team_win["start"] + 60)          # 60 s into the trial
part = clean_a.copy().crop(t0 - 10, t0 + 14).pick(channels).load_data()   # 10 s margins for the filter
keep = (part.times >= 10) & (part.times <= 14)
t = part.times[keep] - 10
raw_uv = part.get_data()[:, keep] * 1e6
raw_uv -= raw_uv.mean(axis=1, keepdims=True)          # remove each electrode's offset before stacking
filt = band_pass(part.copy(), BAND).get_data() * 1e6
env = np.abs(hilbert(filt, axis=1))
fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
step = 4 * np.median(raw_uv.std(axis=1))
for k, ch in enumerate(channels):
    axes[0].plot(t, raw_uv[k] - k * step, lw=0.7, color="0.2")
    axes[0].text(-0.05, -k * step, ch, ha="right", va="center", fontsize=9)
axes[0].set(yticks=[], title=f"1. Clean EEG of the {len(channels)} ROI electrodes ({A})")
for ch, colour in (("O1", "#0072B2"), ("O2", "#D55E00")):
    k = channels.index(ch)
    axes[1].plot(t, filt[k, keep], lw=0.8, color=colour, alpha=0.6)
    axes[1].plot(t, env[k, keep], lw=1.8, color=colour, label=f"{ch}: {BAND[0]}-{BAND[1]} Hz and its envelope")
axes[1].set(ylabel="µV", title="2. Band-pass each electrode, then its Hilbert envelope (the rhythm's strength)")
axes[1].legend(loc="upper right", fontsize=9, frameon=False)
axes[2].plot(t, env[:, keep].T, lw=0.7, color="0.75")
axes[2].plot(t, env[:, keep].mean(axis=0), lw=2, color="k", label="mean of the envelopes (used)")
axes[2].plot(t, np.abs(hilbert(filt.mean(axis=0)))[keep], lw=1.3, ls="--", color="#D55E00",
             label="envelope of the averaged signal (not used)")
axes[2].set(xlabel="time [s]", ylabel="µV", title="3. Average the envelopes: one ROI envelope per participant")
axes[2].legend(loc="upper right", fontsize=9, frameon=False)
save(fig, "02_raw_to_envelope.png")
qa["envelope_of_mean_vs_mean_of_envelopes_percent"] = round(
    100 * np.abs(hilbert(filt.mean(axis=0)))[keep].mean() / env[:, keep].mean(), 1)

# --- 3. Envelope processing before cRQA: 500 Hz -> 25 Hz (saved) -> 10 Hz (no smoothing) --------------------------
saved = mne.io.read_raw(cfg.out_dir(A) / f"{A}_{ROI}_envelope_raw.fif", preload=True)   # 25 Hz, from 04b
five = saved.copy().resample(FS)                     # as 05_windows (name kept from the 5 Hz version)
smoothed = smooth(saved.copy())                      # the earlier 1 Hz smoothing, for comparison only
span = (t0 - 30, t0 + 30)                            # 60 s


def piece(raw):
    a, b = (int(round(s * raw.info["sfreq"])) for s in span)
    return np.arange(b - a) / raw.info["sfreq"], raw.get_data()[0, a:b] * 1e6


big = clean_a.copy().crop(span[0] - 10, span[1] + 10).pick(channels).load_data()
env500 = np.abs(hilbert(band_pass(big, BAND).get_data(), axis=1)).mean(axis=0) * 1e6
i0 = int(round(10 * big.info["sfreq"]))
env500 = env500[i0:i0 + int(round(60 * big.info["sfreq"]))]
fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
axes[0].plot(np.arange(len(env500)) / big.info["sfreq"], env500, lw=0.6, color="0.7", label="500 Hz")
axes[0].plot(*piece(saved), lw=1.2, color="k", label="25 Hz (saved by 04b)")
axes[0].set(ylabel="µV", title="1. ROI envelope, resampled 500 → 25 Hz (the curves overlap)")
axes[1].plot(*piece(saved), lw=1.0, color="0.5", label="25 Hz")
axes[1].plot(*piece(five), "o-", ms=3, lw=0.8, color="#D55E00", label=f"{FS:g} Hz (used in cRQA)")
axes[1].set(ylabel="µV", title=f"2. Resample to {FS:g} Hz, no smoothing: the points follow the 25 Hz curve")
axes[2].plot(*piece(five), lw=1.0, color="#D55E00", label=f"{FS:g} Hz (used)")
axes[2].plot(*piece(smoothed), lw=2, color="#0072B2", label=f"earlier: {OLD_SMOOTH_HZ:g} Hz smoothing (not used)")
axes[2].set(xlabel="time [s]", ylabel="µV",
            title=f"3. For comparison: the earlier {OLD_SMOOTH_HZ:g} Hz smoothing kept only the slow trend")
for ax in axes:
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9, frameon=False)
save(fig, "03_envelope_processing.png")

# check: the cRQA envelope recomputed here = the one 05_windows saved for this window?
k = rt_bids.from_session_time(cfg.bdf_path(A), [team_win["start"]])[0]
sa = int(np.ceil((k - clean_a.first_samp) * FS / clean_a.info["sfreq"]))
xa_saved, xb_saved = series(team["window_id"])
x_here = five.get_data()[0, sa:sa + len(xa_saved)]
qa["check_crqa_rate_vs_05_windows_max_rel_diff"] = float(np.max(np.abs(x_here - xa_saved)) / np.mean(np.abs(xa_saved)))

# --- 4. Spectrum of the envelope: what 10 Hz keeps, what the earlier 1 Hz smoothing removed ---------------------
env = saved.get_data()[0] * 1e6
f, p_env = welch(env - env.mean(), fs=FS_ENV, nperseg=int(20 * FS_ENV))
_, p_smooth = welch(smoothed.get_data()[0] * 1e6 - env.mean(), fs=FS_ENV, nperseg=int(20 * FS_ENV))
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.semilogy(f, p_env, color="k", label="envelope (25 Hz)")
ax.semilogy(f, p_smooth, color="#0072B2", lw=1, label=f"earlier {OLD_SMOOTH_HZ:g} Hz smoothing (not used)")
ax.axvline(FS / 2, color="#D55E00", ls="--", lw=1)
ax.text(FS / 2 + 0.15, ax.get_ylim()[1] * 0.3, f"{FS:g} Hz sampling keeps\nchanges up to {FS / 2:g} Hz",
        color="#D55E00", fontsize=9, va="top")
ax.set(xlabel="frequency of the envelope's changes [Hz]", ylabel="power", xlim=(0, FS_ENV / 2),
       title=f"How fast the envelope changes ({A}, whole recording)")
ax.legend(frameon=False)
save(fig, "04_envelope_spectrum.png")
# share of the envelope's variance (without its mean) below FS/2 and below the old smoothing cut-off
total = p_env[f > 0].sum()
qa["envelope_variance_percent"] = {f"below_{FS / 2:g}_hz": round(100 * p_env[(f > 0) & (f <= FS / 2)].sum() / total, 1),
                                   f"below_{OLD_SMOOTH_HZ:g}_hz": round(100 * p_env[(f > 0) & (f <= OLD_SMOOTH_HZ)].sum() / total, 1)}

# --- 5. Whole recording: trials, breaks and spikes -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 4))
x = five.get_data()[0] * 1e6                         # the 10 Hz envelope used in cRQA (light) and its 10 s mean (dark)
ax.plot(five.times / 60, x, lw=0.2, color="0.6")
running = np.convolve(x, np.ones(int(10 * FS)) / int(10 * FS), mode="same")
ax.plot(five.times / 60, running, lw=0.8, color="k")
condition_colour = {"motor_baseline": "#999999", "individual": "#E69F00", "joint": "#0072B2"}
# trials: TRIAL_START/<condition>/r<round>/t<trial> paired with the TRIAL_END of the same name
ann = saved.annotations
offset = saved.first_time if ann.orig_time is not None else 0.0
starts = {d.split("/", 1)[1]: o - offset for o, d in zip(ann.onset, ann.description) if d.startswith("TRIAL_START/")}
ends = {d.split("/", 1)[1]: o - offset for o, d in zip(ann.onset, ann.description) if d.startswith("TRIAL_END/")}
for key, s in starts.items():
    if key in ends:
        ax.axvspan(s / 60, ends[key] / 60, color=condition_colour.get(key.split("/")[0], "0.9"), alpha=0.15, lw=0)
for prefix, colour in (("BAD_break", "0.85"), ("BAD_amplitude", "#E69F00"), ("BAD_spike", "#D55E00")):
    for s, e in annotation_spans(saved, prefix):
        ax.axvspan(s / 60, max(e, s + 1) / 60, color=colour, alpha=0.6 if prefix != "BAD_break" else 0.5, lw=0)
handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.3) for c in condition_colour.values()]
handles += [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.6) for c in ("0.85", "#E69F00", "#D55E00")]
ax.legend(handles, ["motor baseline", "solo", "team", "break", "BAD_amplitude", "BAD_spike"], ncol=6,
          loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False, fontsize=9)
ax.set(xlabel="time [min]", ylabel="µV", ylim=(0, np.percentile(x, 99.9) * 1.1))
ax.set_title(f"{A}: {ROI} envelope at {FS:g} Hz (grey) and its 10 s running mean (black, for display only)", pad=28)
save(fig, "05_whole_recording.png")

# --- 6. The spike rule where it removes the most (all sessions, all ROIs) ------------------------------------------
summaries = pd.concat(pd.read_csv(p) for p in sorted(cfg.OUT_ROOT.glob("sub-*/sub-*_roi_envelopes.csv")))
worst = summaries.sort_values("spike_percent").iloc[-1]
sub, roi = worst["subject"], worst["roi"]
roi_band = cfg.ROI_BANDS.get(roi, cfg.ALPHA_BAND)
after = mne.io.read_raw(cfg.out_dir(sub) / f"{sub}_{roi}_envelope_raw.fif", preload=True)
spikes = annotation_spans(after, "BAD_spike")
s0, e0 = max(spikes, key=lambda se: se[1] - se[0])   # the longest marked stretch
mid = (s0 + e0) / 2
clean = mne.io.read_raw(cfg.out_dir(sub) / f"{sub}_clean_raw.fif", preload=False)
# the envelope before the spike rule, exactly as 04b computes it (whole recording, so the median is the same)
roi_raw = band_pass(clean.copy().pick(cfg.ROIS[roi]).load_data(), roi_band)
roi_raw.apply_hilbert(envelope=True, picks="all")
before_raw = mne.io.RawArray(roi_raw.get_data().mean(axis=0, keepdims=True),
                             mne.create_info(["env"], clean.info["sfreq"], "misc")).resample(FS_ENV)
before_all = before_raw.get_data()[0] * 1e6
threshold = cfg.SPIKE_X_MEDIAN * np.median(before_all)
tb = before_raw.times
fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), gridspec_kw={"hspace": 0.45})
sel = (tb >= mid - 60) & (tb <= mid + 60)
axes[0].plot(tb[sel] - mid, before_all[sel], lw=0.5, color="0.6", label="envelope before the spike rule")
ta = after.times
sel_a = (ta >= mid - 60) & (ta <= mid + 60)
axes[0].plot(ta[sel_a] - mid, after.get_data()[0, sel_a] * 1e6, lw=1.2, color="k", label="after (saved)")
axes[0].axhline(threshold, color="#D55E00", ls=":", lw=1.2, label=f"threshold: {cfg.SPIKE_X_MEDIAN} × median")
for s, e in spikes:
    if mid - 60 <= s <= mid + 60 or mid - 60 <= e <= mid + 60:
        axes[0].axvspan(s - mid, e - mid, color="#D55E00", alpha=0.15, lw=0)
axes[0].set(xlabel="time [s]", ylabel="µV",
            title=f"{sub}, {roi} ({roi_band[0]}-{roi_band[1]} Hz): {worst['spike_percent']:.1f} % of the recording marked "
                  "BAD_spike (the most of all participants and ROIs)")
axes[0].legend(loc="upper right", fontsize=9, frameon=False)
chunk = clean.copy().crop(mid - 5, mid + 5).pick(cfg.ROIS[roi]).load_data()
data = chunk.get_data() * 1e6
data -= data.mean(axis=1, keepdims=True)
step = 4 * np.median(data.std(axis=1))
for k, ch in enumerate(cfg.ROIS[roi]):
    axes[1].plot(chunk.times - 5, data[k] - k * step, lw=0.6, color="0.2")
    axes[1].text(-5.2, -k * step, ch, ha="right", va="center", fontsize=9)
axes[1].set(xlabel="time [s]", yticks=[], title="Clean EEG of the ROI electrodes in the middle of that stretch (10 s)")
save(fig, "06_spike_example.png")
qa["spike_example"] = {"subject": sub, "roi": roi, "spike_percent": float(worst["spike_percent"]),
                       "longest_marked_s": round(e0 - s0, 1), "threshold_uV": round(float(threshold), 2)}

# --- 7. The pair's envelopes in a teammates and an opponents trial -------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, sharey=True)
for ax, row, role in ((axes[0], team, "teammates"), (axes[1], opp, "opponents")):
    xa, xb = series(row["window_id"])
    tt = np.arange(len(xa)) / FS
    ax.plot(tt, zscore(xa), color="#0072B2", lw=1, label=A)
    ax.plot(tt, zscore(xb), color="#D55E00", lw=1, label=B)
    ax.set(ylabel="z", title=f"{role}: joint round {row['round']} trial {row['trial']}")
    ax.legend(loc="upper right", fontsize=9, frameon=False, ncol=2)
axes[1].set_xlabel("time in the trial [s]")
save(fig, "07_pair_envelopes.png")

# --- 8. Cross-recurrence plots: teammates, opponents, surrogate ----------------------------------------------------
band = int(round(2 * FS))                            # +-2 s on either side of the diagonal
xa_s, _ = series(team["window_id"])
_, xb_s = series(sur_win["window_id"])
n_s = min(len(xa_s), len(xb_s))
cases = [("teammates", *series(team["window_id"]), team), ("opponents", *series(opp["window_id"]), opp),
         ("surrogate", xa_s[:n_s], xb_s[:n_s], None)]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
qa["crp_check"] = {}
for ax, (role, xa, xb, row) in zip(axes, cases):
    rp = recurrence(xa, xb, RADIUS)
    n = len(rp)
    rr, lrr = 100 * rp.mean(), lag_rr(rp, band)
    ax.imshow(rp.T, origin="lower", extent=(0, n / FS, 0, n / FS), cmap="Greys", vmin=0, vmax=1,
              interpolation="antialiased")
    for off in (-band, band):
        ax.plot([max(0, -off) / FS, (n - max(0, off)) / FS], [max(0, off) / FS, (n - max(0, -off)) / FS],
                color=ROLE_COLOUR[role], lw=1)
    ax.set(xlim=(0, n / FS), ylim=(0, n / FS), aspect="equal", xlabel=f"{A}: time [s]", ylabel=f"{B}: time [s]",
           title=f"{role}\nRR {rr:.1f} %, recurrence within ±2 s {lrr:.1f} %")
    if row is not None:
        qa["crp_check"][role] = {"RR_here": round(rr, 3), "RR_06": round(float(row["RR"]), 3),
                                 "lagRR_here": round(lrr, 3), "lagRR_06": round(float(row["lagRR_2s"]), 3)}
save(fig, "08_crp_three.png")

# --- 9. One cross-recurrence plot up close, with the two envelopes along its sides ---------------------------------
xa, xb = series(team["window_id"])
m = int(60 * FS)
za, zb = zscore(xa)[:m], zscore(xb)[:m]               # z-scored over the whole window, first 60 s shown
rp = recurrence(xa, xb, RADIUS)[:m, :m]               # the whole window's plot, first 60 s shown
fig = plt.figure(figsize=(9, 9))
grid = fig.add_gridspec(2, 2, width_ratios=(1, 4), height_ratios=(1, 4), wspace=0.05, hspace=0.05)
ax = fig.add_subplot(grid[1, 1])
ii, jj = np.nonzero(rp)
ax.scatter(ii / FS, jj / FS, s=2, color="k", marker="s", lw=0)
ax.plot([0, m / FS], [0, m / FS], color="#0072B2", lw=0.8, alpha=0.6)
for off in (-band, band):
    ax.plot([max(0, -off) / FS, (m - max(0, off)) / FS], [max(0, off) / FS, (m - max(0, -off)) / FS],
            color="#0072B2", lw=0.8, ls="--")
ax.set(xlim=(0, m / FS), ylim=(0, m / FS), xlabel=f"{A}: time [s]")
ax.tick_params(labelleft=False)
top = fig.add_subplot(grid[0, 1], sharex=ax)
top.plot(np.arange(m) / FS, za, color="#0072B2")
top.set(ylabel=A)
top.tick_params(labelbottom=False)
left = fig.add_subplot(grid[1, 0], sharey=ax)
left.plot(zb, np.arange(m) / FS, color="#D55E00")
left.set(ylabel=f"{B}: time [s]", xlabel=B)
left.invert_xaxis()
span_s = (EMBED - 1) * DELAY / FS
fig.suptitle(f"A dot = A from time x and B from time y follow nearly the same course for {span_s:g} s\n"
             f"({EMBED} points {DELAY / FS:g} s apart, z-scored)", y=0.95)
save(fig, "09_crp_zoom.png")

# --- 10. Recurrence by lag, all sessions: roi_occ and its muscle control --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, roi in zip(axes, (ROI, f"{ROI}_emg")):
    folder = final_dir(roi)
    prof = pd.read_csv(folder / "profiles.csv")
    res = pd.read_csv(folder / "results.csv")
    prof = prof.merge(res.loc[res["kind"] == "real", ["uid", "role"]], on="uid")
    for role in ("teammates", "opponents", "solo", "baseline"):
        mean = prof[prof["role"] == role].groupby("lag_s")["RR"].mean()
        ax.plot(mean.index, mean.to_numpy(), color=ROLE_COLOUR[role], lw=1.6, label=role)
    ax.axvspan(-2, 2, color="0.9", lw=0)
    ax.set(xlabel="lag [s] (positive: B follows A)", title=roi)
axes[0].set_ylabel("recurrence [%]")
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle(f"Recurrence at each lag, mean over all windows ({SESSIONS}); grey = the ±2 s used for lagRR_2s")
save(fig, "10_lag_profiles.png")

# --- 11. Teammates - opponents per pair: the main ROI and its muscle control (main run) ---------------------------
rois = list(cfg.ROIS)                                 # all ROIs, for the spike figure (12)
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
qa["teammates_minus_opponents"] = {}
for ax, roi in zip(axes, (ROI, f"{ROI}_emg")):
    res = pd.read_csv(final_dir(roi) / "results.csv")
    res = res[(res["kind"] == "real") & res["role"].isin(["teammates", "opponents"])]
    per_pair = res.groupby(["session", "pair", "role"])["lagRR_2s"].mean().unstack().dropna()
    diff = (per_pair["teammates"] - per_pair["opponents"]).to_numpy()
    jitter = np.random.default_rng(97).uniform(-0.15, 0.15, len(diff))
    ax.scatter(jitter, diff, s=14, color=ROI_COLOUR[roi], alpha=0.6)
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    ax.errorbar(0.35, diff.mean(), yerr=1.96 * se, fmt="o", color="k", capsize=4)
    ax.axhline(0, color="k", lw=0.8)
    band = "-".join(f"{b:g}" for b in cfg.ROI_BANDS.get(roi, cfg.ALPHA_BAND))
    ax.set(xlim=(-0.5, 0.6), xticks=[],
           title=f"{roi} ({band} Hz, {run_label(roi)})\n{(diff > 0).sum()} of {len(diff)} pairs above 0; black: mean ± 95 % CI")
    qa["teammates_minus_opponents"][roi] = {"run": run_label(roi), "pairs": int(len(diff)),
                                            "mean": round(float(diff.mean()), 3),
                                            "share_positive": round(float((diff > 0).mean()), 2)}
axes[0].set_ylabel("teammates − opponents\n[percentage points of recurrence within ±2 s]")
fig.tight_layout()
save(fig, "11_teammates_minus_opponents.png")

# --- 12. QA: spike share per participant and ROI; bad time per window ----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": (3, 2)})
for k, roi in enumerate(rois):
    v = summaries.loc[summaries["roi"] == roi, "spike_percent"].to_numpy()
    jitter = np.random.default_rng(97).uniform(-0.15, 0.15, len(v))
    axes[0].scatter(k + jitter, v, s=14, color=ROI_COLOUR[roi])
axes[0].set_xticks(range(len(rois)), rois)
axes[0].set(ylabel="% of the recording marked BAD_spike", title="Spike rule: share removed per participant")
win_all = pd.read_csv(final_dir(ROI) / "windows.csv")
bad = np.maximum(win_all["bad_fraction_a"], win_all["bad_fraction_b"])
axes[1].hist(bad[bad > 0] * 100, bins=np.arange(0, 21, 1), color="0.4")
axes[1].set(xlabel="% bad time in the window (worse of the two)", ylabel="windows",
            title=f"{ROI}: {(bad > 0).sum()} of {len(bad)} windows have some bad time")
save(fig, "12_qa_spikes_bad_time.png")
qa["spike_percent"] = {roi: {"median": round(float(summaries.loc[summaries["roi"] == roi, "spike_percent"].median()), 2),
                             "max": round(float(summaries.loc[summaries["roi"] == roi, "spike_percent"].max()), 2),
                             "above_5": int((summaries.loc[summaries["roi"] == roi, "spike_percent"] > 5).sum())}
                       for roi in rois}
qa["windows_bad"] = {"n": int(len(bad)), "any_bad": int((bad > 0).sum()), "over_20_percent": int((bad > 0.2).sum())}
qa["interpolated"] = summaries.loc[summaries["interpolated"].notna(), ["subject", "roi", "interpolated"]] \
    .astype(str).values.tolist()

# --- 13. Embedding: delay (mutual information) and dimension (false nearest neighbours) -----------------------------
emb = pd.read_csv(cfg.CRQA_ROOT / f"final_{SUFFIX}_{ROI}_s02-09" / "embedding_check.csv")   # scripts/embedding_check.R
delays = emb.drop_duplicates(["session", "window_id"])["delay_s"]
fnn = emb.groupby("m")["fnn_percent"].quantile([0.25, 0.5, 0.75]).unstack()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": (2, 3)})
axes[0].hist(delays, bins=np.arange(0.05, delays.max() + 0.15, 0.1), color="0.4")
axes[0].axvline(DELAY / FS, color="#D55E00", lw=1.5)
axes[0].set(xlabel="first minimum of the mutual information [s]", ylabel="windows",
            title=f"Delay: median {delays.median():g} s ({len(delays)} windows)")
axes[1].fill_between(fnn.index, fnn[0.25], fnn[0.75], color="#0072B2", alpha=0.25, lw=0)
axes[1].plot(fnn.index, fnn[0.5], "o-", color="#0072B2")
axes[1].axvline(EMBED, color="#D55E00", lw=1.5)
for m_, v in fnn[0.5].items():
    axes[1].text(m_, v + 4, f"{v:.0f} %", ha="center", fontsize=9)
axes[1].set(xlabel="embedding dimension m", ylabel="false nearest neighbours [%]", ylim=(0, 108),
            title="Dimension: false neighbours stop falling at m = 4")
save(fig, "13_embedding.png")
qa["embedding"] = {"delay_median_s": float(delays.median()), "fnn_median_percent": fnn[0.5].round(1).to_dict()}

# --- 14. Tapping: how fast and how much together, per role ----------------------------------------------------------
taps = pd.read_csv(cfg.CRQA_ROOT / f"final_{SUFFIX}_{ROI}_s02-09" / "taps.csv")             # scripts/tap_rates.py
taps = taps.merge(win_all[["session", "pair", "condition", "round", "trial", "role"]],
                  on=["session", "pair", "condition", "round", "trial"])
order = ["teammates", "opponents", "solo"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, col, label in ((axes[0], "tap_rate_pair", "presses per second (mean of the two)"),
                       (axes[1], "tap_sync", "tap synchrony (correlation of 1 s press counts)")):
    data = [taps.loc[taps["role"] == r, col].dropna() for r in order]
    parts = ax.boxplot(data, tick_labels=order, patch_artist=True, widths=0.5, showfliers=False)
    for patch, r in zip(parts["boxes"], order):
        patch.set(facecolor=ROLE_COLOUR[r], alpha=0.6)
    ax.set(ylabel=label)
axes[0].set_title("Everyone taps about equally fast")
axes[1].set_title("Teammates tap at the same moments")
save(fig, "14_tapping.png")
qa["tapping"] = taps.groupby("role")[["tap_rate_pair", "tap_sync"]].mean().round(3).to_dict()

# --- Numbers for the results slides: per session, and the statistics of 08_stats.R ----------------------------------
qa["per_session"] = {}
qa["stats"] = {}
for roi in (ROI, f"{ROI}_emg"):
    res = pd.read_csv(final_dir(roi) / "results.csv")
    res = res[(res["kind"] == "real") & res["role"].isin(["teammates", "opponents"])]
    per_pair = res.groupby(["session", "pair", "role"])["lagRR_2s"].mean().unstack().dropna()
    diff = (per_pair["teammates"] - per_pair["opponents"]).groupby("session")
    qa["per_session"][roi] = {s: {"pairs": int(d.size), "mean": round(float(d.mean()), 3),
                                  "share_positive": round(float((d > 0).mean()), 2)} for s, d in diff}
    stats_file = final_dir(roi) / "summary" / "stats.csv"
    if stats_file.exists():
        qa["stats"][roi] = pd.read_csv(stats_file).drop(columns="run").round(4).to_dict("records")

(OUT / "qa_numbers.json").write_text(json.dumps(qa, indent=1, default=str))
print(json.dumps({k: v for k, v in qa.items() if k != "interpolated"}, indent=1, default=str))
