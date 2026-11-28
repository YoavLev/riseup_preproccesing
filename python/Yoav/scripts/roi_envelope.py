"""Envelope of a channel ROI (ROIS in config.py), for every participant of a session: the ROI alternative to
04_spatial_filter's ICA component (same band-pass, Hilbert envelope and 25 Hz, so 05/06 treat both alike).

Steps per participant, on the clean data (03_clean, average reference, bad channels interpolated):
1. mean of the ROI channels (one signal);
2. band-pass: ALPHA_BAND (8-12 Hz), or the ROI's band in ROI_BANDS (muscle control: 20-40 Hz), with narrow slopes
   (SPATIAL_FILTER_TRANSITION, 1 Hz), as 04;
3. Hilbert envelope; 4. resample to ENVELOPE_SFREQ (25 Hz). Annotations (trials, BAD_) are kept;
5. spikes: samples above SPIKE_X_MEDIAN x the median (whole envelope), widened by SPIKE_PAD_S, are replaced by a
   straight line between the good values around them and annotated BAD_spike.
Interpolated ROI channels and the spike time are listed in the summary.

Saves <sub>/<sub>_<roi>_envelope_raw.fif and <OUT_ROOT>/roi_envelopes/<session>_<roi>.csv (summary).

Usage (on UCloud, in the riseup_roi worktree):
    uv run python python/Yoav/scripts/roi_envelope.py session03 roi_o   (or roi_op, roi_o_emg)
"""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402

mne.set_log_level("error")
SESSION, ROI = sys.argv[1], sys.argv[2]
CHANNELS = cfg.ROIS[ROI]

rows = []
for sub in cfg.session_subjects(SESSION):
    path = cfg.out_dir(sub) / f"{sub}_clean_raw.fif"
    if not path.exists():
        print(f"{sub}: no clean data, skipped")
        continue
    raw = mne.io.read_raw(path, preload=True)
    # 1. mean of the ROI channels, as a one-channel Raw with the same first sample and events
    x = raw.get_data(picks=CHANNELS).mean(axis=0, keepdims=True)
    info = mne.create_info([ROI], raw.info["sfreq"], ch_types="misc")
    sig = mne.io.RawArray(x, info, first_samp=raw.first_samp, verbose="error")
    sig.set_meas_date(raw.info["meas_date"])
    sig.set_annotations(raw.annotations)
    # 2. band-pass, 3. envelope, 4. 25 Hz (as 04)
    band = cfg.ROI_BANDS.get(ROI, cfg.ALPHA_BAND)
    sig.filter(*band, picks="all",
               l_trans_bandwidth=cfg.SPATIAL_FILTER_TRANSITION, h_trans_bandwidth=cfg.SPATIAL_FILTER_TRANSITION)
    sig.apply_hilbert(envelope=True, picks="all")
    sig.resample(cfg.ENVELOPE_SFREQ)
    # 5. spikes: replaced by a straight line, annotated BAD_spike
    env = sig.get_data()[0]
    spike = env > cfg.SPIKE_X_MEDIAN * np.median(env)
    pad = int(round(cfg.SPIKE_PAD_S * sig.info["sfreq"]))
    spike = np.convolve(spike, np.ones(2 * pad + 1), mode="same") > 0      # widen by SPIKE_PAD_S on each side
    if spike.any():
        good = np.where(~spike)[0]
        env[spike] = np.interp(np.where(spike)[0], good, env[good])
        sig._data[0] = env
        edges = np.diff(np.r_[0, spike.astype(int), 0])
        starts, stops = np.where(edges == 1)[0], np.where(edges == -1)[0]
        offset = sig.first_time if sig.annotations.orig_time is not None else 0.0
        sig.set_annotations(sig.annotations + mne.Annotations(offset + starts / sig.info["sfreq"],
                                                              (stops - starts) / sig.info["sfreq"], "BAD_spike",
                                                              orig_time=sig.annotations.orig_time))
    spike_s = spike.sum() / sig.info["sfreq"]
    sig.save(cfg.out_dir(sub) / f"{sub}_{ROI}_envelope_raw.fif", overwrite=True)
    # which ROI channels were interpolated in 01 (marked bad in the prepared data's history)
    prep_bads = pd.read_csv(cfg.out_dir(sub) / f"{sub}_ica_info.csv").iloc[0].get("bad_channels", "")
    interpolated = [c for c in CHANNELS if isinstance(prep_bads, str) and c in prep_bads.split()]
    rows.append({"subject": sub, "roi": ROI, "channels": " ".join(CHANNELS), "interpolated": " ".join(interpolated),
                 "band_hz": f"{band[0]:g}-{band[1]:g}", "spike_s": round(spike_s, 1),
                 "spike_percent": round(100 * spike.mean(), 2), "n_samples": sig.n_times, "sfreq": sig.info["sfreq"]})
    print(f"{sub}: {ROI} ({' '.join(CHANNELS)}, {band[0]:g}-{band[1]:g} Hz) -> {sig.n_times} samples at "
          f"{sig.info['sfreq']:g} Hz; spikes {spike_s:.1f} s"
          + (f"; interpolated: {' '.join(interpolated)}" if interpolated else ""), flush=True)

out = cfg.OUT_ROOT / "roi_envelopes"
out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / f"{SESSION}_{ROI}.csv", index=False)
print("saved", out / f"{SESSION}_{ROI}.csv")
