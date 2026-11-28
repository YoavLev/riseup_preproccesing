"""Alpha envelope of a channel ROI (ROIS in config.py), for every participant of a session: the ROI alternative
to 04_spatial_filter's ICA component (same band-pass, Hilbert envelope and 25 Hz, so 05/06 treat both alike).

Steps per participant, on the clean data (03_clean, average reference, bad channels interpolated):
1. mean of the ROI channels (one signal);
2. band-pass ALPHA_BAND (8-12 Hz) with narrow slopes (SPATIAL_FILTER_TRANSITION, 1 Hz), as 04;
3. Hilbert envelope; 4. resample to ENVELOPE_SFREQ (25 Hz). Annotations (trials, BAD_) are kept.
Interpolated ROI channels are listed in the summary (they are rebuilt from their neighbours).

Saves <sub>/<sub>_<roi>_alpha_envelope_raw.fif and <OUT_ROOT>/roi_envelopes/<session>_<roi>.csv (summary).

Usage (on UCloud, in the riseup_roi worktree):
    uv run python python/Yoav/scripts/roi_envelope.py session03 roi_o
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
    sig.filter(*cfg.ALPHA_BAND, picks="all",
               l_trans_bandwidth=cfg.SPATIAL_FILTER_TRANSITION, h_trans_bandwidth=cfg.SPATIAL_FILTER_TRANSITION)
    sig.apply_hilbert(envelope=True, picks="all")
    sig.resample(cfg.ENVELOPE_SFREQ)
    sig.save(cfg.out_dir(sub) / f"{sub}_{ROI}_alpha_envelope_raw.fif", overwrite=True)
    # which ROI channels were interpolated in 01 (marked bad in the prepared data's history)
    prep_bads = pd.read_csv(cfg.out_dir(sub) / f"{sub}_ica_info.csv").iloc[0].get("bad_channels", "")
    interpolated = [c for c in CHANNELS if isinstance(prep_bads, str) and c in prep_bads.split()]
    rows.append({"subject": sub, "roi": ROI, "channels": " ".join(CHANNELS), "interpolated": " ".join(interpolated),
                 "n_samples": sig.n_times, "sfreq": sig.info["sfreq"]})
    print(f"{sub}: {ROI} ({' '.join(CHANNELS)}) -> {sig.n_times} samples at {sig.info['sfreq']:g} Hz"
          + (f"; interpolated: {' '.join(interpolated)}" if interpolated else ""), flush=True)

out = cfg.OUT_ROOT / "roi_envelopes"
out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / f"{SESSION}_{ROI}.csv", index=False)
print("saved", out / f"{SESSION}_{ROI}.csv")
