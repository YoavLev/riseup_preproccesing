"""Numbers per component of the visual localizer ICA (04a_localizer_ica), to choose the occipital alpha component.
Input for component_candidates.py. Prints/saves only aggregate numbers.

Usage (on UCloud, in riseup_preproccesing, after 04a_localizer_ica for every participant of the session):
    uv run python python/Yoav/scripts/component_scores.py session03
Saves <OUT_ROOT>/component_scores/<session>_visual_ica.csv

Per component. The spectrum is the component's time course on the clean data in the localizer window (the
instruction video, start and length from <sub>_localizer_ica_info.csv of 04a; bad stretches left out): the data the
ICA was fitted on, with nobody playing. Welch, 2 s windows (0.5 Hz resolution), 1-40 Hz.
- alpha_db / alpha_hz: the alpha peak: largest value in ALPHA_BAND (8-12 Hz) above the flank line, and its
  frequency. Flank line = straight line in log-log through the spectrum's mean in the ALPHA_FLANKS bands
  (6-7 and 13-14 Hz), just below and above the band.
- peak_inside: that maximum is a local maximum inside the band (higher than both neighbours), not at its edge.
- slope_20_40: log-log slope of the spectrum from 20 to 40 Hz; brain is clearly negative (about -1 to -2),
  muscle is flat or rising (> about -0.5).
- game_alpha_db / game_slope_20_40: the same on the game trials (joint + individual), for information only.
- posterior_share: share of the squared map weights in the posterior electrodes (POSTERIOR in config.py);
  top3: the three strongest electrodes.
- ICLabel: most likely class and its probability (whole recording; rough here: ICLabel expects 1-100 Hz).
"""
import re
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python/Yoav, for config
import config as cfg  # noqa: E402

mne.set_log_level("error")


def flank_line(freqs, db):
    """Reference of the alpha peak, in dB: the straight line (log-log) through the spectrum's mean in the two
    ALPHA_FLANKS bands just below and above the alpha band."""
    (lo1, lo2), (hi1, hi2) = cfg.ALPHA_FLANKS
    below, above = (freqs >= lo1) & (freqs <= lo2), (freqs >= hi1) & (freqs <= hi2)
    x1, y1 = np.log10(freqs[below]).mean(), db[below].mean()
    x2, y2 = np.log10(freqs[above]).mean(), db[above].mean()
    return y1 + (y2 - y1) * (np.log10(freqs) - x1) / (x2 - x1)


def localizer_raw(sub, raw):
    """The clean data cut to the localizer window of 04a (times in s from the start of the data)."""
    info = pd.read_csv(cfg.out_dir(sub) / f"{sub}_localizer_ica_info.csv").iloc[0]
    x = raw.copy().crop(float(info.start_s), float(info.start_s + info.duration_s))
    x.annotations.delete(np.where(x.annotations.description == "BAD_break")[0])  # the video lies in a break
    return x


def game_raw(raw):
    """The clean data with everything outside the joint and individual trials annotated BAD_notgame."""
    ann = raw.annotations
    offset = raw.first_time if ann.orig_time is not None else 0.0
    spans = []
    for description, onset in zip(ann.description, ann.onset):
        m = re.match(r"TRIAL_START/((joint|individual)/.*)", description)
        if m:
            spans.append((onset - offset, ann.onset[ann.description == "TRIAL_END/" + m.group(1)][0] - offset))
    onsets, durations, t = [], [], 0.0
    for start, end in sorted(spans):
        if start > t:
            onsets.append(t); durations.append(start - t)
        t = max(t, end)
    onsets.append(t); durations.append(raw.times[-1] - t)
    x = raw.copy()
    x.set_annotations(x.annotations + mne.Annotations(np.array(onsets) + offset, durations, "BAD_notgame",
                                                      orig_time=ann.orig_time))
    return x


def spectrum_numbers(sources):
    """alpha_db, alpha_hz, peak_inside, slope_20_40 for every component (rows of the table)."""
    psd = sources.compute_psd(method="welch", fmin=1, fmax=40, n_fft=1000, n_overlap=0, picks="all",
                              reject_by_annotation=True)
    freqs, db = psd.freqs, 10 * np.log10(psd.get_data())   # components x freqs, dB
    band = np.where((freqs >= cfg.ALPHA_BAND[0]) & (freqs <= cfg.ALPHA_BAND[1]))[0]
    high = (freqs >= 20) & (freqs <= 40)
    rows = []
    for row in db:
        above = row - flank_line(freqs, row)
        i = band[np.argmax(above[band])]
        inside = band[0] < i < band[-1] and above[i] > above[i - 1] and above[i] > above[i + 1]
        rows.append({"alpha_db": above[i], "alpha_hz": freqs[i], "peak_inside": bool(inside),
                     "slope_20_40": np.polyfit(np.log10(freqs[high]), row[high] / 10, 1)[0]})  # log10 power/log10 Hz
    return pd.DataFrame(rows)


def scores(sub):
    out_dir = cfg.out_dir(sub)
    raw = mne.io.read_raw(out_dir / f"{sub}_clean_raw.fif", preload=True)
    ica = mne.preprocessing.read_ica(out_dir / f"{sub}_visual_localizer_ica.fif")

    from mne_icalabel import label_components  # expects average reference: the data are average-referenced
    labels = label_components(raw, ica, method="iclabel")

    table = spectrum_numbers(ica.get_sources(localizer_raw(sub, raw)))
    game = spectrum_numbers(ica.get_sources(game_raw(raw)))
    table["game_alpha_db"] = game["alpha_db"]
    table["game_slope_20_40"] = game["slope_20_40"]

    maps = ica.get_components() ** 2
    maps = maps / maps.sum(axis=0)
    names = ica.info["ch_names"]
    table["posterior_share"] = maps[[names.index(c) for c in cfg.POSTERIOR]].sum(axis=0)
    table["top3"] = [" ".join(names[i] for i in np.argsort(maps[:, k])[::-1][:3]) for k in range(maps.shape[1])]
    table["iclabel"] = labels["labels"]
    table["iclabel_p"] = labels["y_pred_proba"]
    table.insert(0, "component", range(ica.n_components_))
    table.insert(0, "subject", sub)
    print(sub, "ok", flush=True)
    return table


if __name__ == "__main__":
    session = sys.argv[1]
    result = pd.concat([scores(s) for s in cfg.session_subjects(session)])
    out = cfg.OUT_ROOT / "component_scores" / f"{session}_visual_ica.csv"
    out.parent.mkdir(exist_ok=True)
    result.round(3).to_csv(out, index=False)
    print("saved", out)
