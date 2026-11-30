"""Tapping in every cRQA window: how fast the two people pressed, and how much their pressing went together.

A movement control for the cRQA results: if teammates press at the same moments, their muscles (and the 20-40 Hz
control band) move together too. For every pair x trial window of a cRQA run:
- tap_rate_a, tap_rate_b: button presses per second of each person in the window ("press" events of the behaviour
  files with value left or right: a button going down; "none" is a release);
- tap_rate_pair: the mean of the two;
- tap_sync: Pearson correlation of the two people's press counts in 1 s bins over the window (NaN if one person
  never pressed).
The motor baseline has no button presses (bubbles are touched), so its values are NaN.

Output: <run folder>/taps.csv (stays on UCloud), summary printed.

Usage (on UCloud, in the riseup_roi folder):
    uv run python python/Yoav/scripts/tap_rates.py final_10hz_roi_occ_s02-09
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402  (also puts rt_bids on the path)
import rt_bids  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "final_10hz_roi_occ_s02-09"
BIN_S = 1.0                                         # bin width for tap_sync [s]

windows = pd.read_csv(cfg.CRQA_ROOT / RUN / "windows.csv")
rows = []
for session, ws in windows.groupby("session"):
    events = rt_bids.session_events(cfg.BIDS_ROOT, session)
    taps = events[(events["trial_type"] == "press") & events["value"].isin(["left", "right"])]
    onsets = {p: np.sort(g["onset"].to_numpy()) for p, g in taps.groupby("participant_id")}   # session time [s]
    for w in ws.itertuples():
        edges = np.arange(w.start, w.end + 1e-9, BIN_S)
        ta = onsets.get(w.participant_a, np.array([]))
        tb = onsets.get(w.participant_b, np.array([]))
        ta, tb = ta[(ta >= w.start) & (ta < w.end)], tb[(tb >= w.start) & (tb < w.end)]
        ca, cb = np.histogram(ta, edges)[0], np.histogram(tb, edges)[0]
        sync = np.corrcoef(ca, cb)[0, 1] if ca.std() > 0 and cb.std() > 0 else np.nan
        duration = w.end - w.start
        rows.append({"session": session, "pair": w.pair, "condition": w.condition, "round": w.round,
                     "trial": w.trial, "tap_rate_a": len(ta) / duration, "tap_rate_b": len(tb) / duration,
                     "tap_sync": sync})
    print(session, "done", flush=True)

t = pd.DataFrame(rows)
t.loc[t["condition"] == "motor_baseline", ["tap_rate_a", "tap_rate_b", "tap_sync"]] = np.nan
t["tap_rate_pair"] = (t["tap_rate_a"] + t["tap_rate_b"]) / 2
t.to_csv(cfg.CRQA_ROOT / RUN / "taps.csv", index=False)

t = t.merge(windows[["session", "pair", "condition", "round", "trial", "role"]],
            on=["session", "pair", "condition", "round", "trial"])
print("\nmean per role (taps per second; tap_sync = correlation of 1 s press counts):")
print(t.groupby("role")[["tap_rate_pair", "tap_sync"]].agg(["mean", "std"]).round(3).to_string())
print("saved", cfg.CRQA_ROOT / RUN / "taps.csv")
