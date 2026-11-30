"""Team arrangement and blinded flag of every Team block, for 08_stats.R (part 6).

Blinded: players were not told who was on their team (one block per session in sessions 02-09). Arrangement: how the
Solo ranks were split into teams (HL = 1 2 3 vs 4 5 6, B1 = 1 4 5 vs 2 3 6, B2 = 1 4 6 vs 2 3 5, B3 = 1 3 6 vs 2 4 5).
Read from the dataset's derivatives/rt-data/blocks.parquet (the inferred arrangement where there is one, else the
recorded one). Only these block-level columns are saved; the table's free-text notes are not.

Output: <CRQA_ROOT>/blinded_blocks.csv (session, round, blinded, arrangement)

Usage (on UCloud, in the riseup_roi folder):
    uv run python python/Yoav/scripts/blinded_blocks.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402

blocks = pd.read_parquet(cfg.BIDS_ROOT / "derivatives" / "rt-data" / "blocks.parquet")
out = pd.DataFrame({
    "session": blocks["session_id"].map(lambda i: f"session{int(i):02d}"),
    "round": blocks["round"].astype(int),
    "blinded": blocks["blinded"].astype(bool),
    "arrangement": blocks["arrangement_inferred"].fillna(blocks["arrangement_recorded"]),
})
out.to_csv(cfg.CRQA_ROOT / "blinded_blocks.csv", index=False)
print(out.to_string(index=False))
print("saved", cfg.CRQA_ROOT / "blinded_blocks.csv")
