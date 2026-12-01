"""Thesis figures and table numbers for the Results (main analysis: roi_occ, m = 4, sessions 02-09).

Figures are styled for print: no titles inside plots, panel letters, 16 cm wide, saved as PNG (for slides) and PDF
(vector, for the thesis). Each figure type has a precedent in the papers of notes/papers:
  R1 per-pair teammates - opponents       (Zamm et al. 2021, Fig 7: one value per dyad)
  R2 recurrence by lag per role           (Coco et al. 2021, Fig 3: diagonal cross-recurrence profile)
  R3 coupling per role and null model     (Zamm et al. 2021, Figs 2 and 7: means per condition, observed vs surrogate)
  R4 tapping and coupling, one dot per pair (Zamm et al. 2021, Figs 3 and 5: behaviour vs neural measure per dyad)
  S1 estimates of the role effect across tests (no precedent; tables are the precedent: Scheurich et al. 2019)
Table numbers (08_stats.R results, robustness, per session, Solo contrasts) go to results_numbers.json.

Output: <OUT_ROOT>/roi_review/results_figures/ (figures and aggregate numbers only)

Usage (on UCloud, in the riseup_roi folder):
    uv run python python/Yoav/scripts/results_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402

RUNS = {"roi_occ": "final_10hz_roi_occ_m4_s02-09", "roi_occ_emg": "final_10hz_roi_occ_emg_m4_s02-09"}
RUNS_M1 = {"roi_occ": "final_10hz_roi_occ_s02-09", "roi_occ_emg": "final_10hz_roi_occ_emg_s02-09"}
LABEL = {"roi_occ": "Parieto-occipital alpha (8–12 Hz)", "roi_occ_emg": "Control: same electrodes, 20–40 Hz"}
OUT = cfg.OUT_ROOT / "roi_review" / "results_figures"
OUT.mkdir(parents=True, exist_ok=True)
ROLE_COLOUR = {"teammates": "#0072B2", "opponents": "#D55E00", "solo": "#E69F00", "baseline": "#999999",
               "surrogate": "#555555", "non-partner": "#555555"}
WIDTH = 16 / 2.54                                     # 16 cm, the text width of an A4 thesis page
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
YLABEL = "Recurrence within ±2 s [%]"
DLABEL = "Teammates − opponents\n[percentage points]"
num = {}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)


def letter(ax, text):
    ax.text(-0.14, 1.04, text, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return m, m - h, m + h


def per_pair(res, roles):
    """Mean lagRR_2s per pair (session + pair) and role, real windows only."""
    r = res[(res["kind"] == "real") & res["role"].isin(roles)]
    return r.groupby(["session", "pair", "role"])["lagRR_2s"].mean().unstack()


def contrast(wide, a, b):
    d = (wide[a] - wide[b]).dropna()
    m, lo, hi = mean_ci(d)
    return {"pairs": int(len(d)), "mean": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3),
            "share_positive": round(float((d > 0).mean()), 3), "d_z": round(float(d.mean() / d.std(ddof=1)), 3),
            "sign_p": float(stats.binomtest(int((d > 0).sum()), len(d)).pvalue)}


res = {roi: pd.read_csv(cfg.CRQA_ROOT / run / "results.csv") for roi, run in RUNS.items()}
wide = {roi: per_pair(r, ["teammates", "opponents", "solo", "baseline"]) for roi, r in res.items()}

# --- R1. Teammates - opponents per pair -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
for ax, (k, roi) in zip(axes, enumerate(RUNS)):
    d = (wide[roi]["teammates"] - wide[roi]["opponents"]).dropna().to_numpy()
    jit = np.random.default_rng(97).uniform(-0.18, 0.18, len(d))
    ax.scatter(jit, d, s=9, color=ROLE_COLOUR["teammates"] if k == 0 else "0.5", alpha=0.6, lw=0)
    m, lo, hi = mean_ci(d)
    ax.errorbar(0.42, m, yerr=[[m - lo], [hi - m]], fmt="o", color="k", ms=4, capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xlim=(-0.45, 0.65), xticks=[], xlabel=LABEL[roi])
    ax.set_ylabel(DLABEL if k == 0 else "")
    letter(ax, "ab"[k])
    num.setdefault("R1", {})[roi] = contrast(wide[roi], "teammates", "opponents")
fig.tight_layout()
save(fig, "R1_teammates_minus_opponents")

# --- R2. Recurrence by lag per role (mean over pairs, 95 % CI for teammates and opponents) ---------------------------
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharex=True)
for ax, (k, (roi, run)) in zip(axes, enumerate(RUNS.items())):
    prof = pd.read_csv(cfg.CRQA_ROOT / run / "profiles.csv")
    prof = prof.merge(res[roi].loc[res[roi]["kind"] == "real", ["uid", "role", "session", "pair"]], on="uid")
    pp = prof.groupby(["role", "session", "pair", "lag_s"])["RR"].mean().reset_index()   # one profile per pair
    ax.axvspan(-2, 2, color="0.92", lw=0)
    for role in ("baseline", "solo", "opponents", "teammates"):
        g = pp[pp["role"] == role].groupby("lag_s")["RR"]
        m, se, n = g.mean(), g.std(ddof=1), g.count()
        ax.plot(m.index, m, color=ROLE_COLOUR[role], lw=1.3 if role in ("teammates", "opponents") else 0.9,
                label=role)
        if role in ("teammates", "opponents"):
            h = stats.t.ppf(0.975, n - 1) * se / np.sqrt(n)
            ax.fill_between(m.index, m - h, m + h, color=ROLE_COLOUR[role], alpha=0.2, lw=0)
    ax.set(xlabel="Lag [s] (positive: B follows A)", ylabel="Recurrence at each lag [%]" if k == 0 else "",
           xlim=(-10, 10))
    ax.set_title(LABEL[roi], loc="left", fontsize=8)
    letter(ax, "ab"[k])
handles, labels = axes[0].get_legend_handles_labels()
order_l = [labels.index(r) for r in ("teammates", "opponents", "solo", "baseline")]
fig.legend([handles[i] for i in order_l], ["Teammates", "Opponents", "Solo", "Motor baseline"], frameon=False,
           ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "R2_lag_profiles")

# --- R3. Coupling per role and null models (alpha) --------------------------------------------------------------
roi = "roi_occ"
w = wide[roi].copy()
sur = res[roi][res[roi]["kind"] == "surrogate"].groupby(["session", "pair"])["lagRR_2s"].mean()
w["surrogate"] = sur
np_ = pd.read_csv(cfg.CRQA_ROOT / RUNS[roi] / "nonpartner.csv")
person = pd.concat([np_[["participant_a", "lagRR_2s"]].rename(columns={"participant_a": "p"}),
                    np_[["participant_b", "lagRR_2s"]].rename(columns={"participant_b": "p"})])
ref = person.groupby("p")["lagRR_2s"].mean()
pairs = w.reset_index()["pair"].str.split("_", expand=True)
w["non-partner"] = ((ref.reindex(pairs[0]).to_numpy() + ref.reindex(pairs[1]).to_numpy()) / 2)
order = ["teammates", "opponents", "surrogate", "non-partner", "solo", "baseline"]
fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
num["R3"] = {}
for i, role in enumerate(order):
    v = w[role].dropna().to_numpy()
    jit = np.random.default_rng(i).uniform(-0.2, 0.2, len(v))
    ax.scatter(i + jit, v, s=5, color=ROLE_COLOUR[role], alpha=0.35, lw=0)
    m, lo, hi = mean_ci(v)
    ax.errorbar(i + 0.33, m, yerr=[[m - lo], [hi - m]], fmt="o", color="k", ms=4, capsize=3)
    num["R3"][role] = {"pairs": int(len(v)), "mean": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
ax.axvline(1.5, color="0.8", lw=0.6, ls=":")
ax.axvline(3.5, color="0.8", lw=0.6, ls=":")
ax.set_xticks(range(len(order)), ["Teammates", "Opponents", "Surrogate\n(other block)", "Non-partner\n(other session)",
                                  "Solo", "Motor\nbaseline"])
ax.set(ylabel=YLABEL)
lo_y, hi_y = np.nanpercentile(w[order].to_numpy(), [1, 99])
ax.set_ylim(lo_y - 0.3, hi_y + 0.3)
fig.tight_layout()
save(fig, "R3_roles_and_nulls")
num["solo"] = {roi_: {"teammates - solo": contrast(wide[roi_], "teammates", "solo"),
                      "opponents - solo": contrast(wide[roi_], "opponents", "solo")} for roi_ in RUNS}

# --- R4. Tapping and coupling -------------------------------------------------------------------------------------
taps = pd.read_csv(cfg.CRQA_ROOT / RUNS_M1["roi_occ"] / "taps.csv")        # scripts/tap_rates.py (same windows)
win = pd.read_csv(cfg.CRQA_ROOT / RUNS["roi_occ"] / "windows.csv")
taps = taps.merge(win[["session", "pair", "condition", "round", "trial", "role"]],
                  on=["session", "pair", "condition", "round", "trial"])
tap_pp = taps[taps["role"].isin(["teammates", "opponents"])].groupby(["session", "pair", "role"])["tap_sync"].mean().unstack()
d_tap = (tap_pp["teammates"] - tap_pp["opponents"]).dropna()
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), gridspec_kw={"width_ratios": (1, 1.15, 1.15)})
roles3 = ["teammates", "opponents", "solo"]
data = [taps.loc[taps["role"] == r, "tap_sync"].dropna() for r in roles3]
bp = axes[0].boxplot(data, tick_labels=["Team-\nmates", "Oppo-\nnents", "Solo"], patch_artist=True, widths=0.55,
                     showfliers=False, medianprops={"color": "k"})
for patch, r in zip(bp["boxes"], roles3):
    patch.set(facecolor=ROLE_COLOUR[r], alpha=0.6)
axes[0].set_ylabel("Tap synchrony\n(correlation of 1 s press counts)")
letter(axes[0], "a")
num["R4"] = {"tap_sync_mean": {r: round(float(v.mean()), 3) for r, v in zip(roles3, data)}}
for ax, (k, roi_) in zip(axes[1:], enumerate(RUNS)):
    d_rr = (wide[roi_]["teammates"] - wide[roi_]["opponents"]).dropna()
    both = pd.concat([d_tap.rename("tap"), d_rr.rename("rr")], axis=1).dropna()
    ax.scatter(both["tap"], both["rr"], s=9, color=ROLE_COLOUR["teammates"] if k == 0 else "0.5", alpha=0.7, lw=0)
    fit = stats.linregress(both["tap"], both["rr"])
    xs = np.linspace(both["tap"].min(), both["tap"].max(), 10)
    ax.plot(xs, fit.intercept + fit.slope * xs, color="k", lw=0.8)
    ax.axhline(0, color="0.7", lw=0.5)
    ax.set(xlabel="Δ tap synchrony\n(teammates − opponents)", ylabel=DLABEL if k == 0 else "")
    ax.set_title(["Alpha (8–12 Hz)", "Control (20–40 Hz)"][k], loc="left", fontsize=8)
    letter(ax, "bc"[k])
    r, p = stats.pearsonr(both["tap"], both["rr"])
    rho, p_rho = stats.spearmanr(both["tap"], both["rr"])      # rank correlation: not driven by a few extreme pairs
    num["R4"][roi_] = {"pairs": int(len(both)), "r": round(float(r), 3), "p": float(p),
                       "spearman_rho": round(float(rho), 3), "spearman_p": float(p_rho)}
fig.tight_layout()
save(fig, "R4_tapping")

# --- Table numbers: 08_stats.R results, robustness, per session -------------------------------------------------------
def stats_rows(run):
    f = cfg.CRQA_ROOT / run / "summary" / "stats.csv"
    return pd.read_csv(f).drop(columns="run").to_dict("records") if f.exists() else []


num["stats"] = {roi_: stats_rows(run) for roi_, run in RUNS.items()}
num["stats_m1"] = {roi_: stats_rows(run) for roi_, run in RUNS_M1.items()}
num["maxbad"] = {}
for roi_, run in RUNS.items():
    f = cfg.CRQA_ROOT / run / "summary_maxbad0.1" / "contrasts.csv"
    if f.exists():
        c = pd.read_csv(f)
        c = c[(c["contrast"] == "teammates - opponents") & (c["measure"] == "lagRR_2s")].iloc[0]
        num["maxbad"][roi_] = {k: (float(c[k]) if k != "n_pairs" else int(c[k]))
                               for k in ("n_pairs", "mean", "lo", "hi", "share_positive", "wilcoxon_p")}
num["per_session"] = {}
for roi_ in RUNS:
    d = (wide[roi_]["teammates"] - wide[roi_]["opponents"]).dropna()
    num["per_session"][roi_] = {s: {"pairs": int(g.size), "mean": round(float(g.mean()), 3),
                                    "share_positive": round(float((g > 0).mean()), 2)}
                                for s, g in d.groupby(level="session")}

# --- S1. Estimates of the role effect across tests (supplementary; no precedent in the papers) ------------------------
rows = []
for roi_ in RUNS:
    st = pd.DataFrame(num["stats"][roi_])
    def pick(part, what):
        r = st[(st["part"] == part) & (st["what"] == what)]
        return r.iloc[0] if len(r) else None
    for name, part, what in (("Within-pair contrast", "1 within-pair", "teammates - opponents"),
                             ("Mixed model", "3 mixed model", "teammates - opponents"),
                             ("+ tap rate and synchrony", "4 tapping", "role with tap rate + tap synchrony"),
                             ("Other blocks only", "6 blinded", "teammates - opponents in other blocks"),
                             ("Blinded blocks only", "6 blinded", "teammates - opponents in blinded blocks"),
                             ("Teammates − non-partner", "5 non-partner", "teammates - non-partner"),
                             ("Opponents − non-partner", "5 non-partner", "opponents - non-partner")):
        r = pick(part, what)
        if r is not None:
            rows.append((roi_, name, r["estimate"], r["lo"], r["hi"]))
est = pd.DataFrame(rows, columns=["roi", "name", "estimate", "lo", "hi"])
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
for ax, (k, roi_) in zip(axes, enumerate(RUNS)):
    e = est[est["roi"] == roi_].reset_index(drop=True)
    y = np.arange(len(e))[::-1]
    ax.errorbar(e["estimate"], y, xerr=[e["estimate"] - e["lo"], e["hi"] - e["estimate"]], fmt="o", ms=3.5,
                color=ROLE_COLOUR["teammates"] if k == 0 else "0.4", capsize=2, lw=1)
    ax.axvline(0, color="k", lw=0.6)
    ax.set(yticks=y, yticklabels=e["name"], xlabel="Effect [percentage points]")
    ax.set_title(LABEL[roi_], loc="left", fontsize=8)
    letter(ax, "ab"[k])
fig.tight_layout()
save(fig, "S1_estimates")

(OUT / "results_numbers.json").write_text(json.dumps(num, indent=1, default=str).replace("NaN", "null"))
print(json.dumps({k: v for k, v in num.items() if k not in ("stats", "stats_m1")}, indent=1, default=str))
