"""
5_example_beats.py   - one healthy and one ERV beat of the database, side by side for the slides

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic). [AI]

  - ERV beat: from ERV_RECORD (a record of the ERV group).
  - Healthy beat: from HEALTHY_RECORD, or, if None, from a record whose only diagnosis is sinus rhythm
    (SR), with the same sex and the closest age as the ERV record.
  - Of each record the most typical beat is taken: the beat closest to the median beat of the record.
  - Both pictures: the same lead, the same time window around R, the same scale, no text and no
    markings, drift removed (decomposition.remove_baseline).

Usage:  python 5_example_beats.py      Output: result/figures/example_healthy.png, example_erv.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cf
import data
import decomposition as dc

ERV_RECORD = "JS00724"      # record of the ERV beat
HEALTHY_RECORD = None       # record of the healthy beat; None = chosen automatically (see above)
LEAD = "II"                 # lead shown
WINDOW_MS = (-300, 500)     # time window around R
SIZE = (8, 6)               # inches; 1200 x 900 pixels at 150 dpi
BACKGROUND = "white"        # background colour; None = transparent
OUT = cf.res("figures")
FS = dc.FS
INK = "#1F2937"


def load(filename):
    """Record -> (drift-free signal (12, samples), R peaks, edges of the complete beats, their R peaks)."""
    ecg = data.read_ecg(filename)
    x = np.where(np.isfinite(ecg), ecg, 0.0)
    out = dc.decompose_record(x)
    sig = np.stack([dc.remove_baseline(x[:, k].astype(float), out["peaks"]) for k in range(12)])
    return sig, out["abs_edges"], out["r"]


def typical_beat(sig, edges, r):
    """Index of the beat closest to the median beat (lead LEAD, WINDOW_MS); only beats with P and T
    found and the whole window inside the record."""
    a, b = (int(ms * FS / 1000) for ms in WINDOW_MS)
    lead = sig[dc.LEADS.index(LEAD)]
    ok = [k for k in range(len(r)) if r[k] + a >= 0 and r[k] + b <= sig.shape[1]
          and edges[k, 2] > edges[k, 1] and edges[k, 6] > edges[k, 5]]
    if not ok:
        return None
    w = np.stack([lead[r[k] + a:r[k] + b] for k in ok])
    return ok[int(np.argmin(((w - np.median(w, 0)) ** 2).sum(1)))]


def healthy_candidates(index, erv_row):
    """Records with sinus rhythm as the only diagnosis, same sex first, then by closest age."""
    sr = data._condition_codes()["SR"]
    c = index[index["dx"].fillna("").astype(str) == sr].copy()
    c["same_sex"] = c["sex"].astype(str).str.lower() == str(erv_row["sex"]).lower()
    c["age_gap"] = (c["age"] - erv_row["age"]).abs().fillna(999)
    return c.sort_values(["same_sex", "age_gap"], ascending=[False, True])


def describe(row, edges, r):
    hr = 60.0 / (np.median(np.diff(r)) / FS) if len(r) > 1 else float("nan")
    return f"{row['record']}  ({row['sex']}, {row['age']:.0f} years, {hr:.0f} bpm)"


def draw(sig, edges, r, k, ylim, name):
    a, b = (int(ms * FS / 1000) for ms in WINDOW_MS)
    t = np.arange(a, b) * 1000 / FS
    y = sig[dc.LEADS.index(LEAD), r[k] + a:r[k] + b]
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(t, y, color=INK, lw=3.0, solid_capstyle="round")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(*ylim)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".png")
    if BACKGROUND is None:
        fig.savefig(path, dpi=150, transparent=True)
    else:
        fig.savefig(path, dpi=150, facecolor=BACKGROUND)
    plt.close(fig)
    print("      saved", name + ".png")


if __name__ == "__main__":
    index = data.arytm_index()
    erv_row = index[index["record"] == ERV_RECORD]
    if erv_row.empty:
        raise SystemExit(f"record {ERV_RECORD} not found")
    erv_row = erv_row.iloc[0]
    erv = load(erv_row["filename"])
    k_erv = typical_beat(*erv)
    if k_erv is None:
        raise SystemExit(f"no complete beat in {ERV_RECORD}")

    rows = (index[index["record"] == HEALTHY_RECORD] if HEALTHY_RECORD
            else healthy_candidates(index, erv_row))
    healthy = k_h = h_row = None
    for _, row in rows.head(50).iterrows():
        try:
            cand = load(row["filename"])
        except ValueError:
            continue
        k = typical_beat(*cand)
        if k is not None:
            healthy, k_h, h_row = cand, k, row
            break
    if healthy is None:
        raise SystemExit("no usable healthy record found")

    print("      ERV:    ", describe(erv_row, erv[1], erv[2]), f"beat {k_erv}")
    print("      healthy:", describe(h_row, healthy[1], healthy[2]), f"beat {k_h}")

    # the same scale for both pictures
    a, b = (int(ms * FS / 1000) for ms in WINDOW_MS)
    li = dc.LEADS.index(LEAD)
    ys = [s[li, rr[k] + a:rr[k] + b] for (s, _, rr), k in ((erv, k_erv), (healthy, k_h))]
    lo, hi = min(map(np.min, ys)), max(map(np.max, ys))
    pad = 0.08 * (hi - lo)
    ylim = (lo - pad, hi + pad)

    draw(*healthy, k_h, ylim, "example_healthy")
    draw(*erv, k_erv, ylim, "example_erv")
    print("Done:", OUT)