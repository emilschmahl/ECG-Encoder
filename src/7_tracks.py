"""
7_tracks.py   - the five segment tracks of one synthetic beat before they are summed, lead II

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic). [AI]

  - One person (HEART_RATE, SEX, AGE) is drawn through the chosen model (MODEL), one beat.
  - Top panel: every segment (P, QRS, J, ST, T) stretched and placed on its own track; the tracks
    overlap in the soft transitions.
  - Bottom panel: the sum of the tracks = the synthetic beat.

Usage:  python 7_tracks.py      Output: result/figures/tracks_lead_II.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import chain
import config as cf
import decomposition as dc
import mask as mk

MODEL = "ERV (direct)"      # "ERV (direct)", "healthy + ERV mask" or "healthy"
HEART_RATE, SEX, AGE = 60, "male", 40
SEED = 0                    # another seed = another person with the same settings
LEAD = "II"
SIZE = (16, 9)              # inches; 2400 x 1350 pixels at 150 dpi
BACKGROUND = "white"        # background colour; None = transparent
OUT = cf.res("figures")
SEXES = {"male": 0.0, "female": 1.0, "unknown": np.nan}   # coding as in data.py
COLORS = {"P": "#0072B2", "QRS": "#D55E00", "J": "#009E73", "ST": "#E69F00", "T": "#CC79A7"}
INK = "#1F2937"


def synth_beat():
    """One synthetic beat of the chosen model -> (channels (6, N_T) of LEAD in mV, edges (8,))."""
    person = pd.DataFrame(dict(hr=[float(HEART_RATE)], sex=[SEXES[SEX]], age=[float(AGE)]))
    if MODEL == "ERV (direct)":
        model, msk = chain.ChainModel.load(cf.res("ERV_model.pt")), None
    elif MODEL == "healthy + ERV mask":
        model, msk = chain.ChainModel.load(cf.res("SR_model.pt")), mk.MaskModel.load(cf.res("mask_ERV.pt"))
    elif MODEL == "healthy":
        model, msk = chain.ChainModel.load(cf.res("SR_model.pt")), None
    else:
        raise SystemExit(f"unknown MODEL {MODEL!r}")
    res = model.sample(person, n_beats=1, seed=SEED, with_channels=True, mask=msk)
    lead = dc.INDEPENDENT.index(LEAD)
    return res["channels"][0, 0, lead], res["edges"][0, 0]


def main():
    plt.rcParams.update({"font.size": 20, "axes.spines.top": False, "axes.spines.right": False})
    ch, edges = synth_beat()
    t = (np.arange(dc.N_T) - dc.N_PRE) * 1000.0 / dc.FS                 # ms relative to R
    lo, hi = int(edges[0]), int(np.ceil(edges[-1]))                    # the beat, without the empty rest

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=SIZE, sharex=True, sharey=True)
    for name, col in COLORS.items():
        y = ch[dc.CHANNELS.index(name)]
        on = np.flatnonzero(y != 0)                                     # the samples of this track
        if not len(on):
            continue
        a, b = on[0] - 1, on[-1] + 2                                    # one zero sample on each side
        ax1.plot(t[a:b], y[a:b], color=col, lw=2.5)
        ax1.text(t[(on[0] + on[-1]) // 2], 0.97, name, color=col, ha="center", va="top",
                 fontsize=22, fontweight="bold", transform=ax1.get_xaxis_transform())        # names in a row at the top
    ax2.plot(t[lo:hi], ch.sum(0)[lo:hi], color=INK, lw=2.5)

    for ax in (ax1, ax2):
        ax.axhline(0, color="#9CA3AF", lw=0.8, zorder=0)
        ax.set_ylabel(f"lead {LEAD} (mV)")
    ax1.set_title("Segment tracks before summing", loc="left")
    ax2.set_title("Sum of the tracks = synthetic beat", loc="left")
    ax2.set_xlabel("time relative to R (ms)")
    ax1.set_ylim(ax1.get_ylim()[0], ax1.get_ylim()[1] + 0.25 * np.ptp(ax1.get_ylim()))   # room for the names
    fig.tight_layout()

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"tracks_lead_{LEAD}.png")
    fig.savefig(path, dpi=150, facecolor=BACKGROUND or "none", transparent=BACKGROUND is None)
    print(f"{MODEL}: HR {HEART_RATE}/min, {SEX}, {AGE} years, seed {SEED} -> {path}")


if __name__ == "__main__":
    main()