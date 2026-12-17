"""
plots.py   - figures to check the decomposition (and later the synthetic data)

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic).
"""
import matplotlib.pyplot as plt
import numpy as np

import decomposition as dc

COLORS = dict(B="#9a9a9a", P="#E69F00", QRS="#009E73", J="#D55E00", ST="#CC79A7", T="#6A3D9A")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.5)


def _colored(ax, t, y, win):
    """Draws y in pieces, each coloured by the channel whose (soft) window is largest there."""
    main = np.argmax(win, axis=0)
    inside = win.sum(0) > 0.5
    ax.plot(t[inside], y[inside], color="#e2e2e2", lw=3)
    for k, name in enumerate(dc.CHANNELS):
        m = (main == k) & inside
        m = (m | np.r_[m[1:], False]) & inside              # one sample more, so the pieces touch
        if m.any():
            yy = np.where(m, y, np.nan)
            ax.plot(t, yy, color=COLORS[name], lw=1.2)


def legend(fig):
    fig.legend(handles=[plt.Line2D([], [], color=COLORS[c], lw=2, label=c) for c in dc.CHANNELS],
               ncol=len(dc.CHANNELS), loc="upper right", frameon=False, fontsize=9)


def plot_record(ecg, path, title=""):
    """YOUR SEARCH HEADS on one whole record: leads II and V2 and the regression curve of lead II, coloured by channel."""
    out = dc.decompose_record(ecg)
    peaks = out["peaks"]
    sig = np.stack([dc.remove_baseline(ecg[:, k].astype(float), peaks) for k in range(12)]) if len(peaks) > 1 else ecg.T
    n = sig.shape[1]
    t = np.arange(n) / dc.FS
    win = np.zeros((len(dc.CHANNELS), n))
    for e in out["abs_edges"]:
        win += dc.windows(e[None], n)[0]
    fig, axes = plt.subplots(3, 1, figsize=(16, 8.5), sharex=True)
    for ax, y, name in ((axes[0], sig[dc.LEADS.index("II")], "II [mV]"), (axes[1], sig[dc.LEADS.index("V2")], "V2 [mV]"),
                        (axes[2], out["curve"] if out["curve"] is not None else np.zeros(n), "II curve")):
        _style(ax)
        _colored(ax, t, y, win)
        ax.set_ylabel(name)
    for e in out["abs_edges"]:
        for ax in axes:
            ax.axvline(e[0] / dc.FS, color="#bbbbbb", lw=0.7, ls="--")
    axes[0].set_title(f"{title}: {len(out['beats'])} of {len(peaks)} beats kept", loc="left", fontsize=10)
    axes[-1].set_xlabel("Time [s]")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_beat(beat8, edges, path, title=""):
    """One beat in all 12 leads, coloured by channel (same borders in every lead)."""
    x12 = dc.to_12_leads(np.asarray(beat8, float)[None])[0]
    win = dc.windows(edges)[0]
    e = np.asarray(edges)
    sl = slice(e[0], e[-1])
    t = (np.arange(dc.N_T) - dc.N_PRE) / dc.FS
    fig, axes = plt.subplots(4, 3, figsize=(14, 9), sharex=True)
    for k, lead in enumerate(dc.LEADS):
        ax = axes[k % 4, k // 4]
        _style(ax)
        _colored(ax, t[sl], x12[k][sl], win[:, sl])
        ax.set_title(lead, loc="left", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Time from R [s]")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)