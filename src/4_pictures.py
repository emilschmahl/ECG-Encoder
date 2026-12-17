"""
4_figures.py   - pictures of the preprocessing of ONE beat, step by step in the order of the code

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic). [AI]
Every value is computed with decomposition.py on a real record. Where decomposition.py keeps a value
inside a function (e.g. the steep samples of the knee rule), the same lines are computed here again;
the borders drawn are the ones decomposition.segment returns.

All pictures have the same size and the same axes (lead II: the signal or its regression curve) and
no text,
so they can be laid on top of each other in PowerPoint. BACKGROUND sets the background colour
(None = transparent).

Usage:  python 4_figures.py            Output: result/figures/beat_01_raw.png ... beat_17_segmented.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np

import config as cf
import data
import decomposition as dc

RECORD = "JS00724"     # record
BEAT = 3               # beat of the record (counted from 0)
OUT = cf.res("figures")
FS = dc.FS
SIZE = (16, 9)         # inches; 2400 x 1350 pixels at 150 dpi (16:9, fills a slide)
BACKGROUND = "white"   # background colour of the pictures; None = transparent
INK, LIGHT, MARK, SOFT = "#1F2937", "#C7CBD1", "#C2410C", "#F3D9CC"
CH = dict(B="#9CA3AF", P="#E69F00", QRS="#009E73", J="#D55E00", ST="#CC79A7", T="#6A3D9A")
LW, MS = 3.0, 16


def find(name):
    """Path of a record below the database folder (relative, without extension)."""
    for dirpath, _, files in os.walk(cf.ARYTM_DIR):
        if name + ".hea" in files:
            return os.path.relpath(os.path.join(dirpath, name), cf.ARYTM_DIR)
    raise SystemExit(f"record {name} not found below {cf.ARYTM_DIR}")


# ================================================================ all values, in the order of the code
class Record:
    def __init__(self, ecg):
        x = np.where(np.isfinite(ecg), ecg, 0.0)
        ii_raw = x[:, dc.LEADS.index("II")]
        self.n = len(x)
        self.ii_raw = ii_raw
        # 1) R peaks (decomposition.find_r_peaks): NeuroKit, then the maximum of II within +-40 ms
        self.nk_peaks = nk.ecg_peaks(nk.ecg_clean(ii_raw, sampling_rate=FS), sampling_rate=FS)[1]["ECG_R_Peaks"]
        peaks = dc.find_r_peaks(x)
        self.peaks = peaks[(peaks >= int(dc.QRS_LEFT * FS)) & (peaks < self.n - int(dc.QRS_RIGHT * FS))]
        # 2) drift (decomposition.remove_baseline): PCHIP through the PR level of every beat
        self.sig = np.stack([dc.remove_baseline(x[:, k].astype(float), self.peaks) for k in range(12)])
        ii = self.sig[dc.LEADS.index("II")]
        self.ii = ii
        self.drift = ii_raw - ii
        a, b = int(-0.07 * FS), int(-0.05 * FS)
        ok = [p for p in self.peaks if p + a >= 0 and p + b <= self.n]
        self.knot_x = np.array([p + (a + b) // 2 for p in ok])
        self.knot_y = np.array([np.median(ii_raw[p + a:p + b]) for p in ok])
        # 3) noise sigma and regression curve (decomposition.regression_curve), slope of the curve
        self.curve, self.sigma = dc.regression_curve(ii)
        self.band = dc.K_TOL * self.sigma
        self.slope = np.abs(np.gradient(self.curve))
        # 4) search heads (decomposition.segment)
        self.edges, _ = dc.segment(self.curve, self.band, self.peaks)
        self._j_points()

    def _j_points(self):
        """The J point loop of decomposition.segment: steep samples and J point of every beat."""
        g, peaks, n = self.slope, self.peaks, self.n
        K = len(peaks)
        self.q_on, self.j_pt, self.steep = self.edges[:, 2].copy(), np.zeros(K, int), []
        for k, r in enumerate(peaks):
            prev = (self.j_pt[k - 1] + 1) if k else 1
            lo = max(r - int(dc.QRS_LEFT * FS), prev)
            hi = min(r + int(dc.QRS_RIGHT * FS), n - 1, peaks[k + 1] - int(dc.QRS_LEFT * FS) if k + 1 < K else n - 1)
            steep = np.flatnonzero(g[lo:hi + 1] >= dc.KNEE * g[lo:hi + 1].max()) + lo
            self.j_pt[k] = steep[-1]
            self.steep.append((steep, lo, hi))

    def beat(self, k):
        """The points of beat k that the search heads find (same lines as decomposition.segment)."""
        n, y = self.n, self.curve
        e = self.edges[k]
        r = self.peaks[k]
        top, ltop = r, r                              # top of the curve, seen from the right / left side
        while top < n - 2 and y[top + 1] > y[top]:
            top += 1
        while ltop > 1 and y[ltop - 1] > y[ltop]:
            ltop -= 1
        gap = int(np.median(self.q_on[1:] - self.j_pt[:-1])) if len(self.peaks) > 1 else int(0.5 * FS)
        j_prev = self.j_pt[k - 1] if k else self.q_on[0] - gap
        p_lo = max((j_prev + self.q_on[k]) // 2, 0)
        found = dc._p_peak(y, p_lo, self.q_on[k], self.band)     # P peak (decomposition._p_peak)
        p_peak, p_foot = found if found is not None else (e[1], e[1])
        t0 = self.j_pt[k] + int(dc.T_MIN * FS)
        p_next = self.edges[k + 1][1] if k + 1 < len(self.edges) else n
        t_top, t_a, t_b = t0, t0, t0
        if p_next - t0 > 3:                           # T: most prominent bump of lead II (decomposition._bump)
            t_top = dc._bump(y, t0, p_next)[0]
            z = y if t_top == t0 + int(np.argmax(y[t0:p_next])) else -y
            t_a, t_b = t_top, t_top
            while t_a > t0 and z[t_a - 1] <= z[t_a]:
                t_a -= 1
            while t_b < p_next - 1 and z[t_b + 1] <= z[t_b]:
                t_b += 1
        steep, s_lo, s_hi = self.steep[k]
        return dict(r=r, top=top, ltop=ltop, steep=steep, s_lo=s_lo, s_hi=s_hi, q_on=e[2], j_pt=self.j_pt[k],
                    s_min=e[3], st_on=e[4], p_lo=p_lo, p_peak=p_peak, p_foot=p_foot, p_on=e[1], t0=t0,
                    p_next=p_next, t_top=t_top, t_a=t_a, t_b=t_b, t_on=e[5], t_end=e[6], start=e[0], stop=e[7])


# ================================================================ drawing
class Frame:
    """One picture: same size, same axes, no text, lead II only."""

    def __init__(self, rec, b, sl):
        self.rec, self.b, self.sl = rec, b, sl
        self.fig, self.top = plt.subplots(figsize=SIZE)
        self.t = np.arange(sl.start, sl.stop)
        self.top.set_xlim(sl.start, sl.stop - 1)
        self.top.axis("off")
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03)

    def ylim_top(self, y):
        lo, hi = np.nanmin(y), np.nanmax(y)
        pad = 0.08 * (hi - lo)
        self.top.set_ylim(lo - pad, hi + pad)

    def line(self, ax, y, color=INK, lw=LW, **kw):
        ax.plot(self.t, y[self.sl], color=color, lw=lw, solid_capstyle="round", **kw)

    def vline(self, i, color=MARK, lw=2.5):
        self.top.axvline(i, color=color, lw=lw, ls=(0, (6, 5)))

    def span(self, a, b, color=SOFT):
        self.top.axvspan(max(a, self.sl.start), min(b, self.sl.stop - 1), color=color, lw=0, zorder=0)

    def save(self, name):
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, name + ".png")
        if BACKGROUND is None:
            self.fig.savefig(path, dpi=150, transparent=True)
        else:
            self.fig.savefig(path, dpi=150, facecolor=BACKGROUND)
        plt.close(self.fig)
        print("      saved", name + ".png")


def coloured(ax, t, y, edges, sl, lw=LW + 0.5):
    """y coloured by the channel whose soft window is largest (as plots.py)."""
    win = dc.windows(np.asarray(edges)[None] - sl.start, sl.stop - sl.start)[0]
    main = np.argmax(win, 0)
    inside = win.sum(0) > 0.5
    ax.plot(t, np.where(inside, np.nan, y), color=CH["B"], lw=lw)
    for k, c in enumerate(dc.CHANNELS):
        m = (main == k) & inside
        m = m | np.r_[m[1:], False]
        ax.plot(t, np.where(m, y, np.nan), color=CH[c], lw=lw, solid_capstyle="round")


def make_all(rec, k):
    b = rec.beat(k)
    lo = min(b["start"], b["p_lo"]) - int(0.02 * FS)
    hi = b["stop"] + int(0.02 * FS)
    sl = slice(max(lo, 0), min(hi, rec.n))
    raw_y, ii_y = rec.ii_raw[sl], rec.ii[sl]
    borders = []                                    # borders found so far (drawn on every later picture)

    def new(top_raw=False):
        f = Frame(rec, b, sl)
        f.ylim_top(raw_y if top_raw else ii_y)
        for i in borders:
            f.vline(i)
        return f

    def curve_layer(f):
        f.line(f.top, rec.curve, color=INK)

    def path(f, a, z, color):
        i = np.arange(min(a, z), max(a, z) + 1)
        f.top.plot(i, rec.curve[i], color=color, lw=LW + 4, solid_capstyle="round")

    # --- 1) raw signal ---------------------------------------------------------------------------
    f = new(top_raw=True); f.line(f.top, rec.ii_raw); f.save("beat_01_raw")
    # --- 2) R peak: NeuroKit (open) and moved to the maximum of II (filled) -----------------------
    f = new(top_raw=True); f.line(f.top, rec.ii_raw)
    nkp = rec.nk_peaks[(rec.nk_peaks >= sl.start) & (rec.nk_peaks < sl.stop)]
    f.top.plot(nkp, rec.ii_raw[nkp], "o", mfc="none", mec=LIGHT, ms=MS + 6, mew=3)
    f.top.plot(b["r"], rec.ii_raw[b["r"]], "o", color=MARK, ms=MS)
    f.save("beat_02_rpeak")
    # --- 3) drift through the PR levels -------------------------------------------------------------
    f = new(top_raw=True); f.line(f.top, rec.ii_raw, color=LIGHT); f.line(f.top, rec.drift, color=MARK)
    kx = rec.knot_x[(rec.knot_x >= sl.start) & (rec.knot_x < sl.stop)]
    f.top.plot(kx, rec.knot_y[np.isin(rec.knot_x, kx)], "o", color=MARK, ms=MS)
    f.save("beat_03_drift")
    # --- 4) drift removed ---------------------------------------------------------------------------
    f = new(); f.top.axhline(0, color=LIGHT, lw=2); f.line(f.top, rec.ii); f.save("beat_04_detrended")
    # --- 5) noise sigma: band of +- 3 sigma around the zero line -----------------------------------
    f = new(); f.top.axhspan(-rec.band, rec.band, color=SOFT, lw=0, zorder=0); f.line(f.top, rec.ii)
    f.save("beat_05_noise")
    # --- 6) regression curve -------------------------------------------------------------------------
    f = new(); f.line(f.top, rec.ii, color=LIGHT); curve_layer(f); f.save("beat_06_curve")
    # --- 7) J point: steep samples (slope >= 20 % of the steepest near R) on the curve, the last one --
    f = new(); f.span(b["s_lo"], b["s_hi"]); curve_layer(f)
    st = b["steep"][(b["steep"] >= sl.start) & (b["steep"] < sl.stop)]
    f.top.plot(st, rec.curve[st], "o", color=CH["QRS"], ms=7)
    f.vline(b["j_pt"], color=LIGHT)
    f.save("beat_07_j_point")
    # --- 8) QRS start: from the top of R to the left downhill to the first minimum ---------------------
    borders += [b["q_on"]]
    f = new(); curve_layer(f); f.vline(b["j_pt"], color=LIGHT)
    path(f, b["q_on"], b["ltop"], CH["QRS"])
    f.top.plot(b["q_on"], rec.curve[b["q_on"]], "o", color=CH["QRS"], ms=MS)
    f.save("beat_08_qrs_start")
    # --- 9) S minimum: from the top of R to the right downhill to the first minimum --------------------
    borders += [b["s_min"]]
    f = new(); curve_layer(f); f.vline(b["j_pt"], color=LIGHT)
    path(f, b["top"], b["s_min"], CH["J"])
    f.top.plot(b["s_min"], rec.curve[b["s_min"]], "o", color=CH["J"], ms=MS)
    f.save("beat_09_s_min")
    # --- 10) P: search window (second half of the gap) and P peak = maximum of lead II ----------------
    f = new(); f.span(b["p_lo"], b["q_on"]); curve_layer(f)
    f.top.plot(b["p_peak"], rec.curve[b["p_peak"]], "o", color=CH["P"], ms=MS)
    f.save("beat_10_p_search")
    # --- 11) P start: knee of the left flank -------------------------------------------------------------
    borders += [b["p_on"]]
    f = new(); curve_layer(f)
    path(f, b["p_foot"], b["p_peak"], CH["P"])
    f.top.plot(b["p_peak"], rec.curve[b["p_peak"]], "o", color=CH["P"], ms=MS)
    f.top.plot(b["p_on"], rec.curve[b["p_on"]], "s", color=MARK, ms=MS - 2)
    f.save("beat_11_p_start")
    # --- 12) T: search window (J point + 60 ms ... next P) and T peak (most prominent bump, up or down)
    f = new(); f.span(b["t0"], b["p_next"]); curve_layer(f)
    f.top.plot(b["t_top"], rec.curve[b["t_top"]], "o", color=CH["T"], ms=MS)
    f.save("beat_12_t_search")
    # --- 13) T start: knee of the left flank -------------------------------------------------------------
    borders += [b["t_on"]]
    f = new(); curve_layer(f)
    path(f, b["t_a"], b["t_top"], CH["T"])
    f.top.plot(b["t_top"], rec.curve[b["t_top"]], "o", color=CH["T"], ms=MS)
    f.top.plot(b["t_on"], rec.curve[b["t_on"]], "s", color=MARK, ms=MS - 2)
    f.save("beat_13_t_start")
    # --- 14) T end: knee of the right flank --------------------------------------------------------------
    borders += [b["t_end"]]
    f = new(); curve_layer(f)
    path(f, b["t_top"], b["t_b"], CH["T"])
    f.top.plot(b["t_end"], rec.curve[b["t_end"]], "D", color=MARK, ms=MS - 2)
    f.save("beat_14_t_end")
    # --- 15) ST start: 40 ms after the later of J point and S minimum (at most the T start) ------------
    borders += [b["st_on"]]
    f = new(); curve_layer(f); f.save("beat_15_st_start")
    # --- 16) beat borders: middle between T end and the next P start (and the same before) -----------
    borders += [b["start"], b["stop"]]
    f = new(); curve_layer(f); f.save("beat_16_borders")
    # --- 17) segmented beat: every sample coloured by its channel ---------------------------------------
    borders[:] = []
    f = new()
    coloured(f.top, f.t, rec.ii[sl], rec.edges[k], sl)
    f.save("beat_17_segmented")


if __name__ == "__main__":
    print(f"Pictures of beat {BEAT} of record {RECORD}")
    rec = Record(data.read_ecg(find(RECORD)))
    k = min(BEAT, len(rec.peaks) - 2)
    make_all(rec, k)
    print("Done:", OUT)