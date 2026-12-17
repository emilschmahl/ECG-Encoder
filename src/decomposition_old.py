"""
decomposition.py   - splits every heart beat of a 12-lead ECG into its waves (channels)

NOTE (project rule: mark AI-generated content):
  Code written with the help of Claude (Anthropic). The rules are yours (comments "YOUR RULE");
  details added by the AI are marked "(added)".

YOUR RULES
  - The waves of one beat are events of the whole heart, so they have the SAME borders in all leads.
    The borders are found on one reference signal from lead II: lead II gets its regression curve and
    its baseline, and the reference is the distance of the regression curve from the baseline. [YOU]
    (lead II only)
  - Search heads start at every R peak and walk to both sides: QRS -> P (left) and QRS -> J -> ST -> T
    (right). The heads of two neighboring beats meet in the TP stretch; there one beat ends.
  - "on the baseline" = the reference lies within 3 x noise above its floor (the floor follows slow
    drift). One rule for every border, the knee: a wave starts / ends where its flank has flattened
    to 20 % of the steepest slope of that flank (for P and T: on the flank that reaches the baseline).
  - Channels:  B | P (with PR stretch) | QRS | J | ST | T | B      (B = baseline)
      QRS = from its start until the S minimum; the QRS is one block (no Q/R/S split)
      J   = from the S minimum (first minimum of lead II after R) until 40 ms after the J point or the
            S minimum, whichever is later: notch/slur, J point, start of ST. [YOU] (J starts at the
            S minimum)
  - Soft borders: at every border the two neighboring channels cross-fade (10 ms at the borders of
    the QRS, 20 ms elsewhere). The windows add up to exactly 1, so the channels add up to exactly
    the signal.
  - Every beat is described twice: its timing (where each channel starts and ends) and the shape of
    each channel stretched to a fixed length (the lengths come from the data, see shape_lengths).

Flow of one record:   decompose_record(ecg)  ->  beats (12 leads, aligned at R) + 8 edges per beat
                      channels(beat, edges)   ->  the 6 channels (soft windows)
                      to_shapes / from_shapes ->  channels on stretched time and back
"""
import neurokit2 as nk
import numpy as np
from scipy.interpolate import PchipInterpolator, UnivariateSpline
from scipy.ndimage import minimum_filter1d, uniform_filter1d

FS = 500
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
INDEPENDENT = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]     # the other 4 follow from I and II
REF_LEADS = ["II"]                                                # [YOU] the reference is built from lead II only
CHANNELS = ["B", "P", "QRS", "J", "ST", "T"]
SHAPED = ["P", "QRS", "J", "ST", "T"]                             # channels with a shape (B is not modelled)
SEGMENTS = ["B", "P", "QRS", "J", "ST", "T", "B"]                 # order inside one beat -> 8 edges

K_TOL = 3.0          # "on the baseline" = within K_TOL x noise
FLAT_S = 0.020       # time scale of "flat": 20 ms (noise estimate, baseline level of each lead)
KNEE = 0.2           # a flank "bends" where its slope falls below 20 % of the steepest slope
J_POST = 0.040       # ST starts 40 ms after the J point
RAMP_QRS, RAMP = 0.010, 0.020    # width of the soft borders: at the QRS / elsewhere
QRS_LEFT, QRS_RIGHT = 0.10, 0.14 # (added) the QRS start / end lies at most 100 ms before / 140 ms after R
T_MIN = 0.060        # (added) the T peak lies at least 60 ms after the J point
PAD_PRE, PAD_POST = 0.7, 0.9     # storage: every beat in a container from 0.7 s before to 0.9 s after R
N_PRE = int(round(PAD_PRE * FS))
N_T = N_PRE + int(round(PAD_POST * FS))                           # 800 samples


# ---------------------------------------------------------------- preparation (one record)
def find_r_peaks(ecg):
    """R peaks: NeuroKit on lead II, then moved to the maximum of lead II within +-40 ms."""
    ii = ecg[:, LEADS.index("II")]
    found = nk.ecg_peaks(nk.ecg_clean(ii, sampling_rate=FS), sampling_rate=FS)[1]["ECG_R_Peaks"]
    w = int(0.04 * FS)
    return np.unique([max(p - w, 0) + int(np.argmax(ii[max(p - w, 0):p + w + 1])) for p in found])


def remove_baseline(x, peaks, knot=(-0.07, -0.05)):
    """Removes slow drift: smooth curve through the PR level of every beat (median 70-50 ms before R)."""
    a, b = int(knot[0] * FS), int(knot[1] * FS)
    ok = [p for p in peaks if p + a >= 0 and p + b <= len(x)]
    if len(ok) < 2:
        return x - np.median(x)
    xs = [p + (a + b) / 2 for p in ok]
    ys = [np.median(x[p + a:p + b]) for p in ok]
    return x - PchipInterpolator(xs, ys)(np.clip(np.arange(len(x)), xs[0], xs[-1]))


def estimate_noise(y, lag=int(FLAT_S * FS)):
    """Noise standard deviation from second differences 20 ms apart (variance 6 sigma^2 for noise that
    is independent over 20 ms); lower quartile, because the waves bend the curve and would raise it."""
    d2 = y[2 * lag:] - 2 * y[lag:-lag] + y[:-2 * lag]
    return float(np.percentile(np.abs(d2), 25) / 0.3186 / np.sqrt(6))


def _lead_fit(y, peaks):
    """YOUR STEPS for one lead: regression curve (smoothing spline) and its baseline. (added) Baseline
    = per RR interval the level where the curve spends most time while it is flat, joined smoothly
    between the intervals. Returns (curve, baseline, noise sigma of the lead)."""
    n, x = len(y), np.arange(len(y))
    sigma = max(estimate_noise(y), 1e-4)
    s = UnivariateSpline(x, y, k=3, s=n * sigma ** 2)(x)
    flat_n = int(FLAT_S * FS)
    calm = np.abs(np.gradient(s)) * flat_n <= K_TOL * sigma
    pos, lev = [], []
    cuts = np.unique(np.r_[0, peaks, n])
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2 * flat_n:
            continue
        pool = s[a:b][calm[a:b]] if calm[a:b].sum() > 2 * flat_n else s[a:b]
        # (added) + 2 sigma: at least one bin, also for a lead that is flat in this interval
        hist, e = np.histogram(pool, bins=np.arange(pool.min(), pool.max() + 2 * sigma, sigma))
        pos.append((a + b) / 2)
        lev.append(e[np.argmax(hist)] + sigma / 2)
    base = (PchipInterpolator(pos, lev)(np.clip(x, pos[0], pos[-1])) if len(pos) > 1
            else np.full(n, lev[0] if lev else np.median(s)))
    return s, base, sigma


def _lead_curve(y, peaks):
    """Distance of the regression curve from its baseline (curve - baseline) and the noise sigma."""
    s, base, sigma = _lead_fit(y, peaks)
    return s - base, sigma


def reference(sig, peaks):
    """YOUR RULE: the reference is the distance of the regression curve of lead II (REF_LEADS) from its
    baseline. [YOU]
    YOUR RULE "on the baseline": the reference lies less than 3 x noise of lead II above its floor. (added) The floor follows slow drift (breathing): running minimum over +-200 ms,
    smoothed over 200 ms. Returns level (reference above its floor), g (its slope) and band."""
    curves = [_lead_curve(sig[LEADS.index(l)], peaks) for l in REF_LEADS]
    ref = np.sum([np.abs(c) for c, _ in curves], axis=0)
    w = int(0.4 * FS) + 1
    floor = uniform_filter1d(minimum_filter1d(ref, w, mode="nearest"), w // 2, mode="nearest")
    band = K_TOL * np.sqrt(sum(s ** 2 for _, s in curves))
    level = ref - floor
    return level, np.gradient(level), band


def _knee(level, g, peak, step, lo, hi, band):
    """YOUR RULE "the wave ends at the knee": from the peak of a wave go outwards along its flank down to
    the baseline band; the wave ends where the flank has flattened to 20 % of its steepest slope (the
    same rule as for the QRS). Returns (index, True), or (last index reached, False) if the flank does
    not reach the baseline (then the heads of two beats meet first)."""
    j = peak
    while lo <= j + step < hi and level[j] > band:
        j += step
    if level[j] > band:
        return j, False
    flank = np.arange(peak, j + step, step)
    steep = flank[np.argmax(np.abs(g[flank]))]
    k = steep
    while lo <= k + step < hi and abs(g[k + step]) >= KNEE * abs(g[steep]):
        k += step
    return k, True


# ---------------------------------------------------------------- search heads (one record)
def segment(d, g, band, peaks, ii):
    """YOUR SEARCH HEADS. d, g, band: reference level, its slope and the baseline band; ii: regression
    curve of lead II. Returns one row of 8 edges per beat (absolute samples)
    [beat start, P start, QRS start, S minimum, J + 40 ms, T start, T end, beat end]
    and a flag per beat whether it is complete (first / last beat of a record)."""
    n, K = len(d), len(peaks)
    # QRS: YOUR RULE "the flank bends" (knee). The QRS is where the reference changes fast: it ends at
    # the last sample whose slope reaches 20 % of the steepest slope near R (J point) and starts at the
    # first such sample, moved down the foot of the QRS (below).
    q_on, j_pt = np.zeros(K, int), np.zeros(K, int)
    for k, r in enumerate(peaks):
        lo = max(r - int(QRS_LEFT * FS), 0, (j_pt[k - 1] + 1) if k else 0)
        hi = min(r + int(QRS_RIGHT * FS), n - 1, peaks[k + 1] - int(QRS_LEFT * FS) if k + 1 < K else n - 1)
        steep = np.flatnonzero(np.abs(g[lo:hi + 1]) >= KNEE * np.abs(g[lo:hi + 1]).max()) + lo
        # YOUR RULE "the border lies at the knee or at the baseline": from the first steep sample the
        # head walks on down the foot of the QRS until the baseline or the valley before the QRS
        i = steep[0]
        while i - 1 > lo and d[i - 1] < d[i] and d[i] > band:
            i -= 1
        q_on[k], j_pt[k] = i, steep[-1]
    # [YOU] J starts at the S minimum: the first minimum of the regression curve of lead II after the R
    # peak (from the top of the curve downhill until it stops falling).
    # [YOU] If the curve still falls QRS_RIGHT (140 ms) after R, there is no minimum: J starts at the
    # knee of the downhill flank instead (the flank has flattened to 20 % of its steepest slope).
    # (added) This knee is searched at most up to 100 ms before the next R peak.
    s_min = np.zeros(K, int)
    for k, r in enumerate(peaks):
        end = min(r + int(QRS_RIGHT * FS), n - 2)
        stop = max(min(peaks[k + 1] - int(QRS_LEFT * FS), n - 2) if k + 1 < K else n - 2, end)
        i = r
        while i < end and ii[i + 1] > ii[i]:          # top of the curve (may lie a sample after R)
            i += 1
        top = i
        while i < end and ii[i + 1] <= ii[i]:         # downhill to the first minimum
            i += 1
        if i == end and ii[i + 1] <= ii[i]:           # still falling 140 ms after R: knee rule
            fall = ii[top:stop] - ii[top + 1:stop + 1]    # downhill slope of every step
            steep = int(np.argmax(fall))
            j = steep
            while j + 1 < len(fall) and fall[j + 1] >= KNEE * fall[steep]:
                j += 1
            i = top + j + 1
        s_min[k] = i
    # (added) neighbours that the record does not show: one typical gap before the first / after the last beat
    gap = int(np.median(q_on[1:] - j_pt[:-1])) if K > 1 else int(0.5 * FS)
    j_prev = np.r_[q_on[0] - gap, j_pt[:-1]]
    q_next = np.r_[q_on[1:], j_pt[-1] + gap]
    # P (left head): YOUR RULE "before the QRS lies P until the signal runs along the baseline";
    # P = the largest deflection in the second half of the gap before the QRS (so the T wave of the
    # previous beat cannot be taken for P), P start = knee of its left flank; the PR stretch belongs to P
    p_on, p_ok = q_on.copy(), np.zeros(K, bool)
    for k in range(K):
        lo = max((j_prev[k] + q_on[k]) // 2, 0)
        if q_on[k] - lo > 2 and d[lo:q_on[k]].max() > band:
            peak = lo + int(np.argmax(d[lo:q_on[k]]))
            p_on[k], p_ok[k] = _knee(d, g, peak, -1, max(lo - 1, 0), n, band)
            p_on[k] = p_on[k] if p_ok[k] else lo
        else:
            p_ok[k] = lo > 0                       # no P wave (e.g. atrial fibrillation): P stays empty
    # T (right head): peak = largest deflection from 60 ms after J up to the next P;
    # YOUR RULE "ST up to the knee": T start = point farthest from the chord ST start -> T peak;
    # T end = knee of its right flank
    st_on = np.maximum(j_pt, s_min) + int(J_POST * FS)   # [AI] ST starts 40 ms after the J point or the S minimum, whichever is later
    p_next = np.r_[p_on[1:], min(q_next[-1] - gap // 2, n)]
    t_on, t_end, t_ok = st_on.copy(), st_on.copy(), np.ones(K, bool)
    for k in range(K):
        a, hi = st_on[k], p_next[k]
        t0 = j_pt[k] + int(T_MIN * FS)
        if hi - t0 < 3 or d[t0:hi].max() <= band:  # no T wave visible
            continue
        top = t0 + int(np.argmax(d[t0:hi]))
        seg = np.arange(a, top + 1)
        if len(seg) > 2:
            chord = d[a] + (d[top] - d[a]) * (seg - a) / (top - a)
            t_on[k] = a + int(np.argmax(np.abs(d[seg] - chord)))
        end, t_ok[k] = _knee(d, g, top, +1, 0, hi, band)
        t_end[k] = end if t_ok[k] else hi
    # YOUR RULE "the heads meet in the TP stretch": one beat ends in the middle between its T end and
    # the P start of the next beat
    mid = (t_end[:-1] + p_on[1:]) // 2
    start = np.r_[max(p_on[0] - (p_next[0] - t_end[0]) // 2, 0), mid]
    stop = np.r_[mid, min(t_end[-1] + (p_next[-1] - t_end[-1]) // 2, n)]
    edges = np.stack([start, p_on, q_on, s_min, st_on, t_on, t_end, stop], 1)
    edges = np.maximum.accumulate(np.clip(edges, 0, n), axis=1)
    complete = np.ones(K, bool)                    # first / last beat only if P start / T end were found
    complete[0] = p_ok[0] and edges[0, 0] > 0
    complete[-1] &= t_ok[-1] and edges[-1, -1] < n
    return edges, complete


def decompose_record(ecg):
    """One record (samples, 12) in mV -> dict(beats (B, 12, N_T) aligned at R with zeros outside the
    beat, edges (B, 8) in container samples, r (B,), rr (B, 2) RR before/after in s,
    peaks, ref (reference level, for plots) and abs_edges (edges in record samples, for plots))."""
    peaks = find_r_peaks(ecg)
    peaks = peaks[(peaks >= int(QRS_LEFT * FS)) & (peaks < len(ecg) - int(QRS_RIGHT * FS))]
    if len(peaks) < 2:
        return dict(beats=np.zeros((0, 12, N_T), np.float32), edges=np.zeros((0, 8), int), r=np.zeros(0, int),
                    rr=np.zeros((0, 2)), peaks=peaks, ref=None, abs_edges=np.zeros((0, 8), int))
    sig = np.stack([remove_baseline(ecg[:, k].astype(float), peaks) for k in range(12)])
    d, g, band = reference(sig, peaks)
    ii = _lead_fit(sig[LEADS.index("II")], peaks)[0]
    edges, complete = segment(d, g, band, peaks, ii)
    keep = np.flatnonzero(complete)
    beats = np.zeros((len(keep), 12, N_T), np.float32)
    rel = np.zeros((len(keep), 8), int)
    for i, k in enumerate(keep):
        r = peaks[k]
        e = np.clip(edges[k], r - N_PRE, r - N_PRE + N_T)          # trim to the container
        beats[i, :, e[0] - r + N_PRE:e[-1] - r + N_PRE] = sig[:, e[0]:e[-1]]
        rel[i] = e - r + N_PRE
    rr = np.stack([np.r_[np.nan, np.diff(peaks)][keep], np.r_[np.diff(peaks), np.nan][keep]], 1) / FS
    return dict(beats=beats, edges=rel, r=peaks[keep], rr=rr, peaks=peaks, ref=d, abs_edges=edges[keep])


# ---------------------------------------------------------------- channels with soft borders
def _ramps(edges):
    """Half width (samples) of the soft border at each inner edge: 10 ms at the QRS, 20 ms elsewhere,
    at most half of the shorter neighbouring segment."""
    e = np.atleast_2d(edges).astype(float)
    width = np.array([RAMP, RAMP, RAMP_QRS, RAMP_QRS, RAMP, RAMP]) * FS      # inner edges 1..6
    seg = np.diff(e, axis=1)
    return np.minimum(width / 2, np.minimum(seg[:, :-1], seg[:, 1:]) / 2)


def windows(edges, n=N_T):
    """Soft windows of the 6 channels, (B, 6, n); at every sample they add up to exactly 1 inside the
    beat (outside: 0). Each inner edge is a smooth step (raised cosine); a segment's window is the
    difference of the steps at its two edges, so the sum telescopes to 1."""
    e = np.atleast_2d(edges)
    h = _ramps(e)
    t = np.arange(n)[None, :]
    step = [((t >= e[:, :1]) & (t < e[:, -1:])).astype(float)]               # 1 inside the beat
    for i in range(1, 7):
        c, w = e[:, i:i + 1], np.maximum(h[:, i - 1:i], 1e-9)
        x = np.clip((t - (c - w)) / (2 * w), 0, 1)
        step.append(0.5 - 0.5 * np.cos(np.pi * x))                         # 0 before, 1 after the edge
    step.append(np.zeros_like(step[0]))
    seg = [step[0] * ((1 - step[1]) if i == 0 else (step[i] - step[i + 1])) for i in range(7)]
    win = np.zeros((len(e), len(CHANNELS), n))
    for i, name in enumerate(SEGMENTS):
        win[:, CHANNELS.index(name)] += seg[i]
    return win


def channels(beats, edges):
    """Channels of beats (B, L, n) with their edges (B, 8) -> (B, L, 6, n); they add up to the beat."""
    return beats[:, :, None, :] * windows(edges, beats.shape[-1])[:, None, :, :]


# ---------------------------------------------------------------- timing and shapes
def spans(edges):
    """Where each shaped channel lies, including its soft borders: (B, 5, 2) [start, end) in samples."""
    e = np.atleast_2d(edges).astype(float)
    h = np.c_[np.zeros(len(e)), _ramps(e), np.zeros(len(e))]                # half widths at edges 0..7
    out = np.zeros((len(e), len(SHAPED), 2))
    for c, name in enumerate(SHAPED):
        i = SEGMENTS.index(name)
        out[:, c] = np.c_[e[:, i] - h[:, i], e[:, i + 1] + h[:, i + 1]]
    return out


def shape_lengths(edges, q=0.95):
    """YOUR RULE "lengths from the data": per shaped channel the q quantile of its length (with soft
    borders) over all beats, in samples (at least 8)."""
    sp = spans(edges)
    return {name: max(int(np.ceil(np.quantile(sp[:, c, 1] - sp[:, c, 0], q))), 8) for c, name in enumerate(SHAPED)}


def _interp(x, pos):
    """Linear interpolation of x (B, L, n) at fractional sample positions pos (B, m) -> (B, L, m)."""
    n = x.shape[-1]
    p = np.clip(pos, 0, n - 1)
    i0 = np.minimum(np.floor(p).astype(int), n - 2)
    w = (p - i0)[:, None, :]
    take = lambda i: np.take_along_axis(x, np.broadcast_to(i[:, None, :], x.shape[:2] + i.shape[1:]), axis=2)
    return take(i0) * (1 - w) + take(i0 + 1) * w


def to_shapes(ch, edges, lengths):
    """Channels (B, L, 6, n) -> shapes {name: (B, L, length)}: every channel resampled from its own
    span onto a fixed number of samples (linear interpolation)."""
    sp = spans(edges)
    out = {}
    for c, name in enumerate(SHAPED):
        a, b, m = sp[:, c, :1], sp[:, c, 1:], lengths[name]
        pos = a + (b - a) * np.arange(m)[None, :] / m
        out[name] = _interp(ch[:, :, CHANNELS.index(name)], pos).astype(np.float32)
    return out


def from_shapes(shapes, edges, n=N_T):
    """Inverse of to_shapes: shapes {name: (B, L, length)} + edges -> channels (B, L, 6, n) on real time
    (B channel = 0). The timing comes from the edges, so a shape can be placed on any timing."""
    sp = spans(edges)
    B, L = next(iter(shapes.values())).shape[:2]
    out = np.zeros((B, L, len(CHANNELS), n), np.float32)
    t = np.arange(n)[None, :]
    for c, name in enumerate(SHAPED):
        sh, (a, b) = shapes[name], (sp[:, c, :1], sp[:, c, 1:])
        m = sh.shape[-1]
        u = (t - a) * m / np.maximum(b - a, 1e-9)                      # position inside the shape
        vals = _interp(sh, np.minimum(u, m - 1))
        out[:, :, CHANNELS.index(name)] = vals * ((t >= a) & (t < b))[:, None, :]
    return out


def to_12_leads(x8):
    """(B, 8, ...) in the order of INDEPENDENT -> (B, 12, ...) in the order of LEADS (Einthoven/Goldberger)."""
    I, II = x8[:, 0], x8[:, 1]
    derived = {"III": II - I, "aVR": -(I + II) / 2, "aVL": I - II / 2, "aVF": II - I / 2}
    return np.stack([x8[:, INDEPENDENT.index(l)] if l in INDEPENDENT else derived[l] for l in LEADS], axis=1)