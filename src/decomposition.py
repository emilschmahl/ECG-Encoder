"""
decomposition.py   - splits every heart beat of a 12-lead ECG into its waves (channels)

NOTE (project rule: mark AI-generated content):
  Code written with the help of Claude (Anthropic). The rules are yours (comments "YOUR RULE");
  details added by the AI are marked "(added)".

YOUR RULES
  - The waves of one beat are events of the whole heart, so they have the SAME borders in all leads.
    All borders are found on the regression curve of lead II (smoothing spline). [YOU] (lead II only,
    no baseline)
  - Search heads start at every R peak and walk to both sides: QRS -> P (left) and QRS -> T, then J
    and ST in between (right). The heads of two neighboring beats meet in the TP stretch; there one
    beat ends.
  - One rule for the borders of the waves, the knee: a wave starts / ends where its flank has
    flattened to 20 % of the steepest slope of that flank.
  - QRS start / S minimum: the first minimum of the regression curve of lead II before / after R; if
    there is none within 100 ms before / 140 ms after R, the knee of that flank. [YOU]
  - J point (end of the fast part of the QRS): the last sample whose slope reaches 20 % of the
    steepest slope near R.
  - P: maximum of the regression curve of lead II before the QRS, start = knee of its left flank. [YOU]
  - T: the most prominent bump of the regression curve of lead II after the J point, up or down;
    start and end = knees of its two flanks. [YOU] "Visible" = more than 3 x noise.
  - Channels:  B | P (with PR stretch) | QRS | J | ST | T | B      (B = baseline)
      QRS = from the minimum before R until the S minimum after R [YOU]; one block (no Q/R/S split)
      J   = from the S minimum until 40 ms after the J point or the S minimum, whichever is later
            (at most up to the T start): notch/slur, J point. [YOU] (J starts at the S minimum)
      ST  = from the end of J to the T start
  - Soft borders: at every border the two neighboring channels cross-fade (10 ms at the borders of
    the QRS, 20 ms elsewhere). The windows add up to exactly 1, so the channels add up to exactly
    the signal.
  - (added) The shapes are stored WITHOUT the fade: the signal over the span of the channel,
    soft borders included. The fade (window) is applied when a shape is placed back on its edges
    (from_shapes), so neighboring shapes always cross-fade exactly and are never counted twice.
  - Every beat is described twice: its timing (where each channel starts and ends) and the shape of
    each channel stretched to a fixed length (the lengths come from the data, see shape_lengths).

Flow of one record:   decompose_record(ecg)  ->  beats (12 leads, aligned at R) + 8 edges per beat
                      channels(beat, edges)   ->  the 6 channels (soft windows)
                      to_shapes               ->  the beat over the span of every channel, stretched
                      from_shapes             ->  shapes placed on their edges, faded -> channels
"""
import neurokit2 as nk
import numpy as np
from scipy.interpolate import PchipInterpolator, UnivariateSpline

FS = 500
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
INDEPENDENT = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]     # the other 4 follow from I and II
CHANNELS = ["B", "P", "QRS", "J", "ST", "T"]
SHAPED = ["P", "QRS", "J", "ST", "T"]                             # channels with a shape (B is not modelled)
SEGMENTS = ["B", "P", "QRS", "J", "ST", "T", "B"]                 # order inside one beat -> 8 edges

K_TOL = 3.0          # a P or T wave is there if it is higher than K_TOL x noise
FLAT_S = 0.020       # (added) noise estimate: second differences 20 ms apart
KNEE = 0.2           # a flank "bends" where its slope falls below 20 % of the steepest slope
J_POST = 0.040       # ST starts 40 ms after the J point
RAMP_QRS, RAMP = 0.010, 0.020    # width of the soft borders: at the QRS / elsewhere
SHAPE_FORMAT = "not faded"       # (added) how the shapes are stored (see to_shapes); a change makes 1_prepare.py recompute them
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


def regression_curve(y):
    """YOUR STEP: the regression curve of lead II, a smoothing spline that may deviate from the signal by
    about the noise sigma (so it averages the noise away and keeps the waves). Returns (curve, sigma)."""
    sigma = max(estimate_noise(y), 1e-4)
    x = np.arange(len(y))
    return UnivariateSpline(x, y, k=3, s=len(y) * sigma ** 2)(x), sigma


def _bump(y, lo, hi):
    """The most prominent bump of the curve y in [lo, hi), pointing up OR down [YOU]: for the maximum
    and for the minimum the head walks down (up) both flanks to the first minimum (maximum), at most to
    lo / hi - 1; prominence = height above the higher foot. Of the two, the more prominent one is taken.
    Each border is the knee of its flank [YOU]: the steepest step of the flank, then outwards until
    the slope falls below 20 % of it. Returns (peak, start, end, prominence, right foot reached the end)."""
    best = None
    for sign in (+1, -1):
        z = sign * y
        peak = lo + int(np.argmax(z[lo:hi]))
        a = peak
        while a > lo and z[a - 1] <= z[a]:
            a -= 1
        b = peak
        while b < hi - 1 and z[b + 1] <= z[b]:
            b += 1
        prom = z[peak] - max(z[a], z[b])
        if best is None or prom > best[3]:
            start, end = peak, peak
            if peak - a >= 2:
                rise = z[a + 1:peak + 1] - z[a:peak]           # left flank, slope of every step
                j = int(np.argmax(rise))
                while j > 0 and rise[j - 1] >= KNEE * rise.max():
                    j -= 1
                start = a + j
            if b - peak >= 2:
                fall = z[peak:b] - z[peak + 1:b + 1]           # right flank, slope of every step
                j = int(np.argmax(fall))
                while j + 1 < len(fall) and fall[j + 1] >= KNEE * fall.max():
                    j += 1
                end = peak + j + 1
            best = (peak, start, end, prom, b >= hi - 1)
    return best


def _p_peak(y, lo, hi, band):
    """YOUR P peak: the maximum of the curve y in [lo, hi). (added) Only local maxima that are a bump
    count: the left flank ends in a minimum inside the window and the peak lies more than band above
    that foot and above the lowest point between the peak and hi. The highest such maximum is taken.
    Returns (peak, foot of the left flank) or None."""
    w = y[lo:hi]
    if len(w) < 3:
        return None
    tops = np.flatnonzero((w[1:-1] > w[:-2]) & (w[1:-1] >= w[2:])) + 1
    for c in lo + tops[np.argsort(w[tops])[::-1]]:
        f = c
        while f > lo and y[f - 1] <= y[f]:
            f -= 1
        if f > lo and c - f >= 2 and y[c] - y[f] > band and y[c] - y[c:hi + 1].min() > band:
            return int(c), int(f)
    return None


def _min_or_knee(y, r, step, limit, far):
    """[YOU] From the top of the curve y at the R peak r downhill in direction step (-1 left, +1 right)
    to the first minimum, at most to limit. If the curve still falls at limit there is no minimum: the
    knee of this flank (where it has flattened to 20 % of its steepest slope), searched at most to far."""
    i = r
    while i != limit and y[i + step] > y[i]:          # top of the curve (may lie a sample beside R)
        i += step
    top = i
    while i != limit and y[i + step] <= y[i]:         # downhill to the first minimum
        i += step
    if i != limit or y[i + step] > y[i]:
        return i
    path = np.arange(top, far + step, step)            # still falling at limit: knee rule
    if len(path) < 3:
        return i
    fall = y[path[:-1]] - y[path[1:]]                  # downhill slope of every step
    j = int(np.argmax(fall))
    while j + 1 < len(fall) and fall[j + 1] >= KNEE * fall.max():
        j += 1
    return int(path[j + 1])


# ---------------------------------------------------------------- search heads (one record)
def segment(ii, band, peaks):
    """YOUR SEARCH HEADS. ii: regression curve of lead II; band: 3 x noise (minimum height of a P or T
    wave). Returns one row of 8 edges per beat (absolute samples)
    [beat start, P start, QRS start, S minimum, J + 40 ms, T start, T end, beat end]
    and a flag per beat whether it is complete (first / last beat of a record)."""
    n, K = len(ii), len(peaks)
    g = np.gradient(ii)
    # J point: YOUR RULE "the flank bends" (knee). The QRS is where the curve of lead II changes fast;
    # the J point is the last sample whose slope reaches 20 % of the steepest slope near R.
    # [YOU] QRS start = the minimum before R, J start = the S minimum after R: from the top of the
    # regression curve of lead II downhill to the first minimum, to the left and to the right
    # (_min_or_knee). [YOU] If the curve still falls 100 ms before / 140 ms after R, there is no
    # minimum: the border is the knee of that flank. (added) This knee is searched at most back to the
    # J point of the previous beat / up to 100 ms before the next R peak.
    q_on, j_pt, s_min = np.zeros(K, int), np.zeros(K, int), np.zeros(K, int)
    for k, r in enumerate(peaks):
        prev = (j_pt[k - 1] + 1) if k else 1
        lo = max(r - int(QRS_LEFT * FS), prev)
        hi = min(r + int(QRS_RIGHT * FS), n - 1, peaks[k + 1] - int(QRS_LEFT * FS) if k + 1 < K else n - 1)
        steep = np.flatnonzero(np.abs(g[lo:hi + 1]) >= KNEE * np.abs(g[lo:hi + 1]).max()) + lo
        j_pt[k] = steep[-1]
        q_on[k] = _min_or_knee(ii, r, -1, min(lo, r), min(prev, lo, r))
        end = min(r + int(QRS_RIGHT * FS), n - 2)
        stop = max(min(peaks[k + 1] - int(QRS_LEFT * FS), n - 2) if k + 1 < K else n - 2, end)
        s_min[k] = _min_or_knee(ii, r, +1, end, stop)
    # (added) neighbours that the record does not show: one typical gap before the first / after the last beat
    gap = int(np.median(q_on[1:] - j_pt[:-1])) if K > 1 else int(0.5 * FS)
    j_prev = np.r_[q_on[0] - gap, j_pt[:-1]]
    q_next = np.r_[q_on[1:], j_pt[-1] + gap]
    # P (left head): YOUR RULE "before the QRS lies P"; P = the maximum of the regression curve of lead
    # II in the second half of the gap before the QRS (so the T wave of the previous beat cannot be taken
    # for P) [YOU]; in lead II the P wave of sinus rhythm points up. P start = knee of its left flank
    # [YOU]: from the P peak to the left downhill to the first minimum (at most to the start of the
    # window), the steepest step of this flank, then on to the left until the slope falls below 20 %.
    # (added) P = the highest local maximum (a point higher than its neighbours) that is a bump: it lies
    # more than 3 x noise above the foot of its left flank (inside the window) AND above the lowest
    # point between it and the QRS start. So neither the falling end of the previous T wave at the
    # border of the window nor a curve that only rises towards the QRS is taken for P.
    # The PR stretch belongs to P.
    p_on, p_ok = q_on.copy(), np.zeros(K, bool)
    for k in range(K):
        lo = max((j_prev[k] + q_on[k]) // 2, 0)
        p_ok[k] = lo > 0
        if q_on[k] - lo <= 2:
            continue
        found = _p_peak(ii, lo, q_on[k], band)
        if found is None:
            continue                               # no P wave (e.g. atrial fibrillation): P stays empty
        peak, foot = found
        rise = ii[foot + 1:peak + 1] - ii[foot:peak]   # slope of every step of the left flank
        j = int(np.argmax(rise))
        while j > 0 and rise[j - 1] >= KNEE * rise.max():
            j -= 1
        p_on[k] = foot + j
    # T (right head) [YOU]: T is searched on the regression curve of lead II, from
    # 60 ms after the J point up to the next P start: the most prominent bump, pointing up or down
    # (_bump). T start = knee of its left flank, T end = knee of its right flank [YOU]. T is there if
    # its prominence is more than 3 x noise. [YOU] T is found first; J and ST fill the rest:
    # J = S minimum to 40 ms after the J point or the S minimum, whichever is later [AI] (at most up to
    # the T start), ST = from there to the T start.
    p_next = np.r_[p_on[1:], min(q_next[-1] - gap // 2, n)]
    st_on = np.maximum(j_pt, s_min) + int(J_POST * FS)
    t_on, t_end, t_ok = st_on.copy(), st_on.copy(), np.ones(K, bool)
    for k in range(K):
        t0, hi = j_pt[k] + int(T_MIN * FS), p_next[k]
        if hi - t0 < 3:
            continue
        _, start, end, prom, open_end = _bump(ii, t0, hi)
        if prom <= band:                           # no T wave visible
            continue
        t_on[k], t_end[k] = start, end
        t_ok[k] = not open_end
        st_on[k] = min(st_on[k], t_on[k])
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
    peaks, curve (regression curve of lead II, for plots) and abs_edges (edges in record samples))."""
    peaks = find_r_peaks(ecg)
    peaks = peaks[(peaks >= int(QRS_LEFT * FS)) & (peaks < len(ecg) - int(QRS_RIGHT * FS))]
    if len(peaks) < 2:
        return dict(beats=np.zeros((0, 12, N_T), np.float32), edges=np.zeros((0, 8), int), r=np.zeros(0, int),
                    rr=np.zeros((0, 2)), peaks=peaks, curve=None, abs_edges=np.zeros((0, 8), int))
    sig = np.stack([remove_baseline(ecg[:, k].astype(float), peaks) for k in range(12)])
    ii, sigma = regression_curve(sig[LEADS.index("II")])
    edges, complete = segment(ii, K_TOL * sigma, peaks)
    keep = np.flatnonzero(complete)
    beats = np.zeros((len(keep), 12, N_T), np.float32)
    rel = np.zeros((len(keep), 8), int)
    for i, k in enumerate(keep):
        r = peaks[k]
        e = np.clip(edges[k], r - N_PRE, r - N_PRE + N_T)          # trim to the container
        beats[i, :, e[0] - r + N_PRE:e[-1] - r + N_PRE] = sig[:, e[0]:e[-1]]
        rel[i] = e - r + N_PRE
    rr = np.stack([np.r_[np.nan, np.diff(peaks)][keep], np.r_[np.diff(peaks), np.nan][keep]], 1) / FS
    return dict(beats=beats, edges=rel, r=peaks[keep], rr=rr, peaks=peaks, curve=ii, abs_edges=edges[keep])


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


def to_shapes(beats, edges, lengths):
    """Beats (B, L, n) -> shapes {name: (B, L, length)}: the beat over the span of every channel (soft
    borders included, NOT faded) resampled onto a fixed number of samples (linear interpolation)."""
    sp = spans(edges)
    out = {}
    for c, name in enumerate(SHAPED):
        a, b, m = sp[:, c, :1], sp[:, c, 1:], lengths[name]
        pos = a + (b - a) * np.arange(m)[None, :] / m
        out[name] = _interp(beats, pos).astype(np.float32)
    return out


def from_shapes(shapes, edges, n=N_T):
    """Inverse of to_shapes: shapes {name: (B, L, length)} + edges -> channels (B, L, 6, n) on real time
    (B channel = 0). The timing comes from the edges, so a shape can be placed on any timing. Every
    shape is multiplied with the soft window of its channel (windows), so the channels add up to one
    beat with exact cross-fades. (added)"""
    sp = spans(edges)
    win = windows(edges, n)
    B, L = next(iter(shapes.values())).shape[:2]
    out = np.zeros((B, L, len(CHANNELS), n), np.float32)
    t = np.arange(n)[None, :]
    for c, name in enumerate(SHAPED):
        sh, (a, b) = shapes[name], (sp[:, c, :1], sp[:, c, 1:])
        m = sh.shape[-1]
        u = (t - a) * m / np.maximum(b - a, 1e-9)                      # position inside the shape
        vals = _interp(sh, np.minimum(u, m - 1))
        k = CHANNELS.index(name)
        out[:, :, k] = vals * ((t >= a) & (t < b))[:, None, :] * win[:, None, k, :]
    return out


def to_12_leads(x8):
    """(B, 8, ...) in the order of INDEPENDENT -> (B, 12, ...) in the order of LEADS (Einthoven/Goldberger)."""
    I, II = x8[:, 0], x8[:, 1]
    derived = {"III": II - I, "aVR": -(I + II) / 2, "aVL": I - II / 2, "aVF": II - I / 2}
    return np.stack([x8[:, INDEPENDENT.index(l)] if l in INDEPENDENT else derived[l] for l in LEADS], axis=1)