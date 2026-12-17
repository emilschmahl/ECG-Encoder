"""
chain.py   - the chain model: from a person (heart rate, sex, age) to synthetic ERV beats

NOTE (project rule: mark AI-generated content):
  Code written with the help of Claude (Anthropic).
  [YOU]     your idea or decision
  [AI->YOU] proposed by the AI, chosen by you
  [AI]      detail added by the AI

WHAT THE MODEL DOES
  - A person is described by three global inputs: heart rate, sex, age. [YOU] (heart rate)
    [AI->YOU] (sex, age). An unknown age or sex gives no input (0 after standardising). [YOU]
  - Every shaped channel (P, QRS, J, ST, T) has its own autoencoder with 16 code numbers. [YOU]
    It is a Wasserstein autoencoder: the codes are pulled towards a standard normal distribution, so
    a drawn code decodes to a plausible wave. [AI->YOU]
  - The code of a channel holds its shape AND its length: the autoencoder gets the stretched shape
    plus the log length of the channel and gives both back. [YOU] (length from the autoencoder)
    [AI->YOU] (log length). The QRS autoencoder also gets the position of R inside the QRS (share
    0..1 of the QRS length). [AI->YOU] Each of these extra numbers counts in the error as much as one
    lead. [AI->YOU] The J channel (S minimum to 40 ms after the J point) has a length number too.
  - Wave chain P -> QRS -> J -> ST -> T: the code of each channel is predicted from the global inputs
    and the codes of all channels before it. [YOU] The spread around the prediction (full
    covariance) is measured by cross-validation over the training folds: each training fold is
    predicted by a predictor trained without it. [AI->YOU] In training 25 % of the persons get
    predecessors drawn by the chain itself. [AI->YOU]
  - Gates: one learned gate per input group, penalty lambda * sum |gate|. [YOU] lambda = the largest
    value whose validation error is at most 2 % above the best one. [AI->YOU]
  - Person and beat: the code of a person is the mean code of his beats; his beats vary around it
    with the measured beat-to-beat covariance of all codes. [AI->YOU]
  - Plausibility limit: a drawn value outside the 99 % region of the real data is pulled back to the
    border of that region. [YOU] How often this happens is counted. [AI->YOU]
  - Synthesis: person -> codes -> decoded shapes and lengths -> the segments are glued one after the
    other in the fixed order P, QRS, J, ST, T [YOU] -> shapes placed on these edges -> sum. [YOU]
    Baseline 0, no noise. [YOU]

Usage:  model, report = fit(data.BeatData())      model.save(path)      ChainModel.load(path)
        out = model.sample(model.random_persons(5), n_beats=10, seed=0)
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import solve_triangular
from scipy.stats import chi2

import decomposition as dc

CODE = 16                                        # [YOU] 16 code numbers per channel
ORDER = ["P", "QRS", "J", "ST", "T"]             # [YOU] order of the chain
GLOBALS = ["hr", "sex", "age"]                   # global inputs of a person
EXTRAS = {"P": ["log_len"], "QRS": ["log_len", "r_pos"], "J": ["log_len"], "ST": ["log_len"], "T": ["log_len"]}
MIN_MS = 1000 / dc.FS                            # [AI] a length is at least one sample (2 ms) before the log
MARGIN_MS = 40.0                                 # [AI] baseline before P and after T in a synthetic beat
LAMBDAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)  # [AI] values tried in the lambda search
TOLERANCE = 0.02                                 # [AI->YOU] largest lambda within 2 % of the best
LIMIT_Q = 0.99                                   # [YOU] plausibility limit = 99 % region
SS_P = 0.25                                      # [AI->YOU] share of persons with drawn predecessors
MMD_W = 1.0                                      # [AI->YOU] weight of the MMD term
ARTIFACT_FACTOR = 5.0                            # [AI->YOU] rule A2: artifact = channel > 5 x its median


# ================================================================ small tools
class Gauss:
    """Normal distribution (mean, full covariance). draw(): zero-mean noise with this covariance.
    limit(): values outside the LIMIT_Q region are pulled back onto its border along the line to the
    mean [YOU]; pulled / total count how often [AI->YOU]."""

    def __init__(self, x=None, mean=None, cov=None):
        if x is not None:
            mean, cov = x.mean(0), np.cov(x, rowvar=False)
        self.mean, self.cov = np.atleast_1d(mean).astype(float), np.atleast_2d(cov).astype(float)
        d = len(self.mean)
        jitter = 1e-9 * max(np.trace(self.cov) / d, 1e-12) * np.eye(d)     # [AI] keeps Cholesky possible
        self.chol = np.linalg.cholesky(self.cov + jitter)
        self.r2 = chi2.ppf(LIMIT_Q, d)
        self.pulled = self.total = 0

    def draw(self, n, rng):
        return rng.standard_normal((n, len(self.mean))) @ self.chol.T

    def limit(self, x):
        z = solve_triangular(self.chol, (x - self.mean).T, lower=True).T
        f = np.minimum(1.0, np.sqrt(self.r2 / np.maximum((z ** 2).sum(1), 1e-12)))
        self.pulled += int((f < 1).sum())
        self.total += len(x)
        return self.mean + (x - self.mean) * f[:, None]

    def state(self):
        return dict(mean=self.mean, cov=self.cov)


def _group_mean(x, group, n):
    """Mean of the rows of x per group (group = 0..n-1 per row)."""
    s = np.zeros((n,) + x.shape[1:])
    np.add.at(s, group, x)
    return s / np.bincount(group, minlength=n).reshape((n,) + (1,) * (x.ndim - 1))


# ================================================================ lengths and gluing
def lengths_of(edges):
    """Edges (B, 8) in container samples -> the extra numbers of every channel {channel: (B, k)}:
    log length in ms (P, QRS, J, ST, T) [AI->YOU] and, for the QRS, the position of R inside the QRS as
    share of its length, 0..1 [AI->YOU]."""
    e = np.atleast_2d(edges).astype(float)
    ms = lambda a, b: np.maximum((e[:, b] - e[:, a]) * 1000.0 / dc.FS, MIN_MS)
    r_pos = np.clip((dc.N_PRE - e[:, 2]) / np.maximum(e[:, 3] - e[:, 2], 1e-9), 0.0, 1.0)
    return {"P": np.log(ms(1, 2))[:, None],
            "QRS": np.c_[np.log(ms(2, 3)), r_pos],
            "J": np.log(ms(3, 4))[:, None],
            "ST": np.log(ms(4, 5))[:, None],
            "T": np.log(ms(5, 6))[:, None]}


def glue(extras):
    """[YOU] The segments one after the other: from the extra numbers {channel: (B, k)} (log lengths
    in ms, R position) -> the 8 edges (B, 8) in container samples, R at sample N_PRE.
      QRS start = R - r_pos * QRS length;  P start = QRS start - P length;  J start = QRS start + QRS
      length;  ST start = J start + J length;  T start = ST start + ST length;  T end = T start + T length.
    Beat start / end: MARGIN_MS before P / after T [AI]. Edges outside the container are set to its
    border [AI]."""
    L = {c: np.exp(extras[c][:, 0]) for c in ("P", "QRS", "J", "ST", "T")}
    r_pos = np.clip(extras["QRS"][:, 1], 0.0, 1.0)
    q_on = -r_pos * L["QRS"]
    p_on = q_on - L["P"]
    j_on = q_on + L["QRS"]
    st_on = j_on + L["J"]
    t_on = st_on + L["ST"]
    t_end = t_on + L["T"]
    ms = np.c_[p_on - MARGIN_MS, p_on, q_on, j_on, st_on, t_on, t_end, t_end + MARGIN_MS]
    return np.clip(dc.N_PRE + ms * dc.FS / 1000.0, 0, dc.N_T)


# ================================================================ autoencoder (one per channel)
class ShapeAE(nn.Module):
    """Wasserstein autoencoder of one channel: shape (B, 8 leads, m) + extra numbers (B, k) -> code
    (B, 16) -> shape + extra numbers. [AI] two strided convolutions down, the extra numbers joined
    before the linear layer to the code; up: the mirror image for the shape, a small network for the
    extra numbers."""

    def __init__(self, m, n_extra=0, code=CODE, width=64):
        super().__init__()
        self.m, self.width, self.n_extra = m, width, n_extra
        self.l1, self.l2 = -(-m // 2), -(-m // 4)              # lengths after one / two halvings
        self.conv = nn.Sequential(nn.Conv1d(8, width, 5, 2, 2), nn.GELU(), nn.Conv1d(width, width, 5, 2, 2),
                                  nn.GELU(), nn.Flatten())
        self.to_code = nn.Linear(width * self.l2 + n_extra, code)
        self.from_code = nn.Linear(code, width * self.l2)
        self.up1 = nn.Conv1d(width, width, 5, padding=2)
        self.up2 = nn.Conv1d(width, 8, 5, padding=2)
        self.extra_out = (nn.Sequential(nn.Linear(code, 32), nn.GELU(), nn.Linear(32, n_extra))
                          if n_extra else None)

    def encode(self, x, e):
        return self.to_code(torch.cat([self.conv(x), e], dim=1))

    def decode(self, z):
        h = F.gelu(self.from_code(z).view(-1, self.width, self.l2))
        h = F.gelu(self.up1(F.interpolate(h, size=self.l1, mode="linear", align_corners=False)))
        shape = self.up2(F.interpolate(h, size=self.m, mode="linear", align_corners=False))
        extra = self.extra_out(z) if self.n_extra else z.new_zeros((len(z), 0))
        return shape, extra

    def forward(self, x, e):
        return self.decode(self.encode(x, e))


def _mmd(z):
    """Maximum mean discrepancy between the codes z and draws of the standard normal distribution
    (inverse multiquadratic kernel at several widths, as in the WAE paper of Tolstikhin et al. 2018)."""
    n, d = z.shape
    p = torch.randn_like(z)
    off = 1.0 - torch.eye(n, device=z.device)

    def k(a, b):
        dist = torch.cdist(a, b) ** 2
        return sum(c / (c + dist) for c in (2.0 * d * s for s in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)))

    return ((k(z, z) + k(p, p)) * off).sum() / (n * (n - 1)) - 2.0 * k(z, p).mean()


def _ae_error(ae, z, xb, eb):
    """Error of a batch from its code z: mean squared error of the 8 leads and of the k extra numbers,
    each extra number weighted like one lead [AI->YOU]; also the two parts alone."""
    sh, ex = ae.decode(z)
    mse_x = F.mse_loss(sh, xb)
    k = eb.shape[1]
    mse_e = F.mse_loss(ex, eb) if k else torch.zeros((), device=xb.device)
    return (8 * mse_x + k * mse_e) / (8 + k), mse_x, mse_e


def train_ae(x, e, tr, va, name, device, epochs=1000, batch=256, lr=1e-3, patience=30, seed=0, verbose=True):
    """Trains the autoencoder of one channel. x: (N, 8, m) shapes in mV; e: (N, k) extra numbers,
    already standardised; tr / va: rows for training / validation. The shapes are divided by one
    number (their standard deviation), so the ratio between the leads stays. Early stopping on the
    validation error: at most 1000 epochs, stop after 30 epochs without improvement [AI].
    Returns (model on the cpu, scale)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scale = float(np.std(x[np.sort(rng.choice(tr, min(5000, len(tr)), replace=False))].astype(np.float32)))
    X, E = torch.from_numpy(np.asarray(x)), torch.from_numpy(np.asarray(e, np.float32))
    sel_va = np.sort(rng.choice(va, min(5000, len(va)), replace=False))
    xv, ev = X[sel_va].float().to(device) / scale, E[sel_va].to(device)
    ae = ShapeAE(x.shape[-1], e.shape[1]).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    batch = min(batch, len(tr))
    best, best_state, wait, best_ep = np.inf, None, 0, 0
    for ep in range(epochs):
        ae.train()
        perm, sums = rng.permutation(tr), np.zeros(3)
        for i in range(0, len(perm) - batch + 1, batch):       # full batches only (MMD needs pairs)
            rows = np.sort(perm[i:i + batch])
            xb, eb = X[rows].float().to(device) / scale, E[rows].to(device)
            z = ae.encode(xb, eb)
            err, mse_x, mse_e = _ae_error(ae, z, xb, eb)
            mmd = _mmd(z)
            opt.zero_grad()
            (err + MMD_W * mmd).backward()
            opt.step()
            sums += [mse_x.item(), mse_e.item(), mmd.item()]
        n_b = max(len(perm) // batch, 1)
        ae.eval()
        with torch.no_grad():
            val = float(np.mean([_ae_error(ae, ae.encode(xv[i:i + 1024], ev[i:i + 1024]), xv[i:i + 1024], ev[i:i + 1024])[0].item()
                                 for i in range(0, len(xv), 1024)]))
        if val < best - 1e-6:
            best, wait, best_ep = val, 0, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in ae.state_dict().items()}
        else:
            wait += 1
        last = wait >= patience or ep + 1 == epochs
        if verbose and ((ep + 1) % 25 == 0 or last):
            print(f"        {name:>3} epoch {ep + 1:4d}: shape error {100 * np.sqrt(sums[0] / n_b):5.1f} %"
                  f"  extra numbers {np.sqrt(sums[1] / n_b):4.2f} sd  MMD {sums[2] / n_b:.4f}"
                  f"  validation {val:.4f}")
        if last:
            break
    if verbose:
        print(f"        {name:>3} best validation error in epoch {best_ep}")
    ae.load_state_dict(best_state)
    return ae.cpu().eval(), scale


@torch.no_grad()
def encode(ae, x, e, scale, device, chunk=4096):
    """Shapes (N, 8, m) in mV + standardised extra numbers (N, k) -> codes (N, 16)."""
    ae = ae.to(device)
    out = [ae.encode(torch.from_numpy(np.asarray(x[i:i + chunk], np.float32)).to(device) / scale,
                     torch.from_numpy(np.asarray(e[i:i + chunk], np.float32)).to(device)).cpu().numpy()
           for i in range(0, len(x), chunk)]
    ae.cpu()
    return np.concatenate(out)


# ================================================================ gated predictor (one per channel)
class Predictor(nn.Module):
    """Predicts the mean code of one channel from its input groups (each global input, the code of
    each earlier channel). Gates [YOU]: the first layer has one block of weights per group; every
    block is normalised to length 1 and multiplied by ONE learned gate, so the gate alone decides how
    strongly the group is used [AI]."""

    def __init__(self, sizes, code=CODE, hidden=64):
        super().__init__()
        self.register_buffer("group", torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes)))
        self.gate = nn.Parameter(torch.ones(len(sizes)))
        self.v = nn.Parameter(torch.randn(hidden, sum(sizes)) * 0.1)
        self.b = nn.Parameter(torch.zeros(hidden))
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, code))

    def forward(self, x):
        norm = torch.zeros(len(self.gate), device=x.device).index_add(0, self.group, (self.v ** 2).sum(0))
        w = self.v * (self.gate / norm.sqrt().clamp_min(1e-8))[self.group]
        return self.mlp(x @ w.T + self.b)


def train_predictor(x_true, draw, y, sizes, tr, va, lam, device, epochs=600, lr=3e-3, lr_gate=0.02,
                    patience=60, seed=0):
    """One predictor, full batch (one row per person). x_true: true inputs (P, D); draw(): inputs in
    which the earlier codes are drawn by the chain; y: true mean codes. In every epoch SS_P of the
    training persons get the drawn inputs [AI->YOU]. Penalty lam * sum |gate| as a proximal step:
    after every gradient step each gate moves towards 0 by lr_gate * lam and is set to exactly 0 if
    it would cross 0 [AI]. Early stopping on the validation error (true inputs) [AI].
    Returns (predictor, validation error = mean squared error per person)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    to = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    X, Y = to(x_true), to(y)
    pred = Predictor(sizes).to(device)
    opt = torch.optim.Adam([p for n, p in pred.named_parameters() if n != "gate"], lr=lr)
    opt_gate = torch.optim.SGD([pred.gate], lr=lr_gate)
    best, wait = np.inf, 0
    best_state = {k: v.detach().clone() for k, v in pred.state_dict().items()}
    for ep in range(epochs):
        pred.train()
        xt = X[tr]
        mix = rng.random(len(tr)) < SS_P
        if mix.any():
            xt = xt.clone()
            xt[torch.as_tensor(mix, device=device)] = to(draw(tr[mix], rng))
        loss = ((pred(xt) - Y[tr]) ** 2).sum(1).mean()
        opt.zero_grad()
        opt_gate.zero_grad()
        loss.backward()
        opt.step()
        opt_gate.step()
        with torch.no_grad():                              # proximal step of the penalty
            g = pred.gate
            g.copy_(torch.sign(g) * torch.clamp(g.abs() - lr_gate * lam, min=0.0))
        pred.eval()
        with torch.no_grad():
            val = ((pred(X[va]) - Y[va]) ** 2).sum(1).mean().item()
        if val < best - 1e-6:
            best, wait = val, 0
            best_state = {k: v.detach().clone() for k, v in pred.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    pred.load_state_dict(best_state)
    return pred.cpu().eval(), best


# ================================================================ the model
class ChainModel:
    """All parts of the chain model. Built by fit(), used by sample()."""

    def __init__(self):
        self.lengths, self.scales, self.aes, self.preds = {}, {}, {}, {}
        self.e_mean, self.e_std = {}, {}                   # standardisation of the extra numbers
        self.g_mean = self.g_std = None                    # standardisation of the global inputs
        self.c_noise, self.c_real, self.beat_c_real = {}, {}, {}
        self.beat_noise = None
        self.persons = None                                # real training persons (hr, sex, age)
        self.artifact_limits = None                        # rule A2: limit per channel in mV

    # ------------------------------------------------ inputs
    @staticmethod
    def _raw_globals(persons):
        return np.c_[persons["hr"], persons["sex"], persons["age"]].astype(float)

    def _globals(self, persons):
        """Global inputs standardised (mean 0, standard deviation 1 over the training persons); an
        unknown value (NaN) becomes 0, so it contributes nothing [YOU]."""
        z = (self._raw_globals(persons) - self.g_mean) / self.g_std
        return np.where(np.isnan(z), 0.0, z)

    @staticmethod
    def _inputs(k, g, codes):
        """Inputs of the predictor of ORDER[k]: global inputs and the codes of the earlier channels."""
        return np.concatenate([g] + [codes[c] for c in ORDER[:k]], axis=1)

    @staticmethod
    def input_names(k):
        return GLOBALS + ORDER[:k]

    @staticmethod
    def _sizes(k):
        return [1] * len(GLOBALS) + [CODE] * k

    @torch.no_grad()
    def _predict(self, k, x):
        p = self.preds[ORDER[k]]
        return p(torch.as_tensor(x, dtype=torch.float32)).numpy()

    # ------------------------------------------------ drawing persons
    def _draw_persons(self, persons, rng, upto=len(ORDER), limit=True):
        """The chain for whole persons [YOU]: the mean codes of the channels ORDER[:upto] one after
        the other, each = prediction + drawn spread [AI->YOU]. limit: plausibility limit [YOU]."""
        g = self._globals(persons)
        codes = {}
        for k in range(upto):
            c = ORDER[k]
            codes[c] = self._predict(k, self._inputs(k, g, codes)) + self.c_noise[c].draw(len(g), rng)
            if limit:
                codes[c] = self.c_real[c].limit(codes[c])
        return g, codes

    def random_persons(self, n, seed=0):
        """n persons drawn from the real training persons (heart rate, sex, age). [AI->YOU]"""
        return self.persons.sample(n, replace=True, random_state=seed).reset_index(drop=True)

    # ------------------------------------------------ synthesis
    @torch.no_grad()
    def decode_split(self, codes):
        """Codes {channel: (B, 16)} -> the split beat, not glued: shapes {channel: (B, 8, m)} in mV and
        extra numbers {channel: (B, k)} (log length, R position; for a mask model: their changes)."""
        sh, ex = {}, {}
        for c in dc.SHAPED:
            s, e = self.aes[c].decode(torch.as_tensor(codes[c], dtype=torch.float32))
            sh[c] = s.numpy() * self.scales[c]
            ex[c] = e.numpy() * self.e_std[c] + self.e_mean[c]
        return sh, ex

    @torch.no_grad()
    def decode(self, codes, with_channels=False, chunk=2048, add=None):
        """Codes {channel: (B, 16)} -> decoded shapes and extra numbers; the segments are glued one
        after the other (glue) [YOU], every shape is placed on its edges (decomposition.from_shapes)
        and the channels are summed [YOU]. Baseline 0 [YOU].
        add: (shapes {channel: (B, 8, m)} in mV, extra numbers {channel: (B, k)}) added to the decoded
        values before gluing - the mask of mask.py [YOU].
        Returns dict(beats (B, 8, N_T) in mV, edges (B, 8), lengths {P, QRS, J, ST, T: (B,)} in ms,
        r_pos (B,), shapes {channel: (B, 8, m)} in mV, and the channels (B, 8, 6, N_T) if asked)."""
        beats, chans, edges, extras_all, shapes_all = [], [], [], [], []
        n = len(codes[ORDER[0]])
        for i in range(0, n, chunk):
            sh, ex = self.decode_split({c: codes[c][i:i + chunk] for c in dc.SHAPED})
            for c in dc.SHAPED:
                if add is not None:
                    sh[c] = sh[c] + add[0][c][i:i + chunk]
                    ex[c] = ex[c] + add[1][c][i:i + chunk]
            ed = glue(ex)
            ch = dc.from_shapes(sh, ed)
            beats.append(ch.sum(2))
            edges.append(ed)
            extras_all.append(ex)
            shapes_all.append(sh)
            if with_channels:
                chans.append(ch)
        cat = lambda c, j: np.concatenate([x[c][:, j] for x in extras_all])
        out = dict(beats=np.concatenate(beats), edges=np.concatenate(edges),
                   lengths={c: np.exp(cat(c, 0)) for c in ("P", "QRS", "J", "ST", "T")},
                   r_pos=np.clip(cat("QRS", 1), 0.0, 1.0),
                   shapes={c: np.concatenate([x[c] for x in shapes_all]) for c in dc.SHAPED})
        if with_channels:
            out["channels"] = np.concatenate(chans)
        return out

    def sample(self, persons, n_beats=10, seed=0, with_channels=False, mask=None):
        """Synthetic beats of the given persons (DataFrame with hr, sex, age). mask (mask.Mask): one
        mask drawn per person and added to all his beats [YOU].
        Returns dict(beats (P, n_beats, 8, N_T) in mV, edges (P, n_beats, 8), lengths
        {P, QRS, J, ST, T: (P, n_beats)} in ms, r_pos, codes {channel: (P, n_beats, 16)}, limits = share of
        draws pulled back by the plausibility limit (about 1 % expected), shapes, channels if asked)."""
        rng = np.random.default_rng(seed)
        for gs in list(self.c_real.values()) + list(self.beat_c_real.values()):
            gs.pulled = gs.total = 0
        P = len(persons)
        _, codes = self._draw_persons(persons, rng)
        add = None
        if mask is not None:
            ds, de = mask.draw(self, persons, rng)
            add = ({c: np.repeat(v, n_beats, 0) for c, v in ds.items()}, {c: np.repeat(v, n_beats, 0) for c, v in de.items()})
        # [AI->YOU] the beats of a person vary around the person with the beat-to-beat covariance
        dev = self.beat_noise.draw(P * n_beats, rng)
        bc = {c: self.beat_c_real[c].limit(np.repeat(codes[c], n_beats, 0) + dev[:, j * CODE:(j + 1) * CODE])
              for j, c in enumerate(ORDER)}
        out = self.decode(bc, with_channels, add=add)
        shape = lambda a: a.reshape((P, n_beats) + a.shape[1:])
        res = dict(beats=shape(out["beats"]), edges=shape(out["edges"]), r_pos=shape(out["r_pos"]),
                   shapes={c: shape(v) for c, v in out["shapes"].items()},
                   lengths={c: shape(v) for c, v in out["lengths"].items()},
                   codes={c: shape(v) for c, v in bc.items()},
                   limits={**{f"{c} (person)": self.c_real[c].pulled / max(self.c_real[c].total, 1) for c in ORDER},
                           **{f"{c} (beat)": self.beat_c_real[c].pulled / max(self.beat_c_real[c].total, 1)
                              for c in ORDER}})
        if with_channels:
            res["channels"] = shape(out["channels"])
        return res

    # ------------------------------------------------ saving
    def save(self, path):
        torch.save(dict(lengths=self.lengths, scales=self.scales, e_mean=self.e_mean, e_std=self.e_std,
                        aes={c: m.state_dict() for c, m in self.aes.items()},
                        preds={c: m.state_dict() for c, m in self.preds.items()},
                        g_mean=self.g_mean, g_std=self.g_std,
                        gauss=dict(beat_noise=self.beat_noise.state(),
                                   c_noise={c: g.state() for c, g in self.c_noise.items()},
                                   c_real={c: g.state() for c, g in self.c_real.items()},
                                   beat_c_real={c: g.state() for c, g in self.beat_c_real.items()}),
                        persons=self.persons.to_dict("list"), artifact_limits=self.artifact_limits,
                        order=list(ORDER), extra=getattr(self, "extra", None), shape_format=dc.SHAPE_FORMAT), path)

    @staticmethod
    def shape_format_of(path):
        """The shape format (decomposition.SHAPE_FORMAT) a saved model was trained on; None = unknown."""
        return torch.load(path, map_location="cpu", weights_only=False).get("shape_format")

    @classmethod
    def load(cls, path):
        s = torch.load(path, map_location="cpu", weights_only=False)
        if "e_mean" not in s:
            raise SystemExit(f"{path} was trained with an older version of chain.py - run 2_train.py again")
        if s.get("shape_format") != dc.SHAPE_FORMAT:       # [AI] the shapes must be stored as the model learned them
            raise SystemExit(f"{path} was trained on shapes of another format - run 1_prepare.py and train it again")
        if s.get("order", ORDER) != ORDER:                 # [AI] the order is part of the model
            raise SystemExit(f"{path} was trained with the chain order {s['order']}, chain.ORDER is {ORDER}")
        m = cls()
        m.lengths, m.scales, m.e_mean, m.e_std = s["lengths"], s["scales"], s["e_mean"], s["e_std"]
        for c, st in s["aes"].items():
            m.aes[c] = ShapeAE(m.lengths[c], len(EXTRAS[c]))
            m.aes[c].load_state_dict(st)
            m.aes[c].eval()
        for c, st in s["preds"].items():
            m.preds[c] = Predictor(cls._sizes(ORDER.index(c)))
            m.preds[c].load_state_dict(st)
            m.preds[c].eval()
        m.g_mean, m.g_std = s["g_mean"], s["g_std"]
        G = s["gauss"]
        m.beat_noise = Gauss(**G["beat_noise"])
        for name in ("c_noise", "c_real", "beat_c_real"):
            setattr(m, name, {c: Gauss(**st) for c, st in G[name].items()})
        m.persons = pd.DataFrame(s["persons"])
        m.artifact_limits = s["artifact_limits"]
        m.extra = s.get("extra")                             # (added) e.g. the mean mask of a mask model
        return m


# ================================================================ training
def beats_used(d, drop=(), label="ERV"):
    """Rows of d (BeatData) used by the model: beats of the group label in which P and T were found
    [YOU], not in drop (artifacts), with known heart rate [AI]. An unknown age or sex does not remove
    a beat [YOU]. Returns (beat rows, person number of every row, person table)."""
    tab, tm = d.table, d.timing()
    ok = ((tab.label == label) & (tm.QRS_on > tm.P_on) & (tm.T_end > tm.T_on) & tab.hr.notna()).to_numpy().copy()
    ok[np.asarray(drop, int)] = False
    idx = np.flatnonzero(ok)
    person, _ = pd.factorize(tab.record.astype(str).to_numpy()[idx])
    sub = tab.iloc[idx]
    persons = pd.DataFrame(dict(hr=sub.hr.groupby(person).mean(), sex=sub.sex.groupby(person).first(),
                                age=sub.age.groupby(person).first(),
                                fold=sub.strat_fold.groupby(person).first())).reset_index(drop=True)
    return idx, person, persons


def artifacts(shapes, limits=None, factor=ARTIFACT_FACTOR, chunk=20000):
    """Rule A2 [AI->YOU]: size of every channel per beat = RMS over leads and samples; a beat is an
    artifact if one channel is larger than factor x the median of that channel. limits: given, or
    computed from these shapes. Returns (artifact flag per beat, limits in mV, size {channel: (N,)})."""
    size = {c: np.concatenate([np.sqrt((np.asarray(x[i:i + chunk], np.float32) ** 2).mean((1, 2)))
                               for i in range(0, len(x), chunk)]) for c, x in shapes.items()}
    limits = limits or {c: factor * float(np.median(v)) for c, v in size.items()}
    bad = np.zeros(len(next(iter(size.values()))), bool)
    for c, v in size.items():
        bad |= v > limits[c]
    return bad, limits, size


def _load_shapes(d, idx, chunk=10000):
    out = {c: np.empty((len(idx), 8, d.lengths[c]), np.float16) for c in dc.SHAPED}
    for i in range(0, len(idx), chunk):
        sh = d.shapes(idx[i:i + chunk])
        for c in dc.SHAPED:
            out[c][i:i + chunk] = sh[c]
    return out


def fit(d, device=None, seed=0, verbose=True, label="ERV", train_folds=range(1, 8), val_folds=(8,)):
    """Trains the chain model on the beats of group label in d (data.BeatData): folds 1-7 training,
    8 validation; 9-10 stay for the test. Returns (model, report)."""
    say = print if verbose else (lambda *a, **k: None)
    idx, person, persons = beats_used(d, label=label)
    shapes = _load_shapes(d, idx)
    bad, limits, size = artifacts(shapes)
    say(f"      artifacts (channel > {ARTIFACT_FACTOR:g} x median): {int(bad.sum())} of {len(idx)} beats left out "
        + "(" + ", ".join(f"{c} {int((size[c] > limits[c]).sum())}" for c in size) + ")")
    shapes = {c: x[~bad] for c, x in shapes.items()}
    idx, person, persons = beats_used(d, drop=idx[bad], label=label)
    m, report = fit_arrays(shapes, lengths_of(d.edges[idx]), person, persons, dict(d.lengths), device=device,
                           seed=seed, verbose=verbose, train_folds=train_folds, val_folds=val_folds)
    m.artifact_limits = limits
    report["artifacts"] = int(bad.sum())
    return m, report


def fit_arrays(shapes, extras, person, persons, lengths, device=None, seed=0, verbose=True,
               train_folds=range(1, 8), val_folds=(8,), extras_are_lengths=True):
    """The training of the chain model on given beats: shapes {channel: (N, 8, m)}, extra numbers
    {channel: (N, k)}, person number of every beat (N,), person table (hr, sex, age, fold), fixed
    lengths. Used for the beats of a group (fit) and for the split masks of mask.py [YOU].
    extras_are_lengths: False for masks (their extra numbers are differences of log lengths)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    say = print if verbose else (lambda *a, **k: None)
    m = ChainModel()
    m.lengths = dict(lengths)
    P = len(persons)
    p_tr = np.flatnonzero(persons.fold.isin(list(train_folds)))
    p_va = np.flatnonzero(persons.fold.isin(list(val_folds)))
    b_tr, b_va = np.flatnonzero(np.isin(person, p_tr)), np.flatnonzero(np.isin(person, p_va))
    say(f"      {len(person)} beats of {P} persons: training {len(p_tr)} persons ({len(b_tr)} beats), "
        f"validation {len(p_va)} persons ({len(b_va)} beats)")
    for c in dc.SHAPED:
        m.e_mean[c] = extras[c][b_tr].mean(0)
        m.e_std[c] = np.maximum(extras[c][b_tr].std(0), 1e-6)

    # --- 1) one autoencoder per channel: shape + extra numbers -> 16 code numbers -------------------
    report = dict(ae=[])
    codes = {}
    for c in ORDER:
        say(f"      autoencoder {c} (shape length {m.lengths[c]}, extra numbers: {', '.join(EXTRAS[c]) or 'none'})")
        e_std = (extras[c] - m.e_mean[c]) / m.e_std[c]
        m.aes[c], m.scales[c] = train_ae(shapes[c], e_std, b_tr, b_va, c, device, seed=seed, verbose=verbose)
        codes[c] = encode(m.aes[c], shapes[c], e_std, m.scales[c], device)
        # validation: reconstruction of shape (µV) and length (ms) [AI]
        with torch.no_grad():
            sh, ex = m.aes[c].decode(torch.as_tensor(codes[c][b_va], dtype=torch.float32))
        row = dict(channel=c, shape_error_uV=1000 * float(np.sqrt(np.mean(
            (sh.numpy() * m.scales[c] - shapes[c][b_va].astype(np.float32)) ** 2))))
        ex = ex.numpy() * m.e_std[c] + m.e_mean[c]
        if not extras_are_lengths:                 # masks: error of the log length difference
            row["log_length_error"] = float(np.mean(np.abs(ex[:, 0] - extras[c][b_va, 0])))
        elif EXTRAS[c]:
            true_ms, rec_ms = np.exp(extras[c][b_va, 0]), np.exp(ex[:, 0])
            row["length_ms_median"] = float(np.median(true_ms))
            row["length_error_ms"] = float(np.mean(np.abs(rec_ms - true_ms)))
        if c == "QRS" and extras_are_lengths:
            row["r_pos_error_ms"] = float(np.mean(np.abs(np.clip(ex[:, 1], 0, 1) - extras[c][b_va, 1]) * true_ms))
        report["ae"].append(row)
        say("        validation: " + ", ".join(f"{k} {v:.1f}" for k, v in row.items() if k != "channel"))
    report["ae"] = pd.DataFrame(report["ae"]).set_index("channel")
    del shapes
    c_person = {c: _group_mean(codes[c], person, P) for c in ORDER}

    # --- 2) the chain: one gated predictor per channel, lambda search ------------------------------
    raw = m._raw_globals(persons)
    m.g_mean, m.g_std = np.nanmean(raw[p_tr], 0), np.nanstd(raw[p_tr], 0)
    m.g_std[~(m.g_std > 0)] = 1.0                                # [AI] an input without spread
    g = m._globals(persons)
    rows, gates, spread = [], {}, []
    for k, c in enumerate(ORDER):
        x_true = m._inputs(k, g, c_person)

        def draw(sel, rng, k=k):              # earlier codes of these persons drawn by the chain
            _, c_d = m._draw_persons(persons.iloc[sel], rng, upto=k, limit=False)
            return m._inputs(k, g[sel], c_d)

        tried = []
        for lam in LAMBDAS:
            pred, val = train_predictor(x_true, draw, c_person[c], m._sizes(k), p_tr, p_va, lam, device, seed=seed)
            n_open = int((pred.gate.detach().abs() > 0).sum())
            tried.append((lam, val, pred))
            rows.append(dict(channel=c, lam=lam, val_error=val, open_gates=n_open))
            say(f"        predictor {c:>3}, lambda {lam:<5g}: validation error {val:6.3f}, "
                f"open gates {n_open}/{len(pred.gate)}")
        best = min(v for _, v, _ in tried)
        lam, val, m.preds[c] = [t for t in tried if t[1] <= (1 + TOLERANCE) * best][-1]
        say(f"        -> {c}: lambda {lam:g}")
        gates[c] = dict(zip(m.input_names(k), m.preds[c].gate.detach().abs().numpy()))
        # spread around the prediction: cross-validation over the training folds [AI->YOU]. For every
        # training fold a predictor with the chosen lambda is trained on the other training folds
        # (early stopping on the validation fold) and the rest of the persons of this fold is measured.
        fold_tr = persons.fold.to_numpy()[p_tr]
        resid = np.zeros((len(p_tr), CODE))
        for f in np.unique(fold_tr):
            held = fold_tr == f
            pred_f, _ = train_predictor(x_true, draw, c_person[c], m._sizes(k), p_tr[~held], p_va, lam, device,
                                        seed=seed)
            with torch.no_grad():
                resid[held] = c_person[c][p_tr[held]] - pred_f(torch.as_tensor(x_true[p_tr[held]],
                                                                              dtype=torch.float32)).numpy()
        m.c_noise[c] = Gauss(mean=np.zeros(CODE), cov=np.cov(resid, rowvar=False))
        m.c_real[c] = Gauss(c_person[c][p_tr])
        # [AI] width of prediction and rest, measured in the directions of the real persons:
        # 1.0 = as broad as the real persons; prediction + rest should together be about 1.0
        R = m.c_real[c]
        width = lambda cov: float(np.trace(np.linalg.solve(R.cov, cov)) / CODE)
        pred_tr = m._predict(k, x_true[p_tr])
        spread.append(dict(channel=c, prediction=width(np.cov(pred_tr, rowvar=False)),
                           rest=width(m.c_noise[c].cov)))
        spread[-1]["together"] = spread[-1]["prediction"] + spread[-1]["rest"]
        say(f"        -> {c}: width of prediction {spread[-1]['prediction']:.2f} + rest {spread[-1]['rest']:.2f} "
            f"= {spread[-1]['together']:.2f} (1.0 = as broad as the real persons; rest by cross-validation "
            f"over {len(np.unique(fold_tr))} training folds)")
    report["lambda_search"] = pd.DataFrame(rows)
    report["gates"] = pd.DataFrame(gates).T.reindex(columns=GLOBALS + ORDER)
    report["spread"] = pd.DataFrame(spread).set_index("channel")

    # --- 3) beat-to-beat variation: pooled covariance of all codes inside the persons --------------
    allb = np.concatenate([codes[c] for c in ORDER], axis=1)
    dev = (allb - np.concatenate([c_person[c] for c in ORDER], axis=1)[person])[b_tr]
    n_free = len(b_tr) - len(p_tr)
    m.beat_noise = Gauss(mean=np.zeros(dev.shape[1]), cov=dev.T @ dev / max(n_free, 1))
    m.beat_c_real = {c: Gauss(codes[c][b_tr]) for c in ORDER}
    m.persons = persons.iloc[p_tr][GLOBALS].reset_index(drop=True)
    if extras_are_lengths:
        report["real_lengths_ms"] = {c: float(np.median(np.exp(extras[c][b_tr, 0]))) for c in ("P", "QRS", "J", "ST", "T")}
    return m, report