"""
heartbeat.py   - live generator of a synthetic 12-lead ERV ECG, like a patient monitor

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic).
  [YOU] your idea or decision   [AI->YOU] proposed by the AI, chosen by you   [AI] detail added by the AI

What it does:
  - In the window you set heart rate, age and sex of a person [YOU]. The chain model (chain.py,
    trained by 2_train.py) generates the beats of this person live; all 12 leads are shown below each
    other and a sweep line writes the signal in real time.
  - The seed decides everything the three settings do not decide: the individual shape of the waves
    (the drawn rest of the chain) and the variation from beat to beat [AI->YOU]. Changing a setting
    keeps the seed, so you see the same individual with another heart rate, age or sex.
    "New person" draws a new seed; a number typed into "Seed" + Enter brings that person back.
  - The rhythm follows the set heart rate, with a small breathing-like modulation and a small random
    variation of every RR interval [AI]. No noise is added; the baseline between the beats is 0 [YOU].
  - Model switch [YOU]: "ERV (direct)" = the chain model trained on the ERV persons; "healthy + ERV
    mask" = the healthy model with the ERV mask (6_mask.py); "healthy" = the healthy model alone.
    With the same seed, "healthy" and "healthy + ERV mask" show the same healthy person, once without
    and once with the mask (only the small beat-to-beat variation is drawn anew). [AI]
Usage:  python heartbeat.py          (needs result/ERV_model.pt from python 2_train.py; for the mask
                                      also result/SR_model.pt and result/mask_ERV.pt from python 6_mask.py)
If no window can be opened (non-interactive matplotlib backend), 10 s with the start settings are
saved as PNG and .npy instead.
"""
import os
import sys
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox

import chain
import config as cf
import decomposition as dc
import mask as mk

MODEL_PATH = cf.res("ERV_model.pt")   # the chain model trained on the ERV persons (2_train.py)
HEALTHY_PATH = cf.res("SR_model.pt")  # the healthy model (6_mask.py)
MASK_PATH = cf.res("mask_ERV.pt")     # the ERV mask (6_mask.py)
MODES = ["ERV (direct)", "healthy + ERV mask", "healthy"]
START_HR, START_AGE, START_SEX = 60, 40, "male"   # settings when the window opens
HR_RANGE, AGE_RANGE = (40, 130), (18, 90)         # [AI] range of the sliders (about the range of the training persons)
SEXES = {"male": 0.0, "female": 1.0, "unknown": np.nan}   # coding as in data.py; unknown = no input
RESP_MOD = 0.04           # [AI] breathing modulation of the RR interval
RESP_PERIOD = 4.0         # [AI] seconds per breath
RR_JITTER = 0.01          # [AI] random variation of every RR interval
N_BATCH = 60              # [AI] beats drawn at once (then the next batch with the same person)
WINDOW_S = 6.0            # seconds shown on the screen
SPACING_MV = 2.0          # vertical distance between the leads
FPS = 30
SEED = None               # e.g. 0 for a reproducible first person
COLOR = "#0072B2"
N_LEADS = len(dc.LEADS)


class Generator:
    """Endless 12-lead signal of one synthetic person: read(n) -> (12, n) in mV."""

    def __init__(self, models, seed=SEED):
        self.models = models                      # {mode: (chain model, mask or None)}
        self.mode = MODES[0]
        self.rng = np.random.default_rng(seed)
        self.hr, self.age, self.sex = float(START_HR), float(START_AGE), START_SEX
        self.seed = int(seed) if seed is not None else int(self.rng.integers(1 << 31))
        self.restart()

    def person(self):
        return pd.DataFrame(dict(hr=[self.hr], sex=[SEXES[self.sex]], age=[self.age]))

    def restart(self):
        """Throws away what was generated but not yet shown, so a change appears at once."""
        self.batch, self.i_beat = None, 0
        self.buf, self.next_r, self.t = np.zeros((N_LEADS, 0)), dc.N_PRE, 0.0
        self.rr_rng = np.random.default_rng(self.seed)

    def set(self, hr=None, age=None, sex=None, seed=None, mode=None):
        self.mode = mode if mode is not None else self.mode
        self.hr = float(hr) if hr is not None else self.hr
        self.age = float(age) if age is not None else self.age
        self.sex = sex if sex is not None else self.sex
        self.seed = int(seed) if seed is not None else self.seed
        self.restart()

    def new_seed(self):
        self.set(seed=int(self.rng.integers(1 << 31)))

    def describe(self):
        return f"{self.mode}: HR {self.hr:.0f}/min, {self.sex}, {self.age:.0f} years, seed {self.seed}"

    def _beats(self):
        """N_BATCH beats of the person as 12 leads (N_BATCH, 12, N_T); same seed = same person."""
        model, mask = self.models[self.mode]
        out = model.sample(self.person(), n_beats=N_BATCH, seed=self.seed, mask=mask)
        return dc.to_12_leads(out["beats"][0])

    def read(self, n):
        """The next n samples. Every beat is added at its R peak; the RR interval follows the heart rate."""
        while self.next_r - dc.N_PRE < n:
            if self.batch is None or self.i_beat >= len(self.batch):
                self.batch, self.i_beat = self._beats(), 0
            a = self.next_r - dc.N_PRE
            if a + dc.N_T > self.buf.shape[1]:
                self.buf = np.pad(self.buf, ((0, 0), (0, a + dc.N_T - self.buf.shape[1])))
            self.buf[:, a:a + dc.N_T] += self.batch[self.i_beat]
            self.i_beat += 1
            rr = 60.0 / self.hr * (1 + RESP_MOD * np.sin(2 * np.pi * self.t / RESP_PERIOD))
            rr *= 1 + RR_JITTER * self.rr_rng.standard_normal()
            self.t += rr
            self.next_r += int(round(rr * dc.FS))
        if self.buf.shape[1] < n:
            self.buf = np.pad(self.buf, ((0, 0), (0, n - self.buf.shape[1])))
        out, self.buf = self.buf[:, :n], self.buf[:, n:]
        self.next_r -= n
        return out


def _axes(ax, seconds):
    ax.set_xlim(0, seconds)
    ax.set_ylim(-SPACING_MV * (N_LEADS - 0.4), SPACING_MV * 0.8)
    ax.set_yticks([-k * SPACING_MV for k in range(N_LEADS)], dc.LEADS)
    ax.set_xlabel("Time [s]")
    ax.grid(color="#eeeeee", lw=0.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _load():
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"{MODEL_PATH} not found - run python 2_train.py first")
    models = {MODES[0]: (chain.ChainModel.load(MODEL_PATH), None)}
    if os.path.exists(HEALTHY_PATH) and os.path.exists(MASK_PATH):
        healthy = chain.ChainModel.load(HEALTHY_PATH)
        models[MODES[1]] = (healthy, mk.MaskModel.load(MASK_PATH))
        models[MODES[2]] = (healthy, None)
    else:
        print("no result/SR_model.pt or result/mask_ERV.pt - only the direct ERV model (run 6_mask.py for the mask)")
    return Generator(models)


def save_strip(seconds=10.0, prefix=None):
    """Saves 10 s with the start settings as PNG and the signal as .npy (12, samples)."""
    prefix = prefix or cf.res("synthetic_ERV_10s")
    gen = _load()
    sig = gen.read(int(seconds * dc.FS))
    np.save(prefix + ".npy", sig)
    fig, ax = plt.subplots(figsize=(14, 11))
    _axes(ax, seconds)
    t = np.arange(sig.shape[1]) / dc.FS
    for k in range(N_LEADS):
        ax.plot(t, sig[k] - k * SPACING_MV, color=COLOR, lw=0.9)
    ax.set_title(f"Synthetic ERV ECG: {gen.describe()}", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(prefix + ".png", dpi=130)
    print(f"saved {prefix}.png and {prefix}.npy")
    return prefix + ".png"


def run_live():
    gen = _load()
    w = int(WINDOW_S * dc.FS)
    gap = int(0.08 * dc.FS)                              # empty stretch in front of the sweep line
    data = np.full((N_LEADS, w), np.nan)
    t = np.arange(w) / dc.FS
    fig, ax = plt.subplots(figsize=(13, 10.5))
    _axes(ax, WINDOW_S)
    fig.tight_layout(rect=(0, 0.17, 1, 0.97))           # room at the bottom for the controls
    # controls [YOU]: heart rate, age, sex; plus model, new person / seed
    s_hr = Slider(fig.add_axes([0.09, 0.10, 0.33, 0.03]), "Heart rate", *HR_RANGE, valinit=gen.hr, valstep=1,
                  valfmt="%d /min")
    s_age = Slider(fig.add_axes([0.09, 0.05, 0.33, 0.03]), "Age", *AGE_RANGE, valinit=gen.age, valstep=1,
                   valfmt="%d years")
    r_model = RadioButtons(fig.add_axes([0.49, 0.025, 0.16, 0.11]), list(gen.models), active=0)
    r_sex = RadioButtons(fig.add_axes([0.67, 0.025, 0.09, 0.11]), list(SEXES), active=list(SEXES).index(gen.sex))
    b_new = Button(fig.add_axes([0.78, 0.085, 0.16, 0.045]), "New person (N)")
    t_seed = TextBox(fig.add_axes([0.84, 0.025, 0.10, 0.045]), "Seed: ", initial=str(gen.seed))

    def show_seed():
        if t_seed.text != str(gen.seed):
            t_seed.set_val(str(gen.seed))

    def new_person(_=None):
        gen.new_seed()
        show_seed()

    def on_seed(text):
        text = text.strip()
        if text.isdigit() and int(text) != gen.seed:
            gen.set(seed=int(text))

    s_hr.on_changed(lambda v: gen.set(hr=v))
    s_age.on_changed(lambda v: gen.set(age=v))
    r_sex.on_clicked(lambda label: gen.set(sex=label))
    r_model.on_clicked(lambda label: gen.set(mode=label))
    b_new.on_clicked(new_person)
    t_seed.on_submit(on_seed)
    fig.canvas.mpl_connect("key_press_event",
                           lambda e: new_person() if e.key == "n" and not t_seed.capturekeystrokes else None)
    lines = [ax.plot(t, data[k], color=COLOR, lw=1.0)[0] for k in range(N_LEADS)]
    info = ax.text(0, 1.012, "", transform=ax.transAxes, fontsize=10)
    state = dict(cursor=0, done=0, t0=None)

    def update(_):
        now = time.perf_counter()
        if state["t0"] is None:
            state["t0"] = now
        m = int(min(max(int((now - state["t0"]) * dc.FS) - state["done"], 0), w // 2))
        if m:
            s = gen.read(m)
            idx = (state["cursor"] + np.arange(m)) % w
            data[:, idx] = s
            data[:, (state["cursor"] + m + np.arange(gap)) % w] = np.nan
            state["cursor"] = (state["cursor"] + m) % w
            state["done"] += m
            for k in range(N_LEADS):
                lines[k].set_ydata(data[k] - k * SPACING_MV)
            info.set_text(f"Synthetic ECG, {gen.describe()}")
        return lines + [info]

    anim = FuncAnimation(fig, update, interval=1000 / FPS, blit=True, cache_frame_data=False)
    fig._controls = (s_hr, s_age, r_model, r_sex, b_new, t_seed)  # keep the widgets alive (otherwise they stop reacting)
    plt.show()
    return anim


if __name__ == "__main__":
    if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "cairo", "template"):
        print("No interactive matplotlib backend (no window possible) -> saving 10 s instead.")
        path = save_strip()
        if sys.platform.startswith("win"):
            os.startfile(os.path.abspath(path))
    else:
        run_live()