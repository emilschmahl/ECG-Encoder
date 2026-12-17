"""
mask.py   - the ERV mask: what ERV changes compared to healthy persons, learned by its own chain model

NOTE (project rule: mark AI-generated content):
  Code written with the help of Claude (Anthropic).
  [YOU]     your idea or decision
  [AI->YOU] proposed by the AI, chosen by you
  [AI]      detail added by the AI

YOUR APPROACH
  1. Healthy ECGs (group SR) are split into their waves and the chain model (chain.py: one autoencoder
     per wave + chain with heart rate, sex, age) is trained on them: the healthy model.
  2. For every ERV person the healthy twin: the split healthy beat that the healthy model predicts for
     the same heart rate, sex and age (the prediction of the chain, without drawn rest). [YOU]
     (added) Without rest, so that no chance of a drawn twin goes into the mask.
  3. Split mask of every ERV beat = the beat - the twin of its person, wave by wave: the stretched shape
     (8 leads) and the extra numbers (log length, R position). [YOU]
  4. Control correction: the same on healthy persons the healthy model never trained on (folds 9-10);
     their mean (healthy - twin) is the error of the method itself and is subtracted from every mask.
     [YOU] (rule of the first mask)
  5. The split masks are learned by the SAME model: one autoencoder per wave + chain with heart rate,
     sex and age (chain.fit_arrays), folds 1-7 training, 8 validation: the mask model. [YOU]
  6. Synthesis: the healthy model and the mask model generate a split beat for the SAME person (heart
     rate, sex, age); the two are added wave by wave and then glued and summed
     (chain.ChainModel.sample(mask=...)). One mask per person, for all its beats. [YOU]
"""
import numpy as np
import pandas as pd
import torch

import chain
import decomposition as dc


# ================================================================ beats of one group
def beat_data(d, label, folds, limits):
    """Beats of group label (data.BeatData d) in the given folds, chosen like in the chain model
    (chain.beats_used, artifact rule A2 with the given limits). Returns dict(persons (hr, sex, age,
    fold), person number of every beat, shapes {channel: (N, 8, m)} in mV, extras {channel: (N, k)})."""
    idx, person, persons = chain.beats_used(d, label=label)
    bad = chain.artifacts(chain._load_shapes(d, idx), limits=limits)[0]
    idx, person, persons = chain.beats_used(d, drop=idx[bad], label=label)
    keep = np.isin(person, np.flatnonzero(persons.fold.isin(list(folds))))
    idx, person = idx[keep], person[keep]
    sel, person = np.unique(person, return_inverse=True)
    shapes = chain._load_shapes(d, idx)
    return dict(persons=persons.iloc[sel].reset_index(drop=True), person=person,
                shapes={c: x.astype(np.float32) for c, x in shapes.items()}, extras=chain.lengths_of(d.edges[idx]))


# ================================================================ healthy twin and the split masks
@torch.no_grad()
def twin(model, persons):
    """YOUR TWIN: the split healthy beat the healthy model predicts for the heart rate, sex and age of
    each person: the chain predicts the codes one after the other (each from the person and the codes
    predicted before it), the autoencoders decode them. Returns (shapes {channel: (P, 8, m)} in mV,
    extras {channel: (P, k)})."""
    g = model._globals(persons)
    codes = {}
    for k, c in enumerate(chain.ORDER):
        codes[c] = model._predict(k, model._inputs(k, g, codes))
    return model.decode_split(codes)


def split_masks(model, data):
    """YOUR MASK of every beat: beat - healthy twin of its person, wave by wave. Returns (shapes
    {channel: (N, 8, m)}, extras {channel: (N, k)})."""
    sh, ex = twin(model, data["persons"])
    p = data["person"]
    return ({c: data["shapes"][c] - sh[c][p] for c in dc.SHAPED},
            {c: data["extras"][c] - ex[c][p] for c in dc.SHAPED})


# ================================================================ the mask model
class MaskModel:
    """The ERV mask: a chain model trained on the split masks. Built by fit(), drawn by draw()
    (through chain.ChainModel.sample(mask=...))."""

    def __init__(self, model):
        self.model = model                     # chain.ChainModel trained on the masks
        self.info = model.extra or {}

    @classmethod
    def fit(cls, healthy, sick, ctrl, device=None, seed=0, verbose=True):
        """YOUR MASK MODEL from the ERV beats (sick, folds 1-8) and the healthy control beats (ctrl,
        folds 9-10), both output of beat_data; healthy = the healthy model. Returns (mask model, report)."""
        ms, me = split_masks(healthy, sick)
        cs, ce = split_masks(healthy, ctrl)
        # control correction: the mean mask of healthy persons is the error of the method itself
        corr_s = {c: cs[c].mean(0) for c in dc.SHAPED}
        corr_e = {c: ce[c].mean(0) for c in dc.SHAPED}
        ms = {c: (ms[c] - corr_s[c]).astype(np.float32) for c in dc.SHAPED}
        me = {c: me[c] - corr_e[c] for c in dc.SHAPED}
        model, report = chain.fit_arrays(ms, me, sick["person"], sick["persons"], healthy.lengths, device=device,
                                         seed=seed, verbose=verbose, extras_are_lengths=False)
        # (added) for the report: mean mask over the persons, and how large it would be from chance alone
        # (standard error of the difference of the two means of the persons, RMS over the channel, µV)
        per = lambda x, p, n: chain._group_mean(x, p, n)
        P, C = len(sick["persons"]), len(ctrl["persons"])
        mean_s = {c: per(ms[c], sick["person"], P).mean(0) for c in dc.SHAPED}
        chance = {}
        for c in dc.SHAPED:
            vs = per(ms[c], sick["person"], P).var(0, ddof=1) / P
            vc = per(cs[c], ctrl["person"], C).var(0, ddof=1) / C
            chance[c] = 1000 * float(np.sqrt((vs + vc).mean()))
        model.extra = dict(mean_shapes=mean_s, mean_extras={c: per(me[c], sick["person"], P).mean(0) for c in dc.SHAPED},
                           chance=chance, n_sick=P, n_ctrl=C,
                           persons=sick["persons"][chain.GLOBALS].reset_index(drop=True).to_dict("list"))
        return cls(model), report

    # ------------------------------------------------ use
    def draw(self, healthy, persons, rng):
        """One mask per person, from the mask model for the same heart rate, sex and age [YOU]: the
        chain draws the codes (prediction + rest, plausibility limit), the autoencoders decode them.
        Returns (Delta of the shapes {channel: (P, 8, m)} in mV, Delta of the extras {channel: (P, k)})."""
        _, codes = self.model._draw_persons(persons, rng)
        return self.model.decode_split(codes)

    def mean_shapes(self):
        """The mean mask {channel: (8, m)} in mV."""
        return self.info["mean_shapes"]

    def mean_extras(self):
        return self.info["mean_extras"]

    def report(self):
        """How strongly the mean mask changes every channel and lead: RMS in µV (rows channel, columns
        lead), and how large it would be from chance alone (column chance)."""
        rep = pd.DataFrame({c: 1000 * np.sqrt((v ** 2).mean(1)) for c, v in self.mean_shapes().items()},
                           index=dc.INDEPENDENT).T
        rep["chance"] = pd.Series(self.info["chance"])
        return rep.astype(float).round(1)

    def length_change_ms(self, healthy, persons):
        """Mean change of every wave length in ms by the mean mask, for the twins of the given persons."""
        _, ex = twin(healthy, persons)
        de = self.mean_extras()
        return {c: float(np.mean(np.exp(ex[c][:, 0] + de[c][0]) - np.exp(ex[c][:, 0])))
                for c in ("P", "QRS", "J", "ST", "T")}

    def random_persons(self, n, seed=0):
        """n persons with the heart rate, sex and age of the real ERV persons of the mask."""
        return pd.DataFrame(self.info["persons"]).sample(n, replace=True, random_state=seed).reset_index(drop=True)

    def reset_counts(self):
        for g in self.model.c_real.values():
            g.pulled = g.total = 0

    def counts(self):
        """Share of drawn masks pulled back by the plausibility limit of the mask model (about 1 %)."""
        return {c: g.pulled / max(g.total, 1) for c, g in self.model.c_real.items()}

    # ------------------------------------------------ saving
    def save(self, path):
        self.model.save(path)

    @classmethod
    def load(cls, path):
        return cls(chain.ChainModel.load(path))