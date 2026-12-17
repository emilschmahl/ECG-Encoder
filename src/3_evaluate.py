"""
3_evaluate.py   - step 3: can a support vector machine tell real from synthetic ERV beats?

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic).
  [YOU] your idea or decision   [AI->YOU] proposed by the AI, chosen by you   [AI] detail added by the AI

Idea [YOU]: check the synthetic ECGs with a support vector machine. Test [AI->YOU]: a classifier gets
real and synthetic beats and has to tell them apart. If it cannot, the synthetic beats look real.
  - Real beats: ERV persons of the test folds 9-10 (never used by any part of the model), the same
    beats the model would use (P and T found, no artifact).
  - Synthetic beats: for every real test person one synthetic person with the same heart rate, sex and
    age, with as many beats as the real person has.
  - Classifier [AI]: support vector machine with RBF kernel (scikit-learn SVC, C = 1, gamma = "scale"),
    features standardised. 5-fold cross-validation split by persons (no person in training and test
    at once), repeated 5 times with other splits.
  - Result: AUC = how well the scores separate real from synthetic. 0.5 = cannot tell them apart (goal),
    1.0 = always tells them apart. Mean +- standard deviation over the 5 repetitions.
  - Feature sets [AI], to see WHERE a difference lies:
      whole beat   the 8 leads from 250 ms before to 450 ms after R, 50 Hz (mean over 10 samples),
                   zero outside P start .. T end (so only the waves count, not the baseline between beats)
      timing       log length of P, QRS, J, ST, T and the position of R inside the QRS
      P ... T      the stretched shape of one channel (8 leads, 20 points each: means over 20 equal parts)
      whole beat, real through autoencoders
                   as "whole beat", but the real beats are first passed through the autoencoders (encoded
                   and decoded). The autoencoders smooth away noise and small details; this row compares
                   synthetic with real beats that went through the same smoothing, so it tests only the
                   drawing of new persons (the chain), not the autoencoders
      control      real vs real: the real test persons split at random into two halves. Shows which AUC
                   comes from chance alone with this number of persons.
Usage:  python 3_evaluate.py      (needs result/ERV_model.pt from python 2_train.py)
Output: result/eval_svm.csv        AUC per feature set
        result/eval_svm.png        the same as a picture
        result/eval_mean_beat.png  mean beat of all real vs all synthetic test beats (II, V2, V5)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import chain
import config as cf
import data
import decomposition as dc

TEST_FOLDS = (9, 10)        # [AI->YOU] persons no part of the model has seen
REPEATS = 5                 # [AI] repetitions of the cross-validation with other splits
WINDOW_MS = (-250, 450)     # [AI] part of the beat used for "whole beat", relative to R
DOWN = 10                   # [AI] 500 Hz -> 50 Hz for "whole beat"
SHAPE_POINTS = 20           # [AI] points per lead for the channel shapes
SHOW_LEADS = ["II", "V2", "V5"]


# ================================================================ data
def real_test_beats(d, model):
    """Real ERV beats of the test persons, chosen like in the training (chain.beats_used, artifact rule
    with the limits of the model). Returns (beat rows, person number per beat, person table)."""
    idx, person, persons = chain.beats_used(d, label="ERV")
    bad = chain.artifacts(chain._load_shapes(d, idx), limits=model.artifact_limits)[0]
    idx, person, persons = chain.beats_used(d, drop=idx[bad], label="ERV")
    test = np.flatnonzero(persons.fold.isin(TEST_FOLDS))
    keep = np.isin(person, test)
    return idx[keep], person[keep], persons


def synthetic_test_beats(model, persons, person, mask=None):
    """For every real test person one synthetic person with the same heart rate, sex and age and as
    many beats (mask: healthy model + mask, see 6_mask.py). Returns beats (N, 8, N_T), edges (N, 8),
    shapes {channel: (N, 8, m)}, timing (N, 6)."""
    beats, edges, shapes, timing = [], [], {c: [] for c in dc.SHAPED}, []
    for p in np.unique(person):
        n = int((person == p).sum())
        res = model.sample(persons.iloc[[p]][chain.GLOBALS], n_beats=n, seed=cf.SEED + 1000 + int(p), mask=mask)
        beats.append(res["beats"][0])
        edges.append(res["edges"][0])
        for c in dc.SHAPED:
            shapes[c].append(res["shapes"][c][0])
        timing.append(np.c_[np.log(np.c_[[res["lengths"][c][0] for c in ("P", "QRS", "J", "ST", "T")]].T),
                            res["r_pos"][0]])
    return (np.concatenate(beats), np.concatenate(edges), {c: np.concatenate(v) for c, v in shapes.items()},
            np.concatenate(timing))


@torch.no_grad()
def through_autoencoders(model, shapes, edges):
    """Real beats passed through the autoencoders: shapes and lengths encoded and decoded, glued and
    placed like synthetic beats -> beats (N, 8, N_T), edges (N, 8)."""
    ext = chain.lengths_of(edges)
    codes = {c: chain.encode(model.aes[c], shapes[c], (ext[c] - model.e_mean[c]) / model.e_std[c],
                             model.scales[c], "cpu") for c in dc.SHAPED}
    out = model.decode(codes)
    return out["beats"], out["edges"]


# ================================================================ features
def whole_beat(beats, edges):
    """8 leads, WINDOW_MS around R, zero outside P start .. T end, 50 Hz -> (N, features)."""
    t = np.arange(dc.N_T)[None, :]
    inside = (t >= edges[:, 1:2]) & (t < edges[:, 6:7])
    x = np.asarray(beats, np.float32) * inside[:, None, :]
    a = dc.N_PRE + int(WINDOW_MS[0] * dc.FS / 1000)
    b = dc.N_PRE + int(WINDOW_MS[1] * dc.FS / 1000)
    b = a + (b - a) // DOWN * DOWN
    x = x[:, :, a:b]
    return x.reshape(len(x), x.shape[1], -1, DOWN).mean(-1).reshape(len(x), -1)


def shape_points(shape):
    """Stretched shape (N, 8, m) -> (N, 8 * SHAPE_POINTS): mean over SHAPE_POINTS equal parts."""
    cuts = np.linspace(0, shape.shape[-1], SHAPE_POINTS + 1).astype(int)
    return np.stack([shape[:, :, a:b].mean(-1) for a, b in zip(cuts[:-1], cuts[1:])], -1).reshape(len(shape), -1)


# ================================================================ classifier
def svm_auc(X, y, groups):
    """[AI] RBF support vector machine, 5-fold cross-validation split by persons, REPEATS times.
    Returns (mean AUC, standard deviation of the AUC over the repetitions)."""
    aucs = []
    for rep in range(REPEATS):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        score = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
            clf.fit(X[tr], y[tr])
            score[te] = clf.decision_function(X[te])
        aucs.append(roc_auc_score(y, score))
    return float(np.mean(aucs)), float(np.std(aucs))


# ================================================================ main
def main():
    t_start = time.time()
    print("[1/4] Loading the model and the real test beats")
    model = chain.ChainModel.load(cf.res("ERV_model.pt"))
    d = data.BeatData()
    if dict(d.lengths) != dict(model.lengths):
        raise SystemExit("the shape lengths of result/parts differ from the model - run python 2_train.py again")
    idx, person, persons = real_test_beats(d, model)
    print(f"      {len(idx)} real beats of {len(np.unique(person))} test persons (folds {TEST_FOLDS})")

    print("[2/4] Generating the synthetic test beats")
    s_beats, s_edges, s_shapes, s_timing = synthetic_test_beats(model, persons, person)
    r_beats, r_edges = d.beats(idx), d.edges[idx]
    r_shapes = d.shapes(idx)
    r_ext = chain.lengths_of(r_edges)
    r_timing = np.c_[np.c_[[r_ext[c][:, 0] for c in ("P", "QRS", "J", "ST", "T")]].T, r_ext["QRS"][:, 1]]
    print(f"      {len(s_beats)} synthetic beats")

    print(f"[3/4] Support vector machine: real vs synthetic ({REPEATS} x 5-fold cross-validation by persons)")
    y = np.r_[np.zeros(len(r_beats)), np.ones(len(s_beats))]
    groups = np.r_[person, person + 100000]                       # the synthetic twin is its own person
    sets = {"whole beat": (whole_beat(r_beats, r_edges), whole_beat(s_beats, s_edges)),
            "timing": (r_timing, s_timing),
            **{c: (shape_points(r_shapes[c]), shape_points(s_shapes[c])) for c in chain.ORDER}}
    a_beats, a_edges = through_autoencoders(model, r_shapes, r_edges)
    sets["whole beat, real through autoencoders"] = (whole_beat(a_beats, a_edges), whole_beat(s_beats, s_edges))
    rows = []
    for name, (xr, xs) in sets.items():
        mean, sd = svm_auc(np.r_[xr, xs], y, groups)
        rows.append(dict(features=name, auc=mean, auc_sd=sd))
        print(f"      {name:<38} AUC {mean:.2f} +- {sd:.2f}")
    # control: real vs real, the test persons split at random into two halves
    rng = np.random.default_rng(cf.SEED)
    ids = np.unique(person)
    half = np.isin(person, rng.choice(ids, len(ids) // 2, replace=False)).astype(float)
    mean, sd = svm_auc(whole_beat(r_beats, r_edges), half, person)
    rows.append(dict(features="control: real vs real", auc=mean, auc_sd=sd))
    print(f"      {'control: real vs real (whole beat)':<38} AUC {mean:.2f} +- {sd:.2f}")
    res = pd.DataFrame(rows)
    res.round(3).to_csv(cf.res("eval_svm.csv"), index=False)

    print("[4/4] Pictures")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    pos = np.arange(len(res))[::-1]
    ax.barh(pos, res.auc - 0.5, left=0.5, xerr=res.auc_sd, color=["#0072B2"] * (len(res) - 1) + ["#999999"],
            height=0.6, error_kw=dict(lw=1, capsize=3))
    ax.axvline(0.5, color="black", lw=0.8)
    ax.set_yticks(pos, res.features)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("AUC real vs synthetic (0.5 = indistinguishable, 1.0 = always told apart)")
    ax.set_title(f"SVM on {len(np.unique(person))} test persons ({len(idx)} real, {len(s_beats)} synthetic beats)",
                 loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(cf.res("eval_svm.png"), dpi=130)
    plt.close(fig)

    r12, s12 = dc.to_12_leads(r_beats), dc.to_12_leads(s_beats)
    t = (np.arange(dc.N_T) - dc.N_PRE) / dc.FS
    sl = slice(dc.N_PRE + int(WINDOW_MS[0] * dc.FS / 1000), dc.N_PRE + int(WINDOW_MS[1] * dc.FS / 1000))
    fig, axes = plt.subplots(1, len(SHOW_LEADS), figsize=(13, 3.6), sharex=True)
    for ax, lead in zip(axes, SHOW_LEADS):
        k = dc.LEADS.index(lead)
        for x, color, label in ((r12, "#555555", "real"), (s12, "#0072B2", "synthetic")):
            m, q1, q3 = x[:, k, sl].mean(0), *np.percentile(x[:, k, sl], [25, 75], axis=0)
            ax.fill_between(t[sl], q1, q3, color=color, alpha=0.15, lw=0)
            ax.plot(t[sl], m, color=color, lw=1.4, label=label)
        ax.set_title(lead, loc="left", fontsize=10)
        ax.set_xlabel("Time from R [s]")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("mV")
    axes[0].legend(frameon=False)
    fig.suptitle("Mean test beat (line) and middle 50 % of the beats (band)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(cf.res("eval_mean_beat.png"), dpi=130)
    plt.close(fig)
    print("      saved: result/eval_svm.csv, result/eval_svm.png, result/eval_mean_beat.png")
    print(f"Done in {data.duration(time.time() - t_start)}")


if __name__ == "__main__":
    main()