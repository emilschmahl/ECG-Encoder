"""
6_mask.py   - your second approach: healthy model + ERV mask (mask.py), compared with the direct ERV model

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic).
  [YOU] your idea or decision   [AI->YOU] proposed by the AI, chosen by you   [AI] detail added by the AI

Usage:  python 6_mask.py   (needs 1_prepare.py with the groups ERV and SR, 2_train.py and 3_evaluate.py)
  1. healthy model: the chain model trained on the SR persons, folds 1-7, validation 8 [YOU]
                                          -> result/SR_model.pt (trained once; delete it to train again;
                                             trained again by itself if the shape format changed)
  2. ERV mask: split mask of every ERV beat (folds 1-8) = beat - healthy twin, control-corrected with
     the healthy persons of folds 9-10; the mask model (same chain model) is trained on these masks [YOU]
                                          -> result/mask_ERV.pt, result/mask_ERV_channels.csv
  3. checks with 200 synthetic ERV persons (healthy model + mask), 10 beats each [AI]
  4. support vector machine [AI]: the real ERV test persons (folds 9-10) against healthy model + mask,
     with the same test beats, features and settings as 3_evaluate.py, side by side with the direct
     model (result/eval_svm.csv)          -> result/eval_mask_svm.csv, result/eval_mask_svm.png
  5. pictures [AI]                        -> result/mask_ERV_effect.png  (healthy twin with and without the mask)
                                             result/eval_mask_mean_beat.png  (real, direct, healthy + mask)
"""
import importlib
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import chain
import config as cf
import data
import decomposition as dc
import mask as mk

ev = importlib.import_module("3_evaluate")
TRAIN_FOLDS = range(1, 9)     # [AI->YOU] ERV persons the mask learns from; folds 9-10 stay for the test
CONTROL_FOLDS = (9, 10)       # [YOU] healthy persons the healthy model never trained on
SHOW_LEADS = ["II", "V2", "V5"]

t_start = time.time()
d = data.BeatData()
if "SR" not in set(d.table.label):
    raise SystemExit("no SR beats in result/parts - add the group SR in config.py, delete result/parts, run 1_prepare.py")
if not os.path.exists(cf.res("ERV_model.pt")):
    raise SystemExit("result/ERV_model.pt missing - run 2_train.py first")
erv_model = chain.ChainModel.load(cf.res("ERV_model.pt"))

# 1) healthy model --------------------------------------------------------------------------------
print("[1/5] Healthy model (chain model on the SR persons)")
if os.path.exists(cf.res("SR_model.pt")) and chain.ChainModel.shape_format_of(cf.res("SR_model.pt")) == dc.SHAPE_FORMAT:
    healthy = chain.ChainModel.load(cf.res("SR_model.pt"))
    print("      loaded: result/SR_model.pt")
else:
    healthy, report = chain.fit(d, seed=cf.SEED, label="SR")
    healthy.save(cf.res("SR_model.pt"))
    print("      autoencoders (validation):")
    print("\n".join("        " + line for line in report["ae"].round(1).to_string().splitlines()))
    print("      model saved: result/SR_model.pt")
if dict(healthy.lengths) != dict(d.lengths):
    raise SystemExit("the shape lengths of result/parts differ from result/SR_model.pt - delete it and run again")

# 2) mask -----------------------------------------------------------------------------------------
print("[2/5] ERV mask model (chain model on the split masks)")
sick = mk.beat_data(d, "ERV", TRAIN_FOLDS, erv_model.artifact_limits)
ctrl = mk.beat_data(d, "SR", CONTROL_FOLDS, healthy.artifact_limits)
print(f"      masks of {len(sick['person'])} ERV beats ({len(sick['persons'])} persons, folds "
      f"{TRAIN_FOLDS.start}-{TRAIN_FOLDS.stop - 1}); control: {len(ctrl['person'])} healthy beats "
      f"({len(ctrl['persons'])} persons, folds {CONTROL_FOLDS[0]}-{CONTROL_FOLDS[-1]})")
mask, mreport = mk.MaskModel.fit(healthy, sick, ctrl, seed=cf.SEED)
mask.save(cf.res("mask_ERV.pt"))
print("      mask autoencoders (validation):")
print("\n".join("        " + line for line in mreport["ae"].round(2).to_string().splitlines()))
print("      gates of the mask chain (0 = input not used):")
print("\n".join("        " + line for line in mreport["gates"].round(2).to_string().splitlines()))
rep = mask.report()
rep.to_csv(cf.res("mask_ERV_channels.csv"))
print("      mean mask per channel and lead (RMS in µV; chance = size from chance alone):")
print("\n".join("        " + line for line in rep.to_string().splitlines()))
print("      mean change of the wave lengths by the mask (ms): "
      + ", ".join(f"{c} {v:+.1f}" for c, v in mask.length_change_ms(healthy, sick["persons"]).items()))
print("      mask saved: result/mask_ERV.pt, table: result/mask_ERV_channels.csv")

# 3) checks ---------------------------------------------------------------------------------------
print("[3/5] Checks with 200 synthetic ERV persons (healthy model + mask), 10 beats each")
persons = mask.random_persons(200, seed=cf.SEED)
mask.reset_counts()
out = healthy.sample(persons, n_beats=10, seed=cf.SEED, mask=mask)
print("      plausibility limit acted (share of draws, about 0.01 expected):")
print("        " + ", ".join(f"{k} {v:.3f}" for k, v in out["limits"].items())
      + ", " + ", ".join(f"mask {k} {v:.3f}" for k, v in mask.counts().items()))
idx, _, persons_all = chain.beats_used(d, label="ERV")
real_ms = chain.lengths_of(d.edges[idx[d.table.strat_fold.to_numpy()[idx] <= TRAIN_FOLDS.stop - 1]])
lengths = pd.DataFrame({"real ERV": {c: float(np.median(np.exp(real_ms[c][:, 0]))) for c in ("P", "QRS", "J", "ST", "T")},
                        "healthy + mask": {c: float(np.median(v)) for c, v in out["lengths"].items()}}).round(0)
print("      median segment length in ms:")
print("\n".join("        " + line for line in lengths.to_string().splitlines()))

# 4) support vector machine -------------------------------------------------------------------------
print(f"[4/5] Support vector machine: real vs healthy + mask ({ev.REPEATS} x 5-fold cross-validation by persons)")
idx, person, persons = ev.real_test_beats(d, erv_model)
print(f"      {len(idx)} real beats of {len(np.unique(person))} test persons (folds {ev.TEST_FOLDS}), same as 3_evaluate.py")
mask.reset_counts()
s_beats, s_edges, s_shapes, s_timing = ev.synthetic_test_beats(healthy, persons, person, mask=mask)
r_beats, r_edges, r_shapes = d.beats(idx), d.edges[idx], d.shapes(idx)
r_ext = chain.lengths_of(r_edges)
r_timing = np.c_[np.c_[[r_ext[c][:, 0] for c in ("P", "QRS", "J", "ST", "T")]].T, r_ext["QRS"][:, 1]]
y = np.r_[np.zeros(len(r_beats)), np.ones(len(s_beats))]
groups = np.r_[person, person + 100000]
sets = {"whole beat": (ev.whole_beat(r_beats, r_edges), ev.whole_beat(s_beats, s_edges)),
        "timing": (r_timing, s_timing),
        **{c: (ev.shape_points(r_shapes[c]), ev.shape_points(s_shapes[c])) for c in chain.ORDER}}
rows = []
for name, (xr, xs) in sets.items():
    mean, sd = ev.svm_auc(np.r_[xr, xs], y, groups)
    rows.append(dict(features=name, auc_mask=mean, auc_mask_sd=sd))
res = pd.DataFrame(rows)
if os.path.exists(cf.res("eval_svm.csv")):
    direct = pd.read_csv(cf.res("eval_svm.csv")).rename(columns={"auc": "auc_direct", "auc_sd": "auc_direct_sd"})
    res = res.merge(direct, on="features", how="left")
else:
    res["auc_direct"] = res["auc_direct_sd"] = np.nan
    print("      result/eval_svm.csv missing - run 3_evaluate.py for the direct model")
print(f"      {'features':<12} {'direct':>14} {'healthy + mask':>18}")
for r in res.itertuples():
    print(f"      {r.features:<12} {r.auc_direct:>6.2f} +- {r.auc_direct_sd:.2f} {r.auc_mask:>10.2f} +- {r.auc_mask_sd:.2f}")
res.round(3).to_csv(cf.res("eval_mask_svm.csv"), index=False)

# 5) pictures ---------------------------------------------------------------------------------------
print("[5/5] Pictures")
# a) how the mask changes the healthy twin of the average ERV training person
avg = pd.DataFrame({k: [np.nanmean(sick["persons"][k].to_numpy(float))] for k in chain.GLOBALS})
tw_s, tw_e = mk.twin(healthy, avg)
ms = mask.mean_shapes()
me = {c: v[None] for c, v in mask.mean_extras().items()}
beat_h = dc.from_shapes(tw_s, chain.glue(tw_e)).sum(2)[0]
beat_m = dc.from_shapes({c: tw_s[c] + ms[c][None] for c in tw_s}, chain.glue({c: tw_e[c] + me[c] for c in tw_e})).sum(2)[0]
t = (np.arange(dc.N_T) - dc.N_PRE) / dc.FS
sl = slice(dc.N_PRE + int(ev.WINDOW_MS[0] * dc.FS / 1000), dc.N_PRE + int(ev.WINDOW_MS[1] * dc.FS / 1000))
h12, m12 = dc.to_12_leads(beat_h[None])[0], dc.to_12_leads(beat_m[None])[0]
fig, axes = plt.subplots(1, len(SHOW_LEADS), figsize=(13, 3.6), sharex=True)
for ax, lead in zip(axes, SHOW_LEADS):
    k = dc.LEADS.index(lead)
    ax.plot(t[sl], h12[k, sl], color="#555555", lw=1.6, label="healthy twin")
    ax.plot(t[sl], m12[k, sl], color="#D55E00", lw=1.6, label="healthy twin + mean ERV mask")
    ax.set_title(lead, loc="left", fontsize=10)
    ax.set_xlabel("Time from R [s]")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("mV")
axes[0].legend(frameon=False)
fig.suptitle("Healthy twin of the average ERV person, with and without the mean mask", x=0.01, ha="left", fontsize=10)
fig.tight_layout()
fig.savefig(cf.res("mask_ERV_effect.png"), dpi=130)
plt.close(fig)

# b) SVM: direct vs healthy + mask
fig, ax = plt.subplots(figsize=(8, 4.2))
pos = np.arange(len(res))[::-1]
ax.barh(pos + 0.18, res.auc_direct - 0.5, left=0.5, xerr=res.auc_direct_sd, height=0.34, color="#0072B2",
        label="direct ERV model", error_kw=dict(lw=1, capsize=2))
ax.barh(pos - 0.18, res.auc_mask - 0.5, left=0.5, xerr=res.auc_mask_sd, height=0.34, color="#E69F00",
        label="healthy model + mask", error_kw=dict(lw=1, capsize=2))
ax.axvline(0.5, color="black", lw=0.8)
ax.set_yticks(pos, res.features)
ax.set_xlim(0.3, 1.0)
ax.set_xlabel("AUC real vs synthetic (0.5 = indistinguishable, 1.0 = always told apart)")
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(cf.res("eval_mask_svm.png"), dpi=130)
plt.close(fig)

# c) mean test beat: real, direct, healthy + mask
d_beats, _, _, _ = ev.synthetic_test_beats(erv_model, persons, person)
r12, d12, s12 = dc.to_12_leads(r_beats), dc.to_12_leads(d_beats), dc.to_12_leads(s_beats)
fig, axes = plt.subplots(1, len(SHOW_LEADS), figsize=(13, 3.6), sharex=True)
for ax, lead in zip(axes, SHOW_LEADS):
    k = dc.LEADS.index(lead)
    for x, color, label in ((r12, "#555555", "real ERV"), (d12, "#0072B2", "direct ERV model"),
                            (s12, "#E69F00", "healthy model + mask")):
        ax.plot(t[sl], x[:, k, sl].mean(0), color=color, lw=1.4, label=label)
    ax.set_title(lead, loc="left", fontsize=10)
    ax.set_xlabel("Time from R [s]")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("mV")
axes[0].legend(frameon=False)
fig.suptitle(f"Mean test beat of {len(np.unique(person))} ERV test persons", x=0.01, ha="left", fontsize=10)
fig.tight_layout()
fig.savefig(cf.res("eval_mask_mean_beat.png"), dpi=130)
plt.close(fig)
print("      saved: result/mask_ERV_effect.png, result/eval_mask_svm.png, result/eval_mask_mean_beat.png")
print(f"Done in {data.duration(time.time() - t_start)}")