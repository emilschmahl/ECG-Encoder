"""
2_train.py   - step 2: train the chain model on the ERV persons and check it

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic).
  [YOU] your idea or decision   [AI->YOU] proposed by the AI, chosen by you   [AI] detail added by the AI

Usage:  python 2_train.py        (needs step 1: python 1_prepare.py)
  1. trains the chain model (chain.py) on the ERV beats: folds 1-7 training, fold 8 validation
  2. saves the model                          -> result/ERV_model.pt
  3. saves the training report                -> result/ERV_autoencoders.csv  (shape and length error per channel)
                                                 result/ERV_lambda_search.csv
                                                 result/ERV_gates.csv         (which wave depends on which)
     and prints how broad prediction and rest are compared with the real persons
  4. draws 200 persons with 10 beats each and checks [AI]:
       - how often the plausibility limit acts (about 1 % expected)
       - median length of every segment, synthetic vs real training beats
  5. pictures of synthetic beats              -> result/check_synth_<k>.png
"""
import time

import numpy as np
import pandas as pd

import chain
import config as cf
import data
import plots

t_start = time.time()
print("[1/3] Training the chain model")
d = data.BeatData()
model, report = chain.fit(d, seed=cf.SEED)
model.save(cf.res("ERV_model.pt"))
report["ae"].round(2).to_csv(cf.res("ERV_autoencoders.csv"))
report["lambda_search"].to_csv(cf.res("ERV_lambda_search.csv"), index=False)
report["gates"].round(3).to_csv(cf.res("ERV_gates.csv"))
print("      model saved: result/ERV_model.pt")

print("[2/3] Report")
print("      autoencoders (validation):")
print("\n".join("        " + line for line in report["ae"].round(1).to_string().splitlines()))
print("      width of the drawn persons (1.0 = as broad as the real persons; above 1 = the limit has to act):")
print("\n".join("        " + line for line in report["spread"].round(2).to_string().splitlines()))
print("      gates (0 = input not used):")
print("\n".join("        " + line for line in report["gates"].round(2).to_string().splitlines()))

print("[3/3] Checks with 200 synthetic persons, 10 beats each")
persons = model.random_persons(200, seed=cf.SEED)
out = model.sample(persons, n_beats=10, seed=cf.SEED)
print("      plausibility limit acted (share of draws, about 0.01 expected):")
print("        " + ", ".join(f"{k} {v:.3f}" for k, v in out["limits"].items()))
lengths = pd.DataFrame({"real": report["real_lengths_ms"],
                        "synthetic": {c: float(np.median(v)) for c, v in out["lengths"].items()}}).round(0)
print("      median segment length in ms:")
print("\n".join("        " + line for line in lengths.to_string().splitlines()))
for k in range(3):
    p = persons.iloc[k]
    sex = "sex unknown" if pd.isna(p.sex) else ("female" if p.sex else "male")
    age = "age unknown" if pd.isna(p.age) else f"{p.age:.0f} years"
    plots.plot_beat(out["beats"][k, 0], np.round(out["edges"][k, 0]).astype(int), cf.res(f"check_synth_{k}.png"),
                    title=f"synthetic ERV person {k}: HR {p.hr:.0f}/min, {sex}, {age}")
print("      pictures saved: result/check_synth_0.png, result/check_synth_1.png, result/check_synth_2.png")
print(f"Done in {data.duration(time.time() - t_start)}")