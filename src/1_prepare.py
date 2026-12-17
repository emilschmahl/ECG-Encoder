"""
1_prepare.py   - step 1: decompose the ERV records into beats, channels and shapes

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic).

Usage:  python 1_prepare.py        (settings and paths: config.py)
  groups: ERV and the healthy group SR (sinus rhythm only, for the mask in 6_mask.py)
  1. chooses the records (groups of config.ARYTM_GROUPS)
  2. decomposes every record (decomposition.py) and saves the beats   -> result/parts/
     (skipped if result/parts already holds a decomposition; delete the folder to decompose again)
  3. fixed length of every shape from the ERV beats (95 % quantile) and the shapes of all beats
  4. checks: lengths of the channels per group, and pictures of example records -> result/check_*.png
"""
import os
import time

import numpy as np
import pandas as pd

import config as cf
import data
import decomposition as dc
import plots

t_start = time.time()
if not os.path.isdir(cf.ARYTM_DIR):
    raise SystemExit(f"database not found: {cf.ARYTM_DIR}\n-> set the path in config.py")

# 1) and 2) choose the records and decompose them -------------------------------------------------
if data.is_decomposed() and set(pd.read_csv(data.PART + "_records.csv", usecols=["label"]).label) != set(cf.ARYTM_GROUPS):
    raise SystemExit("result/parts holds other groups than config.ARYTM_GROUPS - delete result/parts and run again")
if data.is_decomposed():
    print("[1/4] Selecting records")
    print("      skipped, records already decomposed")
    print("[2/4] Decomposing records")
    print("      skipped, to decompose again delete result/parts")
else:
    print("[1/4] Selecting records")
    records = data.arytm_records()
    if cf.MAX_RECORDS:
        records = records.head(cf.MAX_RECORDS)
    print(f"      {len(records)} records selected")
    print("[2/4] Decomposing records")
    t0 = time.time()
    beat_df, rec_df, beats = data.decompose_records(records)
    data.save_decomposition(beat_df, rec_df, beats)
    bad = rec_df.error != ""
    print(f"      {len(beat_df)} beats in {data.duration(time.time() - t0)}")
    print(f"      beats removed (invalid or flat lead): {int(rec_df.n_bad_leads.sum())}")
    print(f"      records without usable beats: {int(bad.sum())}")
    for reason, n in rec_df.loc[bad, "error"].value_counts().head(3).items():
        print(f"        {n:>4} x {reason[:70]}")

# 3) shape lengths from the beats of LENGTH_GROUP, then the shapes of all beats -----------------
print("[3/4] Channel lengths and shapes")
beat_df = pd.read_csv(data.PART + "_beats.csv", low_memory=False)
edges = data.edges_of(beat_df)
lengths = dc.shape_lengths(edges[(beat_df.label == cf.LENGTH_GROUP).to_numpy()])
old = data.load_lengths() if os.path.exists(os.path.join(cf.PARTS_DIR, "shape_lengths.json")) else None
data.save_lengths(lengths)
print(f"      fixed lengths ({cf.LENGTH_GROUP} beats, samples, 95 % quantile): " + ", ".join(f"{c} {n}" for c, n in lengths.items()))
if old != lengths or not os.path.exists(data.PART + "_shape_T.npy") or data.shape_format() != dc.SHAPE_FORMAT:
    print("      computing the shapes")
    data.save_shapes(np.load(data.PART + "_beats.npy", mmap_mode="r"), edges, lengths)
else:
    print("      skipped, shapes already computed with these lengths and this format")

# 4) checks ---------------------------------------------------------------------------------------
print("[4/4] Checks")
d = data.BeatData()
tm, tab = d.timing(), d.table
stats = pd.DataFrame({"beats": tab.groupby(["db", "label"]).size(),
                      "P+PR_ms": (tm.QRS_on - tm.P_on).groupby([tab.db, tab.label]).median(),
                      "QRS_ms": (tm.J_on - tm.QRS_on).groupby([tab.db, tab.label]).median(),
                      "J_ms": (tm.ST_on - tm.J_on).groupby([tab.db, tab.label]).median(),
                      "QT_ms": (tm.T_end - tm.QRS_on).groupby([tab.db, tab.label]).median(),
                      "T_ms": (tm.T_end - tm.T_on).groupby([tab.db, tab.label]).median(),
                      "P_present_%": (100 * (tm.QRS_on > tm.P_on)).groupby([tab.db, tab.label]).mean(),
                      "T_present_%": (100 * (tm.T_end > tm.T_on)).groupby([tab.db, tab.label]).mean(),
                      "HR": tab.hr.groupby([tab.db, tab.label]).median()}).round(0)
print("      medians per group:")
print("\n".join("      " + line for line in stats.to_string().splitlines()))
stats.to_csv(cf.res("check_channel_lengths.csv"))
rec = pd.read_csv(data.PART + "_records.csv", low_memory=False)
rec = rec[rec.error.isna() | (rec.error == "")]
for k, row in enumerate(rec.head(2).itertuples()):
    plots.plot_record(data.read_ecg(row.filename), cf.res(f"check_record_{k}.png"), title=f"{row.label} record {row.record}")
i = 0
plots.plot_beat(d.beats([i])[0], d.edges[i], cf.res("check_beat.png"), title=f"{tab.db[i]} record {tab.record[i]}, one beat")
print("      table saved: result/check_channel_lengths.csv")
print("      pictures saved: result/check_record_0.png, result/check_record_1.png, result/check_beat.png")
print(f"Done in {data.duration(time.time() - t_start)}")