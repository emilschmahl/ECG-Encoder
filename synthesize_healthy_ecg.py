"""
main_window.py   (AI-assisted, Claude)

Whole pipeline with the window decomposition:
  1. decompose all healthy PTB-XL records  -> <PREFIX>.csv + <PREFIX>_beats.npy   (skipped if they exist)
  2. figures of one example record (channels of all 12 leads, lead II in detail)
  3. train the conditional VAE                -> cvae_window.pt                    (skipped if it exists)
  4. test reconstruction error, figures: test originals, reconstructions, synthetic beats, training curves
Usage:  python main_window.py
Delete an output file (or set the switch) to recompute that step.
"""
import os
import time

import numpy as np

import ecg_decomposition as dcmp
import ecg_plots as plt
import cvae as cv

DATA_DIR = "ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
PREFIX = "ptbxl_healthy_windows"     # output of step 1
MODEL_PATH = "cvae_window.pt"         # output of step 3
MAX_RECORDS = None                    # e.g. 50 for a quick test; None = all healthy records
EXAMPLE = 0                           # row of the example record in step 2
RETRAIN = False                       # True: train again even if MODEL_PATH exists
EPOCHS = 200

# 1) Decomposition --------------------------------------------------------------
if not os.path.exists(PREFIX + ".csv"):
    healthy = dcmp.select_healthy(DATA_DIR)
    if MAX_RECORDS:
        healthy = healthy.head(MAX_RECORDS)
    print(f"decomposing {len(healthy)} healthy records ...")
    t0 = time.time()
    df, beats = dcmp.decompose_dataframe(DATA_DIR, healthy)
    dcmp.save_results(df, beats, PREFIX)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {PREFIX}.csv, {PREFIX}_beats.npy")
df, beats = dcmp.load_results(PREFIX)
print(f"{len(df)} records, {int((df['error'] != '').sum())} with an error:",
      df.loc[df["error"] != "", "error"].value_counts().to_dict())

# 2) Example figures ------------------------------------------------------------
row = df.iloc[EXAMPLE]
parts = {lead: dcmp.text_to_parts(row[f"{lead}_parts"]) for lead in dcmp.LEADS}
plt.plot_record(beats[EXAMPLE], parts, path="window_example_12_leads.png",
                title=f"ecg_id {row['ecg_id']}: median beats and channels")
plt.plot_lead(beats[EXAMPLE][dcmp.LEAD_II], parts["II"], path="window_example_II.png",
              title=f"ecg_id {row['ecg_id']}, lead II: parts and channels (gray thin = rest)")
counts = {c: int(sum(f"{c}:" in str(t) for t in df["II_parts"])) for c in dcmp.CHANNELS[:-1]}
print("records whose lead II has the channel:", counts)

# 3) cVAE -----------------------------------------------------------------------
X, kept = cv.build_dataset(df, beats)
kept = kept.assign(label="NORM")      # one class name per row; later e.g. "ERV"
classes = sorted(kept["label"].unique())
train_idx, val_idx, test_idx = cv.split_indices(kept, mode="strat_fold")
print(f"cVAE data: {X.shape}, train {len(train_idx)}, validation {len(val_idx)}, test {len(test_idx)}")
if RETRAIN or not os.path.exists(MODEL_PATH):
    model, scaler, hist = cv.train(X, kept["label"].tolist(), classes, train_idx, val_idx, epochs=EPOCHS)
    cv.save_model(MODEL_PATH, model, scaler, extra=dict(prefix=PREFIX))
    hist.to_csv("cvae_window_history.csv", index=False)
    plt.plot_history(hist, path="cvae_window_history.png")
model, scaler = cv.load_model(MODEL_PATH)

# 4) Evaluation and synthesis -----------------------------------------------------
x, x_hat = cv.reconstruct(model, scaler, X[test_idx], "NORM")
rmse = np.sqrt(((x.sum(2) - x_hat.sum(2)) ** 2).mean(axis=(0, 2)))
height = np.ptp(x.sum(2), axis=2).mean(axis=0)
print("test RMSE of the summed beat per lead [mV] (mean beat height):",
      {l: f"{r:.3f} ({h:.2f})" for l, r, h in zip(cv.LEADS_IN, rmse, height)})
plt.plot_beats(x, path="cvae_window_test_original.png", title="Test records: median beats (sum of channels)")
plt.plot_beats(x_hat, path="cvae_window_test_reconstruction.png", title="Test records: reconstruction by the cVAE")
syn = cv.synthesize(model, scaler, "NORM", n=5, seed=0)
plt.plot_beats(syn, path="cvae_window_synthetic_NORM.png", title="Synthetic beats, class NORM (z ~ N(0, I))")
np.save("cvae_window_synthetic_NORM.npy", cv.to_12_leads(cv.synthesize(model, scaler, "NORM", n=100, seed=1)))
print("saved 100 synthetic beats (100, 12 leads, 8 channels, 352) -> cvae_window_synthetic_NORM.npy")