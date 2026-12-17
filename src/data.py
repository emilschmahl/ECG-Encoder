"""
data.py   - reads the ERV records of the arrhythmic database, decomposes them into beats and saves them

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic).
Marks:  [YOU]       your idea or decision
        [AI->YOU]   proposed by the AI, chosen by you
        [AI]        detail added by the AI

Files written to result/ and result/parts/:
  arytm_index.csv           one row per header file of the database: record, file, age, sex, diagnosis codes
  arytm_records.csv         one row per chosen record: label, age, sex, fold, number of beats, number of
                            beats removed because of an invalid or flat lead, error
  arytm_beats.csv           one row per beat: record, label, age, sex, fold, number of the beat in the
                            record, position of R, RR interval before / after, heart rate, the 8 edges
  arytm_beats.npy           the beats: (number of beats, 8 independent leads, 800 samples), float16, R at sample 350
  arytm_shape_<channel>.npy the channels P, QRS, J, ST, T stretched to a fixed length: (beats, 8, length), float16
  shape_lengths.json        the fixed length of every channel in samples
"""
import json
import os
import time
import warnings
import zlib

import numpy as np
import pandas as pd
import wfdb

import config as cf
import decomposition as dc

# The headers of the database contain a date in a format wfdb does not know; wfdb warns about it for
# every file. The date is not used, so the warning is switched off. [AI]
warnings.filterwarnings("ignore", message="The base (time|date) is not a valid")

PART = os.path.join(cf.PARTS_DIR, "arytm")                       # beginning of every file name in result/parts
LEAD_IDX = [dc.LEADS.index(l) for l in dc.INDEPENDENT]           # positions of I, II, V1-V6 among the 12 leads [YOU]


# ---------------------------------------------------------------- choosing the records
def _rel(path):
    """Path relative to the project folder, for messages."""
    return os.path.relpath(path, cf.ROOT_DIR)


def duration(seconds):
    """Seconds as readable text: "40 s" or "3.5 min"."""
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.1f} min"


def _sex(v):
    """Sex as a number: 0 = male, 1 = female, NaN = not given. [AI]"""
    v = str(v).strip().lower()
    return 0.0 if v in ("male", "m") else 1.0 if v in ("female", "f") else np.nan


def _condition_codes():
    """Reads ConditionNames_SNOMED-CT.csv of the database: abbreviation (e.g. ERV) -> SNOMED code
    (e.g. 428417006). [AI]"""
    t = pd.read_csv(os.path.join(cf.ARYTM_DIR, "ConditionNames_SNOMED-CT.csv"))
    t.columns = [c.strip() for c in t.columns]
    acr = [c for c in t.columns if "acronym" in c.lower()][0]
    code = [c for c in t.columns if "snomed" in c.lower()][0]
    return dict(zip(t[acr].astype(str).str.strip(), t[code].astype(str).str.strip()))


def arytm_index():
    """Reads every header file (.hea) below WFDBRecords. From the comment lines of a header it takes
    the age (#Age), the sex (#Sex) and the diagnosis codes (#Dx, SNOMED codes separated by commas).
    Result: one row per record with record name, file path, age, sex, codes. The table is saved as
    result/arytm_index.csv; if this file exists, it is read instead of the headers. [AI]"""
    cache = cf.res("arytm_index.csv")
    if os.path.exists(cache):
        print(f"      header table: {_rel(cache)}")
        return pd.read_csv(cache, dtype={"dx": str}).fillna({"dx": ""})
    print("      reading all header files")
    rows, t0 = [], time.time()
    for dirpath, _, files in os.walk(os.path.join(cf.ARYTM_DIR, "WFDBRecords")):
        for fn in sorted(f for f in files if f.endswith(".hea")):
            head = {}
            with open(os.path.join(dirpath, fn), encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("#") and ":" in line:          # e.g. "#Age: 59"
                        key, value = line[1:].split(":", 1)
                        head[key.strip().lower()] = value.strip()
            rows.append(dict(record=fn[:-4], filename=os.path.relpath(os.path.join(dirpath, fn[:-4]), cf.ARYTM_DIR),
                             age=pd.to_numeric(head.get("age"), errors="coerce"), sex=head.get("sex", ""),
                             dx=head.get("dx", "").replace(" ", "")))
            if len(rows) % 5000 == 0:
                print(f"        {len(rows):>6} headers, {duration(time.time() - t0)}")
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    print(f"      {len(df)} headers read, table saved: {_rel(cache)}")
    return df


def arytm_records():
    """The records of the groups in config.ARYTM_GROUPS. A record belongs to a group if it has every
    code in `must` and all its other codes are in `allowed`; a record without codes belongs to no
    group, a record that fits two groups is left out. [AI->YOU] A group with `max` keeps that many
    records, drawn at random with config.SEED. [AI]
    Every record gets a fold from 1 to 10: crc32 checksum of the record name modulo 10, plus 1. The
    same name always gives the same fold; one record is one person. [AI]"""
    idx, code = arytm_index(), _condition_codes()
    sets = idx["dx"].fillna("").map(lambda s: frozenset(c for c in str(s).split(",") if c))
    hits = {}
    for g, rule in cf.ARYTM_GROUPS.items():
        unknown = [a for a in rule["must"] + rule["allowed"] if a not in code]
        if unknown:
            print(f"      warning, group {g}: codes not in ConditionNames_SNOMED-CT.csv, ignored: {', '.join(unknown)}")
        must = {code[a] for a in rule["must"] if a in code}
        allowed = must | {code[a] for a in rule["allowed"] if a in code}
        hits[g] = sets.map(lambda s: len(s) > 0 and must <= s and s <= allowed)
    hits = pd.DataFrame(hits)
    for g in hits.columns:
        print(f"      group {g}: {int(hits[g].sum())} records")
    one = hits.sum(axis=1) == 1
    df = idx[one].assign(label=hits[one].idxmax(axis=1))
    for g, rule in cf.ARYTM_GROUPS.items():                   # at most `max` records of a group [AI]
        n, rows = rule.get("max"), df.index[df.label == g]
        if n and len(rows) > n:
            drop = rows.difference(df.loc[rows].sample(n, random_state=cf.SEED).index)
            df = df.drop(drop)
            print(f"      group {g}: {n} of {len(rows)} records drawn at random")
    return pd.DataFrame(dict(db="arytm", label=df["label"], record=df["record"], filename=df["filename"],
                             age=df["age"], sex=df["sex"].map(_sex),
                             strat_fold=df["record"].map(lambda r: zlib.crc32(r.encode()) % 10 + 1))).reset_index(drop=True)


# ---------------------------------------------------------------- reading and decomposing one record
def read_ecg(filename):
    """Reads one record with wfdb: (samples, 12 leads). If the header gives µV as the unit of every
    lead, the values are divided by 1000, so the result is in mV. [AI]
    The leads are put in the fixed order I, II, III, aVR, aVL, aVF, V1-V6 (decomposition.LEADS),
    found by their names in the header. [AI]
    If a lead name is missing in the header, the record cannot be used: ValueError. [YOU]
    Invalid values (NaN) are returned as they are. [YOU]"""
    rec = wfdb.rdrecord(os.path.join(cf.ARYTM_DIR, filename))
    x = np.asarray(rec.p_signal, float)
    if rec.units and all(str(u).lower() in ("uv", "µv") for u in rec.units):
        x = x / 1000.0
    names = [n.strip().lower() for n in rec.sig_name]
    missing = [l for l in dc.LEADS if l.lower() not in names]
    if missing:
        raise ValueError(f"leads missing in the header: {missing}")
    return x[:, [names.index(l.lower()) for l in dc.LEADS]]


def usable_beats(x, abs_edges):
    """For every beat: True if it can be used. A beat cannot be used if one of the 12 leads has an
    invalid value (NaN) between beat start and beat end, or is flat there. [YOU]
    Flat = exactly the same value over the whole beat (e.g. an electrode that was not connected). [AI]
    x: the record as read, with its NaN; abs_edges: (beats, 8) edges in samples of the record."""
    ok = np.ones(len(abs_edges), bool)
    for b, e in enumerate(abs_edges):
        seg = x[e[0]:e[-1]]
        ok[b] = len(seg) > 1 and np.all(np.isfinite(seg)) and np.all(np.ptp(seg, axis=0) > 0)
    return ok


def decompose_records(records, verbose=True):
    """Decomposes every record of the table `records` (from arytm_records):
      1. read the record (read_ecg)
      2. NaN set to 0 for the decomposition, because the spline and the R peak search cannot work
         with NaN [AI->YOU]
      3. decomposition.decompose_record: beats aligned at R and their 8 edges
      4. beats with an invalid or flat lead removed (usable_beats) [YOU]
      5. of every beat the 8 independent leads are kept, as float16 (half the memory) [AI]
    A record that fails (missing lead, no usable beat) gets its error text in the record table.
    Returns (beat table, record table, beats (number of beats, 8, 800))."""
    beat_rows, rec_rows, arrays = [], [], []
    keep = ["db", "label", "record", "age", "sex", "strat_fold"]
    t0 = time.time()
    for i, row in enumerate(records.itertuples(index=False)):
        info = dict(n_beats=0, n_bad_leads=0, error="")
        try:
            x = read_ecg(row.filename)
            out = dc.decompose_record(np.where(np.isfinite(x), x, 0.0))
            ok = usable_beats(x, out["abs_edges"])
            info["n_bad_leads"] = int((~ok).sum())
            info["n_beats"] = int(ok.sum())
            if info["n_beats"] == 0:
                raise ValueError("no usable beats")
            arrays.append(out["beats"][ok][:, LEAD_IDX].astype(np.float16))
            for b in np.flatnonzero(ok):
                rr = out["rr"][b]                                     # RR before / after the beat in s
                beat_rows.append({**{k: getattr(row, k) for k in keep}, "beat": int(b), "r_index": int(out["r"][b]),
                                  "rr_prev": rr[0], "rr_next": rr[1], "hr": 60.0 / np.nanmean(rr),
                                  "edges": " ".join(map(str, out["edges"][b]))})
        except Exception as e:
            info["error"] = repr(e)[:200]
        rec_rows.append(info)
        if verbose and ((i + 1) % 25 == 0 or i + 1 == len(records)):
            left = (time.time() - t0) / (i + 1) * (len(records) - i - 1)
            print(f"        {i + 1:>5}/{len(records)} records, {len(beat_rows):>6} beats, {duration(left)} left")
    beats = np.concatenate(arrays) if arrays else np.zeros((0, len(LEAD_IDX), dc.N_T), np.float16)
    return pd.DataFrame(beat_rows), pd.concat([records.reset_index(drop=True), pd.DataFrame(rec_rows)], axis=1), beats


# ---------------------------------------------------------------- saving and loading
def edges_of(beat_df):
    """The column `edges` of the beat table (8 numbers as text) -> array (beats, 8)."""
    return np.array([np.array(s.split(), dtype=int) for s in beat_df["edges"]]).reshape(-1, len(dc.SEGMENTS) + 1)


def is_decomposed():
    return os.path.exists(PART + "_beats.csv")


def save_decomposition(beat_df, records, beats):
    beat_df.to_csv(PART + "_beats.csv", index=False)
    records.to_csv(PART + "_records.csv", index=False)
    np.save(PART + "_beats.npy", beats)


def save_shapes(beats, edges, lengths, chunk=2000):
    """Takes every beat over the span of each channel and stretches it to the fixed length of the
    channel (decomposition.to_shapes, not faded) and writes them to arytm_shape_<channel>.npy as
    float16, plus arytm_shape_format.txt (decomposition.SHAPE_FORMAT). The beats are worked through in
    blocks of 2000, so they never have to be in memory all at once. [AI]"""
    out = {c: np.lib.format.open_memmap(f"{PART}_shape_{c}.npy", mode="w+", dtype=np.float16,
                                        shape=(len(beats), len(LEAD_IDX), lengths[c])) for c in dc.SHAPED}
    for i in range(0, len(beats), chunk):
        x = np.asarray(beats[i:i + chunk], np.float32)
        sh = dc.to_shapes(x, edges[i:i + chunk], lengths)
        for c in dc.SHAPED:
            out[c][i:i + chunk] = sh[c]
        print(f"        {min(i + chunk, len(beats)):>6}/{len(beats)} beats")
    for m in out.values():
        m.flush()
    with open(PART + "_shape_format.txt", "w") as f:
        f.write(dc.SHAPE_FORMAT)


def shape_format():
    """How the saved shapes were made (decomposition.SHAPE_FORMAT at that time); None = unknown."""
    path = PART + "_shape_format.txt"
    return open(path).read().strip() if os.path.exists(path) else None


def save_lengths(lengths):
    with open(os.path.join(cf.PARTS_DIR, "shape_lengths.json"), "w") as f:
        json.dump(lengths, f)


def load_lengths():
    with open(os.path.join(cf.PARTS_DIR, "shape_lengths.json")) as f:
        return json.load(f)


class BeatData:
    """The saved beats. The tables are read into memory; beats and shapes stay on the disk and are read
    only when asked for (memory maps). [AI]
      table      one row per beat (arytm_beats.csv)
      edges      (beats, 8) edges in samples of the 800-sample container
      lengths    the fixed length of every channel
      beats(idx)  (len(idx), 8, 800) in mV
      shapes(idx) {channel: (len(idx), 8, length)} in mV
      timing()   the edges in ms relative to R"""

    def __init__(self):
        if not is_decomposed():
            raise SystemExit("no decomposed data in result/parts - run 1_prepare.py first")
        self.table = pd.read_csv(PART + "_beats.csv", low_memory=False)
        self.edges = edges_of(self.table)
        self.lengths = load_lengths() if os.path.exists(os.path.join(cf.PARTS_DIR, "shape_lengths.json")) else None
        self._beats = np.load(PART + "_beats.npy", mmap_mode="r")
        self._shapes = ({c: np.load(f"{PART}_shape_{c}.npy", mmap_mode="r") for c in dc.SHAPED}
                        if os.path.exists(f"{PART}_shape_T.npy") else None)

    def __len__(self):
        return len(self.table)

    @staticmethod
    def _read(array, idx):
        """Rows idx of a memory map as float32. The rows are read in ascending order (faster from the
        disk) and put back into the order of idx. [AI]"""
        idx = np.asarray(idx)
        order = np.argsort(idx)
        out = np.empty((len(idx),) + array.shape[1:], np.float32)
        out[order] = array[idx[order]]
        return out

    def beats(self, idx):
        return self._read(self._beats, idx)

    def shapes(self, idx):
        return {c: self._read(self._shapes[c], idx) for c in dc.SHAPED}

    def timing(self):
        """The 8 edges of every beat in ms relative to the R peak. [AI]"""
        names = ["beat_start", "P_on", "QRS_on", "J_on", "ST_on", "T_on", "T_end", "beat_end"]
        return pd.DataFrame((self.edges - dc.N_PRE) * 1000.0 / dc.FS, columns=names)