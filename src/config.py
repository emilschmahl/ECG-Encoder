"""
config.py   - every path and setting of the project in one place

NOTE (project rule: mark AI-generated content): written with the help of Claude (Anthropic).
Marks:  [YOU]       your idea or decision
        [AI->YOU]   proposed by the AI, chosen by you
        [AI]        detail added by the AI
"""
import os

# ---------------------------------------------------------------- folders
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)                    # the project folder (contains src/ and result/)
RESULT_DIR = os.path.join(ROOT_DIR, "result")           # everything the scripts write
PARTS_DIR = os.path.join(RESULT_DIR, "parts")          # the decomposed beats
ARYTM_DIR = os.path.join(ROOT_DIR, "ecg-arrhythmia-1.0.0",
                        "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0")   # [YOU]
os.makedirs(PARTS_DIR, exist_ok=True)


def res(name):
    """Path of a file in RESULT_DIR."""
    return os.path.join(RESULT_DIR, name)


# ---------------------------------------------------------------- which records
# A record belongs to a group if it has ALL codes in `must` and every other code is in `allowed`
# (abbreviations of ConditionNames_SNOMED-CT.csv). [AI->YOU]
# max: at most this many records of the group, drawn at random (same SEED = same records) [AI]
ARYTM_GROUPS = {
    "ERV": dict(must=["ERV"], allowed=["SR", "SB", "ST", "SA", "STE"]),
    "SR": dict(must=["SR"], allowed=[], max=1000),     # [YOU] healthy group for the mask: sinus rhythm only, 1000 records
}
LENGTH_GROUP = "ERV"          # the fixed shape lengths come from the beats of this group only, so the
                              # healthy records do not change the ERV model [AI]
MAX_RECORDS = None            # e.g. 30: only this many records, for a quick test [AI]
SEED = 0                      # start value of the random numbers (same seed = same result) [AI]