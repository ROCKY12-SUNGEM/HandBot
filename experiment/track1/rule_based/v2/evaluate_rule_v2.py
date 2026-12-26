from pathlib import Path
import math
import pandas as pd

BASE = Path(__file__).resolve().parent

PATH = (
    BASE / "results"
    / "rule_based"
    / "predictions.csv"
)

df = pd.read_csv(PATH, keep_default_na=False)

OUT = BASE / "results" / "rule_v2"
OUT.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. Classification function
# ==========================================

def classify(
    row,
    middle_threshold=0.88,
    pinky_threshold=0.83,
    fist_guard=False,
):

    if int(row["hand_detected"]) == 0:
        return "NO_HAND"

    try:
        thumb = float(row["Thumb_Straight"])
        index = float(row["Index_Straight"])
        middle = float(row["Middle_Straight"])
        ring = float(row["Ring_Straight"])
        pinky = float(row["Pinky_Straight"])
        dy = float(row["Thumb_Dy_Image"])

    except (ValueError, TypeError, KeyError):
        return "None"

    values = [thumb, index, middle, ring, pinky, dy]

    if not all(math.isfinite(v) for v in values):
        return "None"

    states = (
        index >= 0.86,
        middle >= middle_threshold,
        ring >= 0.86,
        pinky >= pinky_threshold,
    )

    # Thumb Down
    if dy <= -0.04:
        if sum(states) <= 1:
            return "Thumb_Down"
        return "None"

    # Finger patterns
    patterns = {
        (True, True, True, True): "Open_Palm",
        (True, True, False, False): "Victory",
        (True, False, False, False): "Pointing_Up",
        (True, False, False, True): "ILoveYou",
    }

    if states in patterns:
        return patterns[states]

    # Closed Fist / Thumb Up
    if states == (False, False, False, False):

        if dy >= 0.08 and thumb >= 0.95:
            return "Thumb_Up"

        if dy <= 0.065:

            if fist_guard:
                if thumb < 0.80 or dy < 0.020:
                    return "None"

            return "Closed_Fist"

    return "None"


# ==========================================
# 2. Experiment configurations
# ==========================================

configs = {
    "V1": {
        "middle_threshold": 0.88,
        "pinky_threshold": 0.83,
        "fist_guard": False,
    },

    "V2_Middle": {
        "middle_threshold": 0.92,
        "pinky_threshold": 0.83,
        "fist_guard": False,
    },

    "V2_Pinky": {
        "middle_threshold": 0.88,
        "pinky_threshold": 0.80,
        "fist_guard": False,
    },

    "V2_FistGuard": {
        "middle_threshold": 0.88,
        "pinky_threshold": 0.83,
        "fist_guard": True,
    },

    "V2_All": {
        "middle_threshold": 0.92,
        "pinky_threshold": 0.80,
        "fist_guard": True,
    },
}


# ==========================================
# 3. Evaluate Hybrid configurations
# ==========================================

summary = []

for name, params in configs.items():

    rule_prediction = df.apply(
        lambda row: classify(row, **params),
        axis=1,
    )

    # Only replace baseline None
    df[name] = df["Baseline"].where(
        df["Baseline"].ne("None"),
        rule_prediction,
    )

    correct = df[name].eq(df["expected"])

    accepted = ~df[name].isin(
        ["None", "NO_HAND"]
    )

    hard = df["nominal_angle_deg"] >= 45

    ily = df["expected"] == "ILoveYou"

    ily60 = ily & (df["nominal_angle_deg"] == 60)
    ily90 = ily & (df["nominal_angle_deg"] == 90)

    summary.append({
        "Model": name,
        "Accuracy": correct.mean() * 100,
        "Hard_Accuracy": correct[hard].mean() * 100,
        "Wrong_Gesture": int(
            (accepted & ~correct).sum()
        ),
        "None": int(df[name].eq("None").sum()),
        "Accepted_Accuracy": (
            correct[accepted].mean() * 100
        ),
        "ILoveYou_60": correct[ily60].mean() * 100,
        "ILoveYou_90": correct[ily90].mean() * 100,
    })


# ==========================================
# 4. Verify original V1 reproduction
# ==========================================

if "Hybrid" in df.columns:

    mismatch = (df["V1"] != df["Hybrid"]).sum()

    print("\n===== V1 Verification =====")
    print(f"Mismatch: {mismatch}")

# ==========================================
# 5. Final results
# ==========================================

summary = pd.DataFrame(summary)

print("\n===== V2 Experiment Result =====\n")

print(
    summary.round(2).to_string(index=False)
)

summary.to_csv(
    OUT / "v2_comparison.csv",
    index=False,
)

df.to_csv(
    OUT / "v2_predictions.csv",
    index=False,
)

print(f"\nSaved: {OUT}")