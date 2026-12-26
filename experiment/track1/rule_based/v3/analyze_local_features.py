from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from HandBot.experiment.track1.common.hand_coordinate import (
    parse_landmarks,
    extract_local_features,
)


BASE = Path(__file__).resolve().parent

DATA_DIR = BASE / "data" / "baseline"

V2_PATH = (
    BASE / "results"
    / "rule_v2"
    / "v2_predictions.csv"
)

OUT = BASE / "results" / "local_features"
OUT.mkdir(parents=True, exist_ok=True)

KEYS = [
    "subject",
    "session",
    "trial",
    "sample",
    "expected",
    "nominal_angle_deg",
]

GESTURES = [
    "Open_Palm",
    "Closed_Fist",
    "Victory",
    "Thumb_Up",
    "Thumb_Down",
    "Pointing_Up",
    "ILoveYou",
]

ANGLES = [0, 30, 45, 60, 90]


# ==========================================
# 1. Load baseline samples
# ==========================================

files = sorted(DATA_DIR.rglob("samples.csv"))

if not files:
    raise SystemExit("No samples.csv found.")

raw = pd.concat(
    [
        pd.read_csv(f, keep_default_na=False)
        for f in files
    ],
    ignore_index=True,
)

raw["nominal_angle_deg"] = pd.to_numeric(
    raw["nominal_angle_deg"]
)

raw = raw[
    (raw["direction"] == "yaw_left")
    & raw["expected"].isin(GESTURES)
    & raw["nominal_angle_deg"].isin(ANGLES)
].copy()


# ==========================================
# 2. Extract local features
# ==========================================

records = []
invalid_count = 0
no_hand_count = 0

for _, row in raw.iterrows():

    if int(row["hand_detected"]) == 0:
        no_hand_count += 1
        continue

    try:
        pts = parse_landmarks(
            row["world_landmarks"]
        )

        features = extract_local_features(pts)

    except (
        ValueError,
        TypeError,
        KeyError,
        SyntaxError,
    ) as e:

        invalid_count += 1

        if invalid_count <= 3:
            print("Feature extraction error:", e)

        continue

    record = {
        k: row[k] for k in KEYS
    }

    record.update(features)

    records.append(record)


df = pd.DataFrame(records)

if df.empty:
    raise SystemExit("No valid local features.")


# ==========================================
# 3. Merge V2 predictions
# ==========================================

v2 = pd.read_csv(
    V2_PATH,
    keep_default_na=False,
)

for frame in [df, v2]:

    frame["nominal_angle_deg"] = pd.to_numeric(
        frame["nominal_angle_deg"]
    )

    for k in KEYS[:-1]:
        frame[k] = frame[k].astype(str)

df = df.merge(
    v2[KEYS + ["V2_All"]],
    on=KEYS,
    how="left",
    validate="one_to_one",
)

if df["V2_All"].isna().any():
    raise ValueError(
        "Some local features do not match V2 data"
    )

df["Correct"] = df["expected"] == df["V2_All"]

FEATURES = [
    c for c in df.columns
    if c not in KEYS + ["V2_All", "Correct"]
]


# ==========================================
# 4. Save features
# ==========================================

df.to_csv(
    OUT / "local_features.csv",
    index=False,
)

medians = df.groupby(
    ["expected", "nominal_angle_deg"]
)[FEATURES].median()

medians.to_csv(
    OUT / "feature_medians.csv"
)


# ==========================================
# 5. Target error analysis
# ==========================================

selected = [
    "Index_Dir_Y",
    "Pinky_Dir_Y",
    "Index_Angle_1",
    "Pinky_Angle_1",
    "Thumb_Index_Dist",
    "Index_Pinky_Dist",
]

ily60 = df[
    (df["expected"] == "ILoveYou")
    & (df["nominal_angle_deg"] == 60)
]

fist60 = df[
    (df["expected"] == "Closed_Fist")
    & (df["nominal_angle_deg"] == 60)
]

groups = {
    "Fist 60": fist60,

    "ILY 60 correct": ily60[
        ily60["Correct"]
    ],

    "ILY 60 failed": ily60[
        ~ily60["Correct"]
    ],
}

stats = pd.DataFrame({
    name: group[selected].median()
    for name, group in groups.items()
}).T

stats.to_csv(
    OUT / "target_feature_comparison.csv"
)


# ==========================================
# 6. Visualization
# ==========================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 9),
)

for ax, feature in zip(
    axes.flatten(),
    selected,
):

    names = [
        name
        for name, group in groups.items()
        if not group.empty
    ]

    values = [
        groups[name][feature].dropna().values
        for name in names
    ]

    ax.boxplot(values)

    ax.set_xticks(
        range(1, len(names) + 1)
    )

    ax.set_xticklabels(
        names,
        rotation=20,
        ha="right",
    )

    ax.set_title(feature)

    ax.grid(
        axis="y",
        alpha=0.3,
    )

fig.suptitle(
    "Local Feature Comparison at 60 deg",
    fontsize=15,
)

plt.tight_layout()

fig.savefig(
    OUT / "local_feature_comparison.png",
    dpi=200,
)

# ==========================================
# 7. Print results
# ==========================================

print("\n===== Local Feature Analysis =====\n")

print(f"Total Frames : {len(raw)}")
print(f"Valid Frames : {len(df)}")
print(f"No Hand      : {no_hand_count}")
print(f"Invalid      : {invalid_count}")
print(f"Features     : {len(FEATURES)}")

print("\n===== Group Samples =====\n")

for name, group in groups.items():
    print(f"{name}: {len(group)}")

print("\n===== Target Feature Medians =====\n")

print(
    stats.round(3).to_string()
)

print(f"\nSaved: {OUT}")

plt.show()