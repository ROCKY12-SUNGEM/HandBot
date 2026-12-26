from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent

V2_PATH = (
    BASE / "results"
    / "rule_v2"
    / "v2_predictions.csv"
)

FEATURE_PATH = (
    BASE / "results"
    / "local_features"
    / "local_features.csv"
)

OUT = BASE / "results" / "rule_v3"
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

FEATURES = [
    "Index_Pinky_Dist",
    "Index_Angle_1",
    "Pinky_Dir_Y",
]


# ==========================================
# 1. Load data
# ==========================================

v2 = pd.read_csv(
    V2_PATH,
    keep_default_na=False,
)

local = pd.read_csv(
    FEATURE_PATH,
    keep_default_na=False,
)

for frame in (v2, local):

    frame["nominal_angle_deg"] = pd.to_numeric(
        frame["nominal_angle_deg"]
    )

    for key in KEYS[:-1]:
        frame[key] = frame[key].astype(str)

df = v2.merge(
    local[KEYS + FEATURES],
    on=KEYS,
    how="left",
    validate="one_to_one",
)

df[FEATURES] = df[FEATURES].apply(
    pd.to_numeric,
    errors="coerce",
)

valid = np.isfinite(
    df[FEATURES]
).all(axis=1)


# ==========================================
# 2. V3 feature conditions
# ==========================================

distance_condition = (
    df["Index_Pinky_Dist"] >= 0.80
)

angle_condition = (
    df["Index_Angle_1"] >= 107.5
)

direction_condition = (
    df["Pinky_Dir_Y"] <= -0.55
)

configs = {
    "V3_Distance": distance_condition,

    "V3_Angle": angle_condition,

    "V3_Combined": (
        distance_condition
        & angle_condition
    ),

    "V3_Guarded": (
        distance_condition
        & angle_condition
        & direction_condition
    ),
}


# ==========================================
# 3. Apply V3 only to rejected frames
# ==========================================

rejected = df["V2_All"].eq("None")

eligible = (
    rejected
    & df["Baseline"].eq("None")
    & valid
)

for model, condition in configs.items():

    df[model] = df["V2_All"].copy()

    recovered = eligible & condition

    df.loc[recovered, model] = "ILoveYou"


# ==========================================
# 4. Model evaluation
# ==========================================

models = [
    "Baseline",
    "V1",
    "V2_All",
    "V3_Distance",
    "V3_Angle",
    "V3_Combined",
    "V3_Guarded",
]

summary = []

for model in models:

    correct = df[model].eq(df["expected"])

    accepted = df[model].isin(GESTURES)

    hard = df["nominal_angle_deg"] >= 45

    ily60 = (
        (df["expected"] == "ILoveYou")
        & (df["nominal_angle_deg"] == 60)
    )

    ily90 = (
        (df["expected"] == "ILoveYou")
        & (df["nominal_angle_deg"] == 90)
    )

    summary.append({
        "Model": model,

        "Accuracy":
            correct.mean() * 100,

        "Hard_Accuracy":
            correct[hard].mean() * 100,

        "Wrong_Gesture":
            int((accepted & ~correct).sum()),

        "None":
            int(df[model].eq("None").sum()),

        "Accepted_Accuracy":
            correct[accepted].mean() * 100,

        "ILoveYou_60":
            correct[ily60].mean() * 100,

        "ILoveYou_90":
            correct[ily90].mean() * 100,
    })

summary = pd.DataFrame(summary)


# ==========================================
# 5. Recovery analysis
# ==========================================

recovery_summary = []

for model, condition in configs.items():

    recovered = (
        eligible
        & df[model].eq("ILoveYou")
    )

    correct_recovery = (
        recovered
        & df["expected"].eq("ILoveYou")
    )

    wrong_recovery = (
        recovered
        & df["expected"].ne("ILoveYou")
    )

    # Condition matches in other gestures,
    # regardless of whether V3 is activated.
    other_matches = (
        valid
        & condition
        & df["expected"].ne("ILoveYou")
    )

    recovery_summary.append({
        "Model": model,
        "Recovered": int(recovered.sum()),
        "Correct_Recovery": int(
            correct_recovery.sum()
        ),
        "Wrong_Recovery": int(
            wrong_recovery.sum()
        ),
        "Other_Gesture_Matches": int(
            other_matches.sum()
        ),
    })

recovery_summary = pd.DataFrame(
    recovery_summary
)


# ==========================================
# 6. Accuracy heatmap
# ==========================================

compare_models = [
    "Baseline",
    "V2_All",
    "V3_Guarded",
]

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 6),
    constrained_layout=True,
)

for ax, model in zip(
    axes,
    compare_models,
):

    temp = df.assign(
        correct=df[model].eq(df["expected"])
    )

    mat = temp.pivot_table(
        index="expected",
        columns="nominal_angle_deg",
        values="correct",
        aggfunc="mean",
    ).reindex(
        index=GESTURES,
        columns=ANGLES,
    ) * 100

    mat.to_csv(
        OUT / f"{model}_accuracy.csv"
    )

    im = ax.imshow(
        mat,
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(ANGLES)),
        ANGLES,
    )

    ax.set_yticks(
        range(len(GESTURES)),
        GESTURES,
    )

    ax.set_title(model)
    ax.set_xlabel("Rotation (deg)")

    for i in range(len(GESTURES)):
        for j in range(len(ANGLES)):

            value = mat.iloc[i, j]

            if pd.notna(value):

                color = (
                    "white"
                    if value < 15 or value > 85
                    else "black"
                )

                ax.text(
                    j,
                    i,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    color=color,
                )

fig.colorbar(
    im,
    ax=axes,
    label="Accuracy (%)",
)

fig.savefig(
    OUT / "v3_accuracy_comparison.png",
    dpi=200,
)


# ==========================================
# 7. Save results
# ==========================================

summary.to_csv(
    OUT / "v3_comparison.csv",
    index=False,
)

recovery_summary.to_csv(
    OUT / "v3_recovery.csv",
    index=False,
)

df.to_csv(
    OUT / "v3_predictions.csv",
    index=False,
)


# ==========================================
# 8. Print results
# ==========================================

print("\n===== V3 Model Comparison =====\n")

print(
    summary.round(2).to_string(index=False)
)

print("\n===== V3 Recovery Analysis =====\n")

print(
    recovery_summary.to_string(index=False)
)

print("\n===== Remaining V3 Errors =====\n")

errors = df[
    df["expected"] != df["V3_Guarded"]
]

print(
    errors.groupby([
        "expected",
        "nominal_angle_deg",
        "V3_Guarded",
    ]).size().to_string()
)

print(f"\nSaved: {OUT}")

plt.show()