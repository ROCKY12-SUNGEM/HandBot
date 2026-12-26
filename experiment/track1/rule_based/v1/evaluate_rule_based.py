from pathlib import Path
import argparse

import pandas as pd
import matplotlib.pyplot as plt

from HandBot.experiment.track1.common.rule_based_classifier import classify_gesture


BASE = Path(__file__).resolve().parent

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

KEYS = [
    "subject",
    "session",
    "trial",
    "sample",
    "expected",
    "nominal_angle_deg",
]


# ==========================================
# 1. Arguments
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--data",
    type=Path,
    default=BASE / "data" / "baseline",
)

parser.add_argument(
    "--features",
    type=Path,
    default=BASE / "results" / "features" / "features.csv",
)

parser.add_argument("--show", action="store_true")

args = parser.parse_args()


# ==========================================
# 2. Load baseline data
# ==========================================

files = sorted(args.data.rglob("samples.csv"))

if not files:
    raise SystemExit("No samples.csv found.")

raw = pd.concat(
    [
        pd.read_csv(f, keep_default_na=False)
        for f in files
    ],
    ignore_index=True,
)

raw = raw.loc[
    (raw["direction"] == "yaw_left")
    & raw["expected"].isin(GESTURES)
    & raw["nominal_angle_deg"].isin(ANGLES),

    KEYS + ["hand_detected", "predicted"],
].copy()

raw = raw.rename(columns={"predicted": "Baseline"})


# ==========================================
# 3. Load features
# ==========================================

feat = pd.read_csv(
    args.features,
    keep_default_na=False,
).rename(
    columns={
        "gesture": "expected",
        "rotation": "nominal_angle_deg",
    }
)

cols = [
    "Thumb_Straight",
    "Index_Straight",
    "Middle_Straight",
    "Ring_Straight",
    "Pinky_Straight",
    "Thumb_Dy_Image",
]

for frame in (raw, feat):
    frame["nominal_angle_deg"] = pd.to_numeric(
        frame["nominal_angle_deg"]
    )

for k in KEYS[:-1]:
    raw[k] = raw[k].astype(str)
    feat[k] = feat[k].astype(str)

df = raw.merge(
    feat[KEYS + cols],
    on=KEYS,
    how="left",
    validate="one_to_one",
)

if df.empty:
    raise SystemExit("No matching baseline frames.")


# ==========================================
# 4. Rule-based prediction
# ==========================================

def predict(row):

    if int(row["hand_detected"]) == 0:
        return "NO_HAND"

    return classify_gesture(row)


df["Rule"] = df.apply(predict, axis=1)


# ==========================================
# 5. Hybrid prediction
# ==========================================

# Preserve baseline prediction.
# Apply rule-based classifier only to None.

df["Hybrid"] = df["Baseline"].where(
    df["Baseline"].ne("None"),
    df["Rule"],
)


# ==========================================
# 6. Save directory
# ==========================================

out = BASE / "results" / "rule_based"
out.mkdir(parents=True, exist_ok=True)

df.to_csv(
    out / "predictions.csv",
    index=False,
)

models = ["Baseline", "Rule", "Hybrid"]

summary = []


# ==========================================
# 7. Evaluate and visualize
# ==========================================

fig, axs = plt.subplots(
    1,
    3,
    figsize=(18, 6),
    constrained_layout=True,
)

for ax, model in zip(axs, models):

    correct = df[model].eq(df["expected"])

    accepted = df[model].isin(GESTURES)

    hard = df["nominal_angle_deg"] >= 45

    summary.append({
        "Model": model,
        "Accuracy": 100 * correct.mean(),
        "Hard_Accuracy": 100 * correct[hard].mean(),
        "None": int(df[model].eq("None").sum()),
        "Wrong_Gesture": int((accepted & ~correct).sum()),
        "NO_HAND": int(df[model].eq("NO_HAND").sum()),
        "Accepted_Accuracy": 100 * correct[accepted].mean(),
    })

    # Accuracy for each gesture and rotation
    temp = df.assign(correct=correct)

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
        out / f"{model.lower()}_accuracy.csv"
    )

    im = ax.imshow(
        mat,
        vmin=0,
        vmax=100,
        cmap="RdYlGn",
        aspect="auto",
    )

    ax.set_xticks(range(len(ANGLES)), ANGLES)
    ax.set_yticks(range(len(GESTURES)), GESTURES)

    ax.set_title(model)
    ax.set_xlabel("Rotation (deg)")

    for i in range(len(GESTURES)):
        for j in range(len(ANGLES)):

            v = mat.iloc[i, j]

            if pd.notna(v):
                ax.text(
                    j,
                    i,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    color="white" if v < 15 or v > 85 else "black",
                )

    # Confusion matrix
    cm = pd.crosstab(
        df["expected"],
        df[model],
    ).reindex(
        index=GESTURES,
        columns=GESTURES + ["None", "NO_HAND"],
        fill_value=0,
    )

    cm.to_csv(
        out / f"{model.lower()}_confusion.csv"
    )


# ==========================================
# 8. Save figure
# ==========================================

fig.colorbar(
    im,
    ax=axs,
    label="Accuracy (%)",
)

fig.savefig(
    out / "accuracy_comparison.png",
    dpi=180,
)

if args.show:
    plt.show()

plt.close(fig)


# ==========================================
# 9. Final results
# ==========================================

summary = pd.DataFrame(summary)

summary.to_csv(
    out / "model_comparison.csv",
    index=False,
)

none = df["Baseline"].eq("None")

recovered = (
    none & df["Hybrid"].eq(df["expected"])
).sum()

print("\n========== Model Comparison ==========\n")

print(f"Samples: {len(df)}")
print(f"Recovered None: {recovered} / {none.sum()}")

print()

print(
    summary.round(2).to_string(index=False)
)

print(f"\nSaved: {out}")