from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent

PATH = (
    BASE / "results" / "rule_based" / "predictions.csv"
)

df = pd.read_csv(PATH, keep_default_na=False)

FEATURES = [
    "Thumb_Straight",
    "Index_Straight",
    "Middle_Straight",
    "Ring_Straight",
    "Pinky_Straight",
    "Thumb_Dy_Image",
]

df[FEATURES] = df[FEATURES].apply(
    pd.to_numeric, errors="coerce"
)

# 1. Hybrid classification errors
errors = df[df["expected"] != df["Hybrid"]]

print("\n===== Hybrid Errors =====\n")

print(
    errors.groupby([
        "expected",
        "nominal_angle_deg",
        "Hybrid",
    ]).size().to_string()
)

# 2. ILoveYou feature analysis
target = df[df["expected"] == "ILoveYou"].copy()

target["Correct"] = target["Hybrid"] == target["expected"]

print("\n===== ILoveYou Feature Analysis =====\n")

print(
    target.groupby([
        "nominal_angle_deg",
        "Correct",
    ])[FEATURES].median().round(3).to_string()
)

# 3. ILoveYou prediction distribution
print("\n===== ILoveYou Predictions =====\n")

print(
    pd.crosstab(
        target["nominal_angle_deg"],
        target["Hybrid"],
    ).to_string()
)

# 4. Save error data
OUT = BASE / "results" / "error_analysis"
OUT.mkdir(parents=True, exist_ok=True)

errors.to_csv(
    OUT / "hybrid_errors.csv",
    index=False
)

target.to_csv(
    OUT / "iloveyou_features.csv",
    index=False
)

print(f"\nSaved: {OUT}")