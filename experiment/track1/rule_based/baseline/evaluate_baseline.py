
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 1. 기본 설정
BASE_DIR = Path(__file__).resolve().parent

GESTURES = [
    "Open_Palm",
    "Closed_Fist",
    "Victory",
    "Thumb_Up",
    "Thumb_Down",
    "Pointing_Up",
    "ILoveYou"
]

ANGLES = [0, 30, 45, 60, 90]


# 2. Argument 설정
parser = argparse.ArgumentParser()

parser.add_argument(
    "--data",
    type=Path,
    default=BASE_DIR / "data" / "baseline"
)

parser.add_argument(
    "--show",
    action="store_true"
)

args = parser.parse_args()


# 3. 결과 저장 경로 설정
RESULT_DIR = (
    BASE_DIR / "results" / "baseline" / "overall"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# 4. CSV 데이터 불러오기
files = sorted(
    args.data.rglob("samples.csv")
)

if not files:
    raise SystemExit(
        f"No samples.csv found: {args.data}"
    )

df = pd.concat(
    [
        pd.read_csv(
            file,
            keep_default_na=False
        )
        for file in files
    ],
    ignore_index=True
)

df = df.loc[
    (df["direction"] == "yaw_left")
    & df["expected"].isin(GESTURES)
    & df["nominal_angle_deg"].isin(ANGLES)
].copy()

if df.empty:
    raise SystemExit("No matching samples.")


# 5. 정답 및 손 검출 여부 확인
df["correct"] = (
    df["expected"] == df["predicted"]
)

df["detected"] = (
    pd.to_numeric(df["hand_detected"]) == 1
)


# 6. 제스처 및 각도별 성능 집계
summary = df.groupby(
    ["expected", "nominal_angle_deg"]
).agg(
    Samples=("correct", "size"),
    Correct=("correct", "sum"),
    Accuracy=("correct", "mean"),
    Detection_Rate=("detected", "mean"),
    Inference_ms=("inference_ms", "mean"),
    Trials=("trial", "nunique")
).reset_index()

summary[
    ["Accuracy", "Detection_Rate"]
] *= 100

summary.to_csv(
    RESULT_DIR / "baseline_summary.csv",
    index=False
)


# 7. Accuracy Heatmap 데이터 생성
heatmap = summary.pivot(
    index="expected",
    columns="nominal_angle_deg",
    values="Accuracy"
).reindex(
    index=GESTURES,
    columns=ANGLES
)


# 8. Confusion Matrix 생성
labels = GESTURES + [
    "None",
    "NO_HAND"
]

labels += sorted(
    set(df["predicted"]) - set(labels)
)

confusion_matrix = pd.crosstab(
    df["expected"],
    df["predicted"]
).reindex(
    index=GESTURES,
    columns=labels,
    fill_value=0
)

confusion_matrix.to_csv(
    RESULT_DIR / "confusion_matrix.csv"
)


# 9. Matrix 시각화 함수
def plot_matrix(
    matrix,
    filename,
    title,
    percentage=False
):

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    values = matrix.to_numpy(dtype=float)

    if percentage:

        kwargs = {
            "vmin": 0,
            "vmax": 100,
            "cmap": "RdYlGn"
        }

    else:

        kwargs = {
            "vmin": 0,
            "cmap": "Blues"
        }

    im = ax.imshow(
        values,
        aspect="auto",
        **kwargs
    )

    ax.set_xticks(
        range(len(matrix.columns)),
        matrix.columns,
        rotation=35,
        ha="right"
    )

    ax.set_yticks(
        range(len(matrix.index)),
        matrix.index
    )

    ax.set_xlabel(
        "Rotation (deg)"
        if percentage
        else "Predicted Gesture"
    )

    ax.set_ylabel("Actual Gesture")
    ax.set_title(title)

    # 각 셀의 수치 표시
    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            if np.isnan(value):
                label = "-"

            elif percentage:
                label = f"{value:.1f}%"

            else:
                label = f"{value:.0f}"

            color = "black"

            if percentage and np.isfinite(value):

                if value < 15 or value > 85:
                    color = "white"

            elif not percentage:

                if value > np.nanmax(values) * 0.55:
                    color = "white"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=9
            )

    fig.colorbar(im, ax=ax)

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    if args.show:
        plt.show()

    plt.close(fig)


# 10. Accuracy Heatmap 저장
plot_matrix(
    heatmap,
    "accuracy_heatmap.png",
    "Accuracy by Gesture and Rotation",
    percentage=True
)


# 11. Confusion Matrix 저장
plot_matrix(
    confusion_matrix,
    "confusion_matrix.png",
    "Baseline Confusion Matrix",
    percentage=False
)


# 12. 전체 성능 출력
print("\n========== Baseline Final Result ==========")

print(f"Samples        : {len(df)}")

print(
    f"Accuracy       : "
    f"{df['correct'].mean() * 100:.2f}%"
)

print(
    f"Detection Rate : "
    f"{df['detected'].mean() * 100:.2f}%"
)

print(
    f"Inference Time : "
    f"{df['inference_ms'].mean():.2f} ms"
)

print(f"\nSaved: {RESULT_DIR}")
