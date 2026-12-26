
import argparse
import json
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

FINGERS = {
    "Thumb":  (1, 2, 3, 4),
    "Index":  (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring":   (13, 14, 15, 16),
    "Pinky":  (17, 18, 19, 20)
}


# 2. Landmark 데이터 변환
def parse_points(value):

    try:

        p = np.asarray(
            json.loads(value),
            dtype=float
        )

        if p.shape == (21, 3) and np.isfinite(p).all():
            return p

    except (ValueError, TypeError):
        pass

    return None


# 3. 관절 내각 계산
def joint_angle(a, b, c):

    u = a - b
    v = c - b

    norm = (
        np.linalg.norm(u)
        * np.linalg.norm(v)
    )

    if norm < 1e-8:
        return np.nan

    cosine = np.dot(u, v) / norm

    cosine = np.clip(
        cosine,
        -1,
        1
    )

    return np.degrees(
        np.arccos(cosine)
    )


# 4. Finger Straightness 계산
def straightness(p):

    # 손가락 관절 연결 길이
    total_length = np.linalg.norm(
        np.diff(p, axis=0),
        axis=1
    ).sum()

    if total_length < 1e-8:
        return np.nan

    # 시작점과 끝점 사이 거리
    straight_length = np.linalg.norm(
        p[-1] - p[0]
    )

    return straight_length / total_length


# 5. 특징 추출 함수
def extract_features(p3, p2):

    features = {}

    for finger, ids in FINGERS.items():

        p = p3[list(ids)]

        # 엄지와 나머지 손가락의 관절 명칭 구분
        if finger == "Thumb":
            joint1, joint2 = "MCP", "IP"
        else:
            joint1, joint2 = "PIP", "DIP"

        # 첫 번째 관절 각도
        features[f"{finger}_{joint1}"] = (
            joint_angle(*p[:3])
        )

        # 두 번째 관절 각도
        features[f"{finger}_{joint2}"] = (
            joint_angle(*p[1:])
        )

        # 손가락 펴짐 정도
        features[f"{finger}_Straight"] = (
            straightness(p)
        )

    # 손 크기 정규화 기준
    scale = np.linalg.norm(
        p3[9] - p3[0]
    )

    if scale < 1e-8:
        return None

    # 엄지 끝과 검지 MCP 사이 상대 거리
    features["Thumb_Separation"] = (
        np.linalg.norm(p3[4] - p3[5])
        / scale
    )

    # 엄지 방향
    # 양수: 위쪽 / 음수: 아래쪽
    features["Thumb_Dy_Image"] = (
        p2[2, 1] - p2[4, 1]
    )

    return features


# 6. Main
def main():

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

    # 결과 저장 경로
    RESULT_DIR = (
        BASE_DIR / "results" / "features"
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []
    total = 0


    # 7. 기존 데이터 불러오기
    for path in sorted(
        args.data.rglob("samples.csv")
    ):

        df = pd.read_csv(
            path,
            keep_default_na=False
        )

        for _, row in df.iterrows():

            if (
                row["expected"] not in GESTURES
                or row["direction"] != "yaw_left"
            ):
                continue

            total += 1

            # 손 미검출 데이터 제외
            if int(row["hand_detected"]) != 1:
                continue

            p3 = parse_points(
                row["world_landmarks"]
            )

            p2 = parse_points(
                row["image_landmarks"]
            )

            if p3 is None or p2 is None:
                continue

            # 특징 추출
            features = extract_features(
                p3,
                p2
            )

            if features is None:
                continue

            if not np.isfinite(
                list(features.values())
            ).all():
                continue

            records.append({
                "gesture": row["expected"],
                "rotation": int(row["nominal_angle_deg"]),
                "subject": row["subject"],
                "session": row["session"],
                "trial": row["trial"],
                "sample": row["sample"],
                "baseline_predicted": row["predicted"],
                **features
            })


    # 8. 전체 특징 데이터 저장
    if not records:
        raise SystemExit(
            "No valid features found."
        )

    features = pd.DataFrame(records)

    features.to_csv(
        RESULT_DIR / "features.csv",
        index=False
    )


    # 9. 제스처 및 각도별 통계 분석
    fields = [
        c for c in features
        if c.endswith(
            ("_MCP", "_IP", "_PIP", "_DIP", "_Straight")
        )
    ] + [
        "Thumb_Separation",
        "Thumb_Dy_Image"
    ]

    summary = features.groupby(
        ["gesture", "rotation"]
    )[fields].agg(
        ["count", "mean", "std", "median"]
    )

    summary.columns = [
        "_".join(col)
        for col in summary.columns
    ]

    summary.to_csv(
        RESULT_DIR / "feature_summary.csv"
    )


    # 10. 핵심 특징 중앙값 분석
    straight_cols = [
        f"{name}_Straight"
        for name in FINGERS
    ]

    key_cols = straight_cols + [
        "Thumb_Separation",
        "Thumb_Dy_Image"
    ]

    medians = features.groupby(
        "gesture"
    )[key_cols].median().reindex(GESTURES)

    medians.to_csv(
        RESULT_DIR / "feature_medians.csv"
    )


    # 11. 분위수 분석
    quantiles = features.groupby(
        "gesture"
    )[key_cols].quantile(
        [0.1, 0.5, 0.9]
    )

    quantiles.to_csv(
        RESULT_DIR / "feature_quantiles.csv"
    )


    # 12. Box Plot 생성
    fig, axs = plt.subplots(
        2,
        4,
        figsize=(19, 9)
    )

    for ax, col in zip(
        axs.flat,
        key_cols
    ):

        groups = [
            features.loc[
                features["gesture"] == gesture,
                col
            ].to_numpy()
            for gesture in GESTURES
        ]

        ax.boxplot(
            groups,
            showfliers=True
        )

        ax.set_xticks(
            range(1, len(GESTURES) + 1),
            GESTURES,
            rotation=45,
            ha="right"
        )

        ax.set_title(col)

        ax.grid(
            axis="y",
            alpha=0.3
        )

        if col.endswith("_Straight"):
            ax.set_ylim(0, 1.05)

        if col == "Thumb_Dy_Image":
            ax.axhline(
                0,
                color="gray",
                linestyle="--"
            )

    axs.flat[-1].axis("off")

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR / "feature_distribution.png",
        dpi=180
    )

    if args.show:
        plt.show()

    plt.close(fig)


    # 13. 최종 결과 출력
    print(
        f"\nValid / total frames: "
        f"{len(features)} / {total}"
    )

    print("\n===== Feature Medians =====")

    print(
        medians.round(3).to_string()
    )

    print(f"\nSaved: {RESULT_DIR}")


if __name__ == "__main__":
    main()
