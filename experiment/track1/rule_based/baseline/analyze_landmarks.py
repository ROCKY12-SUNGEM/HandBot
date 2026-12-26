
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


# 2. 손 관절 연결 구조
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

JOINTS = {
    "Thumb_IP": (2, 3, 4),
    "Index": (5, 6, 7),
    "Middle": (9, 10, 11),
    "Ring": (13, 14, 15),
    "Pinky": (17, 18, 19)
}


# 3. Landmark 데이터 변환
def parse_landmarks(value):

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


# 4. 관절 각도 계산
def joint_angle(a, b, c):

    v1 = a - b
    v2 = c - b

    norm = (
        np.linalg.norm(v1)
        * np.linalg.norm(v2)
    )

    if norm < 1e-8:
        return np.nan

    cosine = np.dot(v1, v2) / norm
    cosine = np.clip(cosine, -1, 1)

    return np.degrees(np.arccos(cosine))


# 5. CSV 데이터 불러오기
def load_data(data_dir):

    frames = []

    for path in sorted(data_dir.rglob("samples.csv")):

        df = pd.read_csv(
            path,
            keep_default_na=False
        )

        df["folder"] = str(path.parent)

        frames.append(df)

    if not frames:
        raise SystemExit(
            f"No CSV files found: {data_dir}"
        )

    return pd.concat(
        frames,
        ignore_index=True
    )


# 6. 제스처별 분석
def analyze(data, gesture, output, show=False):

    data = data[
        (data["expected"] == gesture)
        & (data["direction"] == "yaw_left")
        & (
            pd.to_numeric(
                data["hand_detected"],
                errors="coerce"
            ) == 1
        )
    ]

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    fig = plt.figure(figsize=(20, 8))

    records = []

    for i, angle in enumerate(ANGLES):

        subset = data[
            pd.to_numeric(
                data["nominal_angle_deg"],
                errors="coerce"
            ) == angle
        ]

        valid = []

        # 유효한 Landmark 확인
        for _, row in subset.iterrows():

            p3 = parse_landmarks(
                row["world_landmarks"]
            )

            p2 = parse_landmarks(
                row["image_landmarks"]
            )

            if p3 is None:
                continue

            # 모든 유효한 3D 프레임의 관절 각도 계산
            records.append({
                "Rotation": angle,
                **{
                    name: joint_angle(
                        p3[a], p3[b], p3[c]
                    )
                    for name, (a, b, c) in JOINTS.items()
                }
            })

            if p2 is not None:
                valid.append((row, p2, p3))


        # 7. 그래프 영역 설정
        ax = fig.add_subplot(
            2,
            len(ANGLES),
            i + 1
        )

        ax3 = fig.add_subplot(
            2,
            len(ANGLES),
            i + 1 + len(ANGLES),
            projection="3d"
        )

        ax.set_title(f"{angle} deg")
        ax.axis("off")

        ax3.set_title(f"3D: {angle} deg")

        # 측정 데이터가 없는 경우
        if not valid:

            ax.text(
                0.5, 0.5,
                "No data",
                ha="center",
                va="center",
                transform=ax.transAxes
            )

            ax3.set_axis_off()

            continue


        # 8. 대표 프레임 선택
        row, p2, p3 = valid[len(valid) // 2]

        image_path = (
            Path(row["folder"])
            / row["frame_path"]
        )


        # 9. 원본 이미지 + 2D Landmark
        if image_path.is_file():

            image = plt.imread(image_path)

            h, w = image.shape[:2]

            x = p2[:, 0] * w
            y = p2[:, 1] * h

            ax.imshow(image)

            ax.scatter(
                x, y,
                color="lime",
                s=12
            )

            for a, b in CONNECTIONS:

                ax.plot(
                    x[[a, b]],
                    y[[a, b]],
                    color="lime"
                )

        else:

            ax.text(
                0.5, 0.5,
                "Image missing",
                ha="center",
                va="center",
                transform=ax.transAxes
            )

        ax.set_title(
            f"{angle} deg | {row['predicted']}"
        )


        # 10. 3D Landmark 정규화
        # Translation Normalization
        # 손목을 원점으로 이동
        p = p3 - p3[0]

        # Scale Normalization
        # 손목과 중지 시작 관절 사이 거리
        scale = np.linalg.norm(p[9])

        if scale < 1e-8:

            ax3.set_title(
                f"3D: {angle} deg (invalid scale)"
            )

            continue

        p = p / scale


        # 11. 3D Landmark 시각화
        ax3.scatter(
            p[:, 0],
            p[:, 1],
            p[:, 2],
            color="red",
            s=15
        )

        for a, b in CONNECTIONS:

            ax3.plot(
                p[[a, b], 0],
                p[[a, b], 1],
                p[[a, b], 2],
                color="blue"
            )

        ax3.set_xlim(-3, 3)
        ax3.set_ylim(-3, 3)
        ax3.set_zlim(-3, 3)

        ax3.set_xlabel("X")
        ax3.set_ylabel("Y")
        ax3.set_zlabel("Z")

        ax3.set_box_aspect([1, 1, 1])

        ax3.view_init(
            elev=20,
            azim=-70
        )


    # 12. Landmark Comparison 저장
    fig.suptitle(
        f"{gesture} - Hand Landmark Comparison",
        fontsize=18
    )

    fig.tight_layout()

    fig.savefig(
        output / "landmark_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    if show:
        plt.show()

    plt.close(fig)


    # 13. Joint Angle Analysis
    if not records:

        print(
            f"{gesture}: no valid world landmarks"
        )

        return

    result = pd.DataFrame(records)

    stats = result.groupby("Rotation")

    summary = (
        stats[list(JOINTS)]
        .mean()
        .round(2)
    )

    summary["Samples"] = stats.size()


    # 14. 평균 관절 각도 CSV 저장
    summary.to_csv(
        output / "joint_angle_summary.csv"
    )


    # 15. 관절 각도 그래프
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    summary[list(JOINTS)].plot(
        ax=ax,
        marker="o"
    )

    ax.set_title(
        f"{gesture} - Finger Joint Angles"
    )

    ax.set_xlabel("Hand Rotation (deg)")
    ax.set_ylabel("Joint Angle (deg)")

    ax.set_ylim(0, 180)

    ax.grid(
        True,
        alpha=0.3
    )

    fig.tight_layout()


    # 16. Joint Angle Comparison 저장
    fig.savefig(
        output / "joint_angle_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    if show:
        plt.show()

    plt.close(fig)


    # 17. 터미널 분석 결과 출력
    print(
        f"\n===== {gesture} Joint Angle Analysis ====="
    )

    print(summary)

    print(f"Saved: {output}")


# 18. Main Function
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gesture",
        choices=GESTURES,
        default="Open_Palm"
    )

    parser.add_argument(
        "--all",
        action="store_true"
    )

    parser.add_argument(
        "--show",
        action="store_true"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=BASE_DIR / "data" / "baseline"
    )

    args = parser.parse_args()

    data = load_data(args.data)

    gestures = (
        GESTURES
        if args.all
        else [args.gesture]
    )

    for gesture in gestures:

        if gesture not in set(data["expected"]):

            print(
                f"Skipping {gesture}: no samples"
            )

            continue

        output = (
            BASE_DIR
            / "results"
            / "baseline"
            / gesture
        )

        analyze(
            data,
            gesture,
            output,
            args.show
        )


if __name__ == "__main__":
    main()
