import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ==============================
# 1. 기본 설정
# ==============================

BASE_DIR = Path(__file__).resolve().parent
TRACK1_DIR = BASE_DIR.parent

DATA_DIR = TRACK1_DIR / "data" / "baseline"
OUTPUT_DIR = BASE_DIR / "data"

EPS = 1e-8

GESTURES = [
    "Open_Palm",
    "Closed_Fist",
    "Victory",
    "Thumb_Up",
    "Thumb_Down",
    "Pointing_Up",
    "ILoveYou"
]

LABEL_MAP = {
    gesture: i
    for i, gesture in enumerate(GESTURES)
}

ANGLES = [0, 30, 45, 60, 90]

FINGERS = {
    "Thumb":  (1, 2, 3, 4),
    "Index":  (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring":   (13, 14, 15, 16),
    "Pinky":  (17, 18, 19, 20)
}

DISTANCE_PAIRS = {
    "Thumb_Index_Dist": (4, 8),
    "Thumb_Middle_Dist": (4, 12),
    "Thumb_Ring_Dist": (4, 16),
    "Thumb_Pinky_Dist": (4, 20),
    "Index_Middle_Dist": (8, 12),
    "Middle_Ring_Dist": (12, 16),
    "Ring_Pinky_Dist": (16, 20),
    "Index_Pinky_Dist": (8, 20)
}


# ==============================
# 2. Landmark Parsing
# ==============================

def parse_points(value):

    try:

        points = np.asarray(
            json.loads(value),
            dtype=np.float64
        )

        if (
            points.shape == (21, 3)
            and np.isfinite(points).all()
        ):

            return points

    except (ValueError, TypeError):

        pass

    return None


# ==============================
# 3. 벡터 정규화
# ==============================

def unit_vector(vector):

    norm = np.linalg.norm(vector)

    if norm < EPS:

        raise ValueError(
            "Invalid vector length"
        )

    return vector / norm


# ==============================
# 4. 관절 각도 계산
# ==============================

def joint_angle(a, b, c):

    u = a - b
    v = c - b

    norm = (
        np.linalg.norm(u)
        * np.linalg.norm(v)
    )

    if norm < EPS:

        raise ValueError(
            "Invalid joint angle"
        )

    cosine = np.dot(u, v) / norm

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    return np.degrees(
        np.arccos(cosine)
    )


# ==============================
# 5. Finger Straightness
# ==============================

def straightness(points):

    total_length = np.linalg.norm(
        np.diff(points, axis=0),
        axis=1
    ).sum()

    if total_length < EPS:

        raise ValueError(
            "Invalid finger length"
        )

    straight_length = np.linalg.norm(
        points[-1] - points[0]
    )

    return (
        straight_length / total_length
    )


# ==============================
# 6. MLP-2D 특징 추출
# ==============================

def extract_2d_features(p2):

    # X, Y 좌표만 사용
    points = p2[:, :2].copy()

    # 손목 원점 이동
    points -= points[0].copy()

    # 손 크기 정규화
    scale = np.linalg.norm(
        points[9] - points[0]
    )

    if scale < EPS:

        raise ValueError(
            "Invalid 2D scale"
        )

    points /= scale

    # (21, 2) -> (42,)
    return points.flatten()


# ==============================
# 7. MLP-3D 특징 추출
# ==============================

def extract_3d_features(p3):

    points = p3.copy()

    # 손목 원점 이동
    points -= points[0].copy()

    # 손 크기 정규화
    scale = np.linalg.norm(
        points[9] - points[0]
    )

    if scale < EPS:

        raise ValueError(
            "Invalid 3D scale"
        )

    points /= scale

    # (21, 3) -> (63,)
    return points.flatten()


# ==============================
# 8. Geometric Feature 추출
# ==============================

def extract_geometric_features(p3, p2):

    features = {}

    for finger, ids in FINGERS.items():

        points = p3[list(ids)]

        if finger == "Thumb":

            joint1 = "MCP"
            joint2 = "IP"

        else:

            joint1 = "PIP"
            joint2 = "DIP"

        features[f"{finger}_{joint1}"] = (
            joint_angle(*points[:3])
        )

        features[f"{finger}_{joint2}"] = (
            joint_angle(*points[1:])
        )

        features[f"{finger}_Straight"] = (
            straightness(points)
        )

    scale = np.linalg.norm(
        p3[9] - p3[0]
    )

    if scale < EPS:

        raise ValueError(
            "Invalid geometric scale"
        )

    features["Thumb_Separation"] = (
        np.linalg.norm(
            p3[4] - p3[5]
        ) / scale
    )

    features["Thumb_Dy_Image"] = (
        p2[2, 1] - p2[4, 1]
    )

    return features


# ==============================
# 9. 손 Local Coordinate 생성
# ==============================

def to_local_coordinates(p3):

    # 손목을 원점으로 설정
    origin = p3[0]

    # X축: 검지 MCP -> 새끼 MCP
    x_axis = unit_vector(
        p3[17] - p3[5]
    )

    # Y축: 손목 -> 중지 MCP
    y_axis = p3[9] - p3[0]

    # Gram-Schmidt 직교화
    y_axis = (
        y_axis
        - np.dot(y_axis, x_axis) * x_axis
    )

    y_axis = unit_vector(y_axis)

    # Z축: X와 Y 외적
    z_axis = unit_vector(
        np.cross(x_axis, y_axis)
    )

    rotation = np.column_stack([
        x_axis,
        y_axis,
        z_axis
    ])

    # 손바닥 너비 정규화
    scale = np.linalg.norm(
        p3[17] - p3[5]
    )

    if scale < EPS:

        raise ValueError(
            "Invalid palm scale"
        )

    local = (
        (p3 - origin) @ rotation
    ) / scale

    return local


# ==============================
# 10. Local Feature 추출
# ==============================

def extract_local_features(p3):

    local = to_local_coordinates(p3)

    features = {}

    # ------------------------------
    # 손가락별 방향 및 끝점 위치
    # 5 Fingers * 6 Features = 30
    # ------------------------------

    for finger, ids in FINGERS.items():

        base = local[ids[0]]
        tip = local[ids[-1]]

        direction = unit_vector(
            tip - base
        )

        features[f"{finger}_Dir_X"] = (
            direction[0]
        )

        features[f"{finger}_Dir_Y"] = (
            direction[1]
        )

        features[f"{finger}_Dir_Z"] = (
            direction[2]
        )

        features[f"{finger}_Tip_X"] = (
            tip[0]
        )

        features[f"{finger}_Tip_Y"] = (
            tip[1]
        )

        features[f"{finger}_Tip_Z"] = (
            tip[2]
        )

    # ------------------------------
    # 손가락 끝점 간 거리
    # 8 Features
    # ------------------------------

    for name, (a, b) in DISTANCE_PAIRS.items():

        features[name] = np.linalg.norm(
            local[a] - local[b]
        )

    # 총 38 Features
    return features


# ==============================
# 11. 전체 특징 추출
# ==============================

def extract_all_features(p3, p2):

    # MLP-2D
    feature_2d = extract_2d_features(
        p2
    )

    # MLP-3D
    feature_3d = extract_3d_features(
        p3
    )

    # MLP-Geometric
    geometric = extract_geometric_features(
        p3,
        p2
    )

    feature_geometric = np.asarray(
        list(geometric.values())
    )

    # Local Features
    local = extract_local_features(
        p3
    )

    feature_local = np.asarray(
        list(local.values())
    )

    # MLP-Combined
    feature_combined = np.concatenate([
        feature_geometric,
        feature_local
    ])

    features = {
        "2d": feature_2d,
        "3d": feature_3d,
        "geometric": feature_geometric,
        "combined": feature_combined
    }

    expected_dimensions = {
        "2d": 42,
        "3d": 63,
        "geometric": 17,
        "combined": 55
    }

    for name, vector in features.items():

        if vector.shape != (
            expected_dimensions[name],
        ):

            raise ValueError(
                f"Invalid feature shape: {name}"
            )

        if not np.isfinite(vector).all():

            raise ValueError(
                f"Invalid features: {name}"
            )

    feature_names = {
        "geometric": list(geometric.keys()),
        "local": list(local.keys()),
        "combined": (
            list(geometric.keys())
            + list(local.keys())
        )
    }

    return features, feature_names


# ==============================
# 12. Dataset 생성
# ==============================

def prepare_dataset(data_dir, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    x_2d = []
    x_3d = []
    x_geometric = []
    x_combined = []

    labels = []
    rotations = []
    groups = []

    metadata = []

    total_frames = 0
    no_hand_frames = 0
    invalid_frames = 0

    feature_names = {}

    csv_files = sorted(
        data_dir.rglob("samples.csv")
    )

    if not csv_files:

        raise FileNotFoundError(
            f"No samples.csv found: {data_dir}"
        )

    print(
        f"Found CSV files: {len(csv_files)}"
    )

    # ------------------------------
    # Baseline 데이터 불러오기
    # ------------------------------

    for path in csv_files:

        df = pd.read_csv(
            path,
            keep_default_na=False
        )

        for _, row in df.iterrows():

            gesture = row["expected"]
            direction = row["direction"]

            angle = int(
                row["nominal_angle_deg"]
            )

            if (
                gesture not in GESTURES
                or direction != "yaw_left"
                or angle not in ANGLES
            ):

                continue

            total_frames += 1

            # CSV 단위 그룹
            # 연속 촬영 프레임 구분에 활용
            group = str(
                path.relative_to(data_dir)
            )

            record = {
                "subject": row["subject"],
                "session": row["session"],
                "trial": row["trial"],
                "sample": row["sample"],
                "gesture": gesture,
                "label": LABEL_MAP[gesture],
                "rotation": angle,
                "direction": direction,
                "group": group,
                "baseline_predicted": row["predicted"],
                "source_csv": group,
                "frame_path": row["frame_path"],
                "valid": False,
                "dataset_index": -1,
                "status": ""
            }

            # ------------------------------
            # 손 미검출 데이터 제외
            # ------------------------------

            detected = str(
                row["hand_detected"]
            ).strip().lower()

            if detected not in (
                "1",
                "1.0",
                "true"
            ):

                no_hand_frames += 1

                record["status"] = "NO_HAND"

                metadata.append(record)

                continue

            # ------------------------------
            # Landmark Parsing
            # ------------------------------

            p3 = parse_points(
                row["world_landmarks"]
            )

            p2 = parse_points(
                row["image_landmarks"]
            )

            if p3 is None or p2 is None:

                invalid_frames += 1

                record["status"] = (
                    "INVALID_LANDMARK"
                )

                metadata.append(record)

                continue

            # ------------------------------
            # 특징 추출
            # ------------------------------

            try:

                features, feature_names = (
                    extract_all_features(
                        p3,
                        p2
                    )
                )

            except ValueError:

                invalid_frames += 1

                record["status"] = (
                    "INVALID_FEATURE"
                )

                metadata.append(record)

                continue

            # ------------------------------
            # 특징 배열 저장
            # ------------------------------

            index = len(labels)

            x_2d.append(
                features["2d"]
            )

            x_3d.append(
                features["3d"]
            )

            x_geometric.append(
                features["geometric"]
            )

            x_combined.append(
                features["combined"]
            )

            labels.append(
                LABEL_MAP[gesture]
            )

            rotations.append(angle)

            groups.append(group)

            record["valid"] = True

            record["dataset_index"] = index

            record["status"] = "VALID"

            metadata.append(record)

    if not labels:

        raise RuntimeError(
            "No valid samples found"
        )

    # ------------------------------
    # NumPy 배열 변환
    # ------------------------------

    x_2d = np.asarray(
        x_2d,
        dtype=np.float32
    )

    x_3d = np.asarray(
        x_3d,
        dtype=np.float32
    )

    x_geometric = np.asarray(
        x_geometric,
        dtype=np.float32
    )

    x_combined = np.asarray(
        x_combined,
        dtype=np.float32
    )

    labels = np.asarray(
        labels,
        dtype=np.int64
    )

    rotations = np.asarray(
        rotations,
        dtype=np.int64
    )

    groups = np.asarray(
        groups,
        dtype=str
    )

    # ------------------------------
    # Dataset 저장
    # ------------------------------

    np.savez_compressed(
        output_dir / "dataset.npz",

        X_2d=x_2d,
        X_3d=x_3d,
        X_geometric=x_geometric,
        X_combined=x_combined,

        y=labels,

        angles=rotations,
        groups=groups,

        class_names=np.asarray(
            GESTURES,
            dtype=str
        )
    )

    # ------------------------------
    # Metadata 저장
    # ------------------------------

    metadata_df = pd.DataFrame(
        metadata
    )

    metadata_df.to_csv(
        output_dir / "metadata.csv",
        index=False
    )

    # ------------------------------
    # Feature Name 저장
    # ------------------------------

    feature_names["2d"] = [
        f"Landmark_{i}_{axis}"
        for i in range(21)
        for axis in ["X", "Y"]
    ]

    feature_names["3d"] = [
        f"Landmark_{i}_{axis}"
        for i in range(21)
        for axis in ["X", "Y", "Z"]
    ]

    with open(
        output_dir / "feature_names.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            feature_names,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ------------------------------
    # Label Map 저장
    # ------------------------------

    with open(
        output_dir / "label_map.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            LABEL_MAP,
            f,
            indent=4
        )

    # ==============================
    # 13. 결과 출력
    # ==============================

    print(
        "\n===== Dataset Summary ====="
    )

    print(
        f"Total Frames   : {total_frames}"
    )

    print(
        f"Valid Frames   : {len(labels)}"
    )

    print(
        f"No Hand        : {no_hand_frames}"
    )

    print(
        f"Invalid Frames : {invalid_frames}"
    )

    print(
        "\n===== Feature Shapes ====="
    )

    print(
        "MLP-2D        :", x_2d.shape
    )

    print(
        "MLP-3D        :", x_3d.shape
    )

    print(
        "MLP-Geometric :", x_geometric.shape
    )

    print(
        "MLP-Combined  :", x_combined.shape
    )

    print(
        "Labels        :", labels.shape
    )

    print(
        "Unique Groups :", len(np.unique(groups))
    )

    # ------------------------------
    # 제스처 및 각도별 분포
    # ------------------------------

    valid_df = metadata_df[
        metadata_df["valid"]
    ]

    distribution = pd.crosstab(
        valid_df["gesture"],
        valid_df["rotation"]
    ).reindex(
        index=GESTURES,
        columns=ANGLES,
        fill_value=0
    )

    distribution["Total"] = (
        distribution.sum(axis=1)
    )

    distribution.loc["Total"] = (
        distribution.sum(axis=0)
    )

    print(
        "\n===== Class Distribution ====="
    )

    print(distribution.to_string())

    distribution.to_csv(
        output_dir / "distribution.csv"
    )

    print(
        "\n===== Label Map ====="
    )

    for gesture, label in LABEL_MAP.items():

        print(
            f"{label}: {gesture}"
        )

    print(
        f"\nSaved: {output_dir}"
    )


# ==============================
# 14. Main
# ==============================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR
    )

    args = parser.parse_args()

    prepare_dataset(
        args.data,
        args.output
    )


if __name__ == "__main__":

    main()