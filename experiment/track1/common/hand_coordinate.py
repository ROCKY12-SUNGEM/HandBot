import json
import ast
import numpy as np


EPS = 1e-8

FINGERS = {
    "Thumb": (1, 2, 3, 4),
    "Index": (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring": (13, 14, 15, 16),
    "Pinky": (17, 18, 19, 20),
}


# ==========================================
# 1. Parse landmarks
# ==========================================

def parse_landmarks(value):

    if isinstance(value, str):
        try:
            data = json.loads(value)
        except json.JSONDecodeError:
            data = ast.literal_eval(value)
    else:
        data = value

    if isinstance(data, dict):
        data = data.get("landmarks", data.get("landmark"))

    if (
        isinstance(data, list)
        and len(data) == 1
        and isinstance(data[0], list)
    ):
        data = data[0]

    if isinstance(data, list) and data:
        if isinstance(data[0], dict):
            data = [
                [p["x"], p["y"], p["z"]]
                for p in data
            ]

    pts = np.asarray(data, dtype=float)

    if pts.shape != (21, 3):
        raise ValueError(
            f"Invalid landmark shape: {pts.shape}"
        )

    if not np.isfinite(pts).all():
        raise ValueError("Invalid landmark values")

    return pts


# ==========================================
# 2. Normalize vector
# ==========================================

def normalize(v):

    norm = np.linalg.norm(v)

    if norm < EPS:
        raise ValueError("Zero-length vector")

    return v / norm


# ==========================================
# 3. Hand local coordinate system
# ==========================================

def create_local_frame(pts):

    # Wrist origin
    origin = pts[0]

    # Palm horizontal direction
    x_axis = normalize(pts[17] - pts[5])

    # Wrist to middle MCP
    y_raw = pts[9] - origin

    # Gram-Schmidt orthogonalization
    y_axis = normalize(
        y_raw - np.dot(y_raw, x_axis) * x_axis
    )

    # Palm normal vector
    z_axis = normalize(
        np.cross(x_axis, y_axis)
    )

    # 3x3 rotation matrix
    rotation = np.column_stack([
        x_axis,
        y_axis,
        z_axis,
    ])

    # Palm width for scale normalization
    scale = np.linalg.norm(pts[17] - pts[5])

    if scale < EPS:
        raise ValueError("Invalid palm width")

    return origin, rotation, scale


# ==========================================
# 4. World -> Local coordinates
# ==========================================

def world_to_local(pts):

    origin, rotation, scale = create_local_frame(pts)

    # Translation + rotation + scale normalization
    local = (pts - origin) @ rotation

    local = local / scale

    return local


# ==========================================
# 5. Joint angle
# ==========================================

def joint_angle(a, b, c):

    v1 = normalize(a - b)
    v2 = normalize(c - b)

    cosine = np.clip(
        np.dot(v1, v2),
        -1.0,
        1.0,
    )

    return np.degrees(
        np.arccos(cosine)
    )


# ==========================================
# 6. Geometric feature extraction
# ==========================================

def extract_local_features(pts):

    local = world_to_local(pts)

    features = {}

    for finger, ids in FINGERS.items():

        base, joint1, joint2, tip = ids

        # Finger direction vector
        direction = normalize(
            local[tip] - local[base]
        )

        features[f"{finger}_Dir_X"] = direction[0]
        features[f"{finger}_Dir_Y"] = direction[1]
        features[f"{finger}_Dir_Z"] = direction[2]

        # Joint angles
        features[f"{finger}_Angle_1"] = joint_angle(
            local[base],
            local[joint1],
            local[joint2],
        )

        features[f"{finger}_Angle_2"] = joint_angle(
            local[joint1],
            local[joint2],
            local[tip],
        )

        # Tip to base distance
        features[f"{finger}_Tip_Base"] = np.linalg.norm(
            local[tip] - local[base]
        )

        # Tip to wrist distance
        features[f"{finger}_Tip_Wrist"] = np.linalg.norm(
            local[tip] - local[0]
        )

    # Relative finger distances
    features["Thumb_Index_Dist"] = np.linalg.norm(
        local[4] - local[8]
    )

    features["Index_Pinky_Dist"] = np.linalg.norm(
        local[8] - local[20]
    )

    features["Thumb_Pinky_Dist"] = np.linalg.norm(
        local[4] - local[20]
    )

    return features