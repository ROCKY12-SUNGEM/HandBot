from dataclasses import dataclass

import numpy as np

from HandBot.experiment.track1.common.analyze_features import extract_features
from HandBot.experiment.track1.common.hand_coordinate import extract_local_features


# ==========================================
# 1. Settings
# ==========================================

GESTURES = {
    "Open_Palm",
    "Closed_Fist",
    "Victory",
    "Thumb_Up",
    "Thumb_Down",
    "Pointing_Up",
    "ILoveYou",
}

V2_THRESHOLDS = {
    "Index": 0.86,
    "Middle": 0.92,
    "Ring": 0.86,
    "Pinky": 0.80,
}

V3_DISTANCE = 0.80
V3_ANGLE = 107.5
V3_DIRECTION = -0.55


# ==========================================
# 2. Prediction result
# ==========================================

@dataclass
class GesturePrediction:

    baseline: str
    v2: str
    final: str
    stage: str
    score: float = 0.0


# ==========================================
# 3. V2 Classifier
# ==========================================

def classify_v2(features):

    if features is None:
        return "None"

    try:

        thumb = float(
            features["Thumb_Straight"]
        )

        dy = float(
            features["Thumb_Dy_Image"]
        )

        values = [
            float(features[f"{finger}_Straight"])
            for finger in V2_THRESHOLDS
        ]

    except (KeyError, TypeError, ValueError):
        return "None"

    if not np.isfinite(
        values + [thumb, dy]
    ).all():
        return "None"

    states = tuple(
        value >= threshold
        for value, threshold in zip(
            values,
            V2_THRESHOLDS.values(),
        )
    )

    # Thumb Down
    if dy <= -0.04:

        if sum(states) <= 1:
            return "Thumb_Down"

        return "None"

    # Index, Middle, Ring, Pinky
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

        # Thumb Up
        if dy >= 0.08 and thumb >= 0.95:
            return "Thumb_Up"

        # Closed Fist
        if dy <= 0.065:

            # FistGuard
            if thumb < 0.80 or dy < 0.020:
                return "None"

            return "Closed_Fist"

    return "None"


# ==========================================
# 4. V3 Classifier
# ==========================================

def classify_v3(local_features):

    if local_features is None:
        return "None"

    try:

        distance = float(
            local_features["Index_Pinky_Dist"]
        )

        angle = float(
            local_features["Index_Angle_1"]
        )

        direction = float(
            local_features["Pinky_Dir_Y"]
        )

    except (KeyError, TypeError, ValueError):
        return "None"

    if not np.isfinite(
        [distance, angle, direction]
    ).all():
        return "None"

    # V3 Guarded
    if distance >= V3_DISTANCE:
        return "ILoveYou"

    return "None"


# ==========================================
# 5. Integrated Pipeline
# ==========================================

def predict_gesture(
    baseline,
    p3=None,
    p2=None,
    score=0.0,
    hand_detected=True,
):

    # No hand detected
    if not hand_detected:

        return GesturePrediction(
            baseline="NO_HAND",
            v2="NO_HAND",
            final="NO_HAND",
            stage="NO_HAND",
            score=0.0,
        )

    # Stage 1: Baseline
    if baseline in GESTURES:

        return GesturePrediction(
            baseline=baseline,
            v2=baseline,
            final=baseline,
            stage="BASELINE",
            score=score,
        )

    # Invalid landmarks
    if p3 is None or p2 is None:

        return GesturePrediction(
            baseline=baseline,
            v2="None",
            final="None",
            stage="REJECT",
            score=score,
        )

    p3 = np.asarray(p3, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    if (
        p3.shape != (21, 3)
        or p2.shape != (21, 3)
        or not np.isfinite(p3).all()
        or not np.isfinite(p2).all()
    ):

        return GesturePrediction(
            baseline=baseline,
            v2="None",
            final="None",
            stage="REJECT",
            score=score,
        )

    # Stage 2: V2
    features = extract_features(p3, p2)

    v2 = classify_v2(features)

    if v2 in GESTURES:

        return GesturePrediction(
            baseline=baseline,
            v2=v2,
            final=v2,
            stage="V2",
            score=score,
        )

    # Stage 3: V3
    try:

        local_features = extract_local_features(
            p3
        )

        v3 = classify_v3(local_features)

    except (ValueError, TypeError, KeyError):

        v3 = "None"

    if v3 in GESTURES:

        return GesturePrediction(
            baseline=baseline,
            v2=v2,
            final=v3,
            stage="V3",
            score=score,
        )

    # Reject ambiguous gestures
    return GesturePrediction(
        baseline=baseline,
        v2=v2,
        final="None",
        stage="REJECT",
        score=score,
    )