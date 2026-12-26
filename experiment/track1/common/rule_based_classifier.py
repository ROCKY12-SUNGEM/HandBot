import math

# Finger straightness thresholds
THRESHOLDS = {
    "Index": 0.86,
    "Middle": 0.88,
    "Ring": 0.86,
    "Pinky": 0.83,
}


def classify_gesture(features):

    try:
        values = [
            float(features[f"{finger}_Straight"])
            for finger in THRESHOLDS
        ]

        states = tuple(
            value >= threshold
            for value, threshold
            in zip(values, THRESHOLDS.values())
        )

        thumb = float(features["Thumb_Straight"])
        dy = float(features["Thumb_Dy_Image"])

    except (KeyError, ValueError, TypeError):
        return "None"

    # Invalid feature handling
    if not all(math.isfinite(v) for v in values + [thumb, dy]):
        return "None"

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

    # All four fingers are folded
    if states == (False, False, False, False):

        if dy >= 0.08 and thumb >= 0.95:
            return "Thumb_Up"

        if dy <= 0.065:
            return "Closed_Fist"

    # Unknown or ambiguous gesture
    return "None"