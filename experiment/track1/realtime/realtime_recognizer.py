import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from gesture_pipeline import predict_gesture
from temporal_filter import TemporalFilter


# ==========================================
# 1. Settings
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "assets"
    / "models"
    / "gesture_recognizer.task"
)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),

    (0, 5), (5, 6), (6, 7), (7, 8),

    (5, 9), (9, 10), (10, 11), (11, 12),

    (9, 13), (13, 14), (14, 15), (15, 16),

    (13, 17), (17, 18), (18, 19), (19, 20),

    (0, 17),
]


# ==========================================
# 2. Convert landmarks to NumPy array
# ==========================================

def landmarks_to_numpy(landmarks):

    if not landmarks:
        return None

    points = np.array(
        [
            [p.x, p.y, p.z]
            for p in landmarks
        ],
        dtype=float,
    )

    if points.shape != (21, 3):
        return None

    if not np.isfinite(points).all():
        return None

    return points


# ==========================================
# 3. Draw landmarks
# ==========================================

def draw_landmarks(frame, points):

    if points is None:
        return

    height, width = frame.shape[:2]

    coords = [
        (
            int(x * width),
            int(y * height),
        )
        for x, y, z in points
    ]

    # Draw hand skeleton
    for a, b in CONNECTIONS:

        cv2.line(
            frame,
            coords[a],
            coords[b],
            (0, 255, 0),
            2,
        )

    # Draw joints
    for point in coords:

        cv2.circle(
            frame,
            point,
            4,
            (0, 255, 255),
            -1,
        )


# ==========================================
# 4. Draw status panel
# ==========================================

def draw_panel(
    frame,
    prediction,
    infer_ms,
    extra_ms,
    fps,
    stable_gesture,
    temporal_filter,
):

    colors = {
        "BASELINE": (255, 255, 255),
        "V2": (255, 200, 0),
        "V3": (0, 255, 0),
        "REJECT": (0, 165, 255),
        "NO_HAND": (0, 0, 255),
    }

    color = colors.get(
        prediction.stage,
        (255, 255, 255),
    )

    if stable_gesture == "NO_HAND":

        stable_color = (0, 0, 255)

    elif stable_gesture == "None":

        stable_color = (0, 165, 255)

    else:

        stable_color = (0, 255, 0)

    lines = [

        (
            f"Baseline : {prediction.baseline}",
            (255, 255, 255),
        ),

        (
            f"Hybrid V2: {prediction.v2}",
            (255, 255, 255),
        ),

        (
            f"Final    : {prediction.final}",
            color,
        ),

        (
            f"Stable   : {stable_gesture}",
            stable_color,
        ),

        (
            f"Confirm  : {temporal_filter.count}/"
            f"{temporal_filter.confirm_frames}",
            stable_color,
        ),

        (
            f"Stage    : {prediction.stage}",
            color,
        ),

        (
            f"MP Score : {prediction.score:.2f}",
            (255, 255, 255),
        ),

        (
            f"Inference: {infer_ms:.2f} ms",
            (255, 255, 255),
        ),

        (
            f"Postproc : {extra_ms:.2f} ms",
            (255, 255, 255),
        ),

        (
            f"FPS      : {fps:.1f}",
            (255, 255, 255),
        ),
    ]

    # Transparent background
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (5, 5),
        (380, 310),
        (0, 0, 0),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0,
        frame,
    )

    # Draw text
    for i, (text, text_color) in enumerate(lines):

        cv2.putText(
            frame,
            text,
            (15, 30 + i * 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            text_color,
            2,
            cv2.LINE_AA,
        )


# ==========================================
# 5. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--mode",
        choices=["video", "image"],
        default="video",
    )

    parser.add_argument(
        "--mirror",
        action="store_true",
    )

    parser.add_argument(
        "--confirm-frames",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    # ======================================
    # 6. Temporal Filter
    # ======================================

    temporal_filter = TemporalFilter(
        confirm_frames=args.confirm_frames
    )

    # ======================================
    # 7. Model settings
    # ======================================

    if not args.model.is_file():

        raise FileNotFoundError(
            f"Model not found: {args.model}"
        )

    running_mode = (
        vision.RunningMode.VIDEO
        if args.mode == "video"
        else vision.RunningMode.IMAGE
    )

    options = vision.GestureRecognizerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(args.model)
        ),

        running_mode=running_mode,

        num_hands=1,
    )

    # ======================================
    # 8. Camera settings
    # ======================================

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "Camera open failed."
        )

    previous_timestamp = -1

    fps = 0.0

    print("\n========== HandBot Realtime ==========")

    print(f"Model          : {args.model}")
    print(f"Running Mode   : {args.mode}")
    print(f"Confirm Frames : {args.confirm_frames}")
    print(f"Camera         : {args.camera}")
    print(f"Mirror         : {args.mirror}")

    print("\nPress Q or ESC to exit.\n")

    # ======================================
    # 9. Realtime recognition
    # ======================================

    try:

        with vision.GestureRecognizer.create_from_options(
            options
        ) as recognizer:

            previous_time = time.perf_counter()

            while True:

                success, frame = cap.read()

                if not success:
                    break

                # Mirror image
                if args.mirror:

                    frame = cv2.flip(frame, 1)

                # BGR -> RGB
                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(

                    image_format=mp.ImageFormat.SRGB,

                    data=rgb,
                )

                # ==================================
                # 10. Timestamp
                # ==================================

                timestamp = max(

                    time.monotonic_ns() // 1_000_000,

                    previous_timestamp + 1,
                )

                previous_timestamp = timestamp

                # ==================================
                # 11. MediaPipe inference
                # ==================================

                start = time.perf_counter()

                if args.mode == "video":

                    result = recognizer.recognize_for_video(
                        mp_image,
                        timestamp,
                    )

                else:

                    result = recognizer.recognize(
                        mp_image
                    )

                infer_ms = (
                    time.perf_counter() - start
                ) * 1000

                # ==================================
                # 12. Initialize prediction
                # ==================================

                baseline = "None"
                score = 0.0

                p2 = None
                p3 = None

                hand_detected = bool(
                    result.hand_landmarks
                )

                post_start = time.perf_counter()

                # ==================================
                # 13. Extract gesture and landmarks
                # ==================================

                if hand_detected:

                    # Image landmarks
                    p2 = landmarks_to_numpy(
                        result.hand_landmarks[0]
                    )

                    # World landmarks
                    if result.hand_world_landmarks:

                        p3 = landmarks_to_numpy(
                            result.hand_world_landmarks[0]
                        )

                    # Original gesture prediction
                    if (
                        result.gestures
                        and result.gestures[0]
                    ):

                        top = result.gestures[0][0]

                        baseline = (
                            top.category_name or "None"
                        )

                        score = top.score

                # ==================================
                # 14. Hybrid gesture prediction
                # ==================================

                prediction = predict_gesture(

                    baseline=baseline,

                    p3=p3,

                    p2=p2,

                    score=score,

                    hand_detected=hand_detected,
                )

                # ==================================
                # 15. Temporal Filtering
                # ==================================

                stable_gesture = temporal_filter.update(
                    prediction.final
                )

                extra_ms = (
                    time.perf_counter() - post_start
                ) * 1000

                # ==================================
                # 16. FPS calculation
                # ==================================

                now = time.perf_counter()

                dt = now - previous_time

                previous_time = now

                instant_fps = 1.0 / max(
                    dt,
                    1e-8,
                )

                if fps == 0:

                    fps = instant_fps

                else:

                    fps = (
                        0.9 * fps
                        + 0.1 * instant_fps
                    )

                # ==================================
                # 17. Visualization
                # ==================================

                draw_landmarks(
                    frame,
                    p2,
                )

                draw_panel(

                    frame,

                    prediction,

                    infer_ms,

                    extra_ms,

                    fps,

                    stable_gesture,

                    temporal_filter,
                )

                cv2.imshow(

                    "HandBot - Hybrid V3 + Temporal Filter",

                    frame,
                )

                # ==================================
                # 18. Keyboard input
                # ==================================

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:

                    break

    # ======================================
    # 19. Cleanup
    # ======================================

    finally:

        temporal_filter.reset()

        cap.release()

        cv2.destroyAllWindows()

        print("\nHandBot terminated.")


if __name__ == "__main__":
    main()