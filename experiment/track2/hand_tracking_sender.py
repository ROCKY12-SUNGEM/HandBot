import argparse
import json
import socket
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. Import Track 1
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TRACK1_DIR = BASE_DIR.parent / "track1"

sys.path.insert(0, str(TRACK1_DIR))

from gesture_pipeline import predict_gesture
from temporal_filter import TemporalFilter

from realtime_recognizer import (
    MODEL_PATH,
    landmarks_to_numpy,
    draw_landmarks,
    draw_panel,
)


# ==========================================
# 2. Settings
# ==========================================

HOST = "127.0.0.1"
PORT = 5055

PALM_IDS = [0, 5, 9, 13, 17]

PALM_PAIRS = [
    (0, 5),
    (0, 9),
    (0, 13),
    (0, 17),
    (5, 17),
]


# ==========================================
# 3. Extract palm position and size
# ==========================================

def extract_palm(p2, width, height):

    if p2 is None:
        return None

    # Palm center in normalized image coordinates
    center = np.mean(
        p2[PALM_IDS, :2],
        axis=0,
    )

    # Convert to pixel coordinates
    pixel_points = (
        p2[:, :2]
        * np.array([width, height])
    )

    # Calculate multiple palm distances
    distances = [
        np.linalg.norm(
            pixel_points[a] - pixel_points[b]
        )
        for a, b in PALM_PAIRS
    ]

    # Normalize palm size
    palm_size = np.median(distances) / height

    values = [
        center[0],
        center[1],
        palm_size,
    ]

    if not np.isfinite(values).all():
        return None

    if palm_size < 1e-6:
        return None

    return {
        "x": float(center[0]),
        "y": float(center[1]),
        "size": float(palm_size),
    }


# ==========================================
# 4. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--confirm-frames",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--mirror",
        action="store_true",
    )

    args = parser.parse_args()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    temporal_filter = TemporalFilter(
        confirm_frames=args.confirm_frames
    )

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM,
    )

    options = vision.GestureRecognizerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_hands=1,
    )

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        cap.release()
        sock.close()
        raise RuntimeError("Camera open failed.")

    previous_timestamp = -1

    was_active = False

    tracking_id = None

    fps = 0.0

    print("===== HandBot Palm Tracking =====")
    print(f"UDP Target: {HOST}:{PORT}")
    print("Open_Palm : Tracking")
    print("Other     : Stop")
    print("Q / ESC   : Exit")

    try:

        with vision.GestureRecognizer.create_from_options(
            options
        ) as recognizer:

            previous_time = time.perf_counter()

            while True:

                success, frame = cap.read()

                if not success:
                    break

                if args.mirror:
                    frame = cv2.flip(frame, 1)

                height, width = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )

                timestamp = max(
                    time.monotonic_ns() // 1_000_000,
                    previous_timestamp + 1,
                )

                previous_timestamp = timestamp

                # ==================================
                # MediaPipe inference
                # ==================================

                start = time.perf_counter()

                result = recognizer.recognize_for_video(
                    mp_image,
                    timestamp,
                )

                infer_ms = (
                    time.perf_counter() - start
                ) * 1000

                post_start = time.perf_counter()

                p2 = None
                p3 = None

                baseline = "None"
                score = 0.0

                hand_detected = bool(
                    result.hand_landmarks
                )

                if hand_detected:

                    p2 = landmarks_to_numpy(
                        result.hand_landmarks[0]
                    )

                    if result.hand_world_landmarks:

                        p3 = landmarks_to_numpy(
                            result.hand_world_landmarks[0]
                        )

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
                # Hybrid V3
                # ==================================

                prediction = predict_gesture(
                    baseline=baseline,
                    p3=p3,
                    p2=p2,
                    score=score,
                    hand_detected=hand_detected,
                )

                stable_gesture = temporal_filter.update(
                    prediction.final
                )

                # ==================================
                # Palm tracking
                # ==================================

                palm = extract_palm(
                    p2,
                    width,
                    height,
                )

                active = (
                    stable_gesture == "Open_Palm"
                    and palm is not None
                )

                # Create a new tracking session
                if active and not was_active:

                    tracking_id = uuid.uuid4().hex

                    print("Tracking START")

                elif not active and was_active:

                    print("Tracking STOP")

                was_active = active

                packet = {
                    "gesture": stable_gesture,
                    "active": active,
                    "tracking_id": tracking_id,
                }

                if active:

                    packet.update(palm)

                # ==================================
                # UDP transmission
                # ==================================

                sock.sendto(
                    json.dumps(packet).encode("utf-8"),
                    (HOST, PORT),
                )

                extra_ms = (
                    time.perf_counter() - post_start
                ) * 1000

                # ==================================
                # FPS
                # ==================================

                now = time.perf_counter()

                dt = now - previous_time
                previous_time = now

                instant_fps = 1.0 / max(dt, 1e-8)

                fps = (
                    instant_fps
                    if fps == 0
                    else 0.9 * fps + 0.1 * instant_fps
                )

                # ==================================
                # Visualization
                # ==================================

                draw_landmarks(frame, p2)

                draw_panel(
                    frame,
                    prediction,
                    infer_ms,
                    extra_ms,
                    fps,
                    stable_gesture,
                    temporal_filter,
                )

                if palm is not None:

                    cx = int(palm["x"] * width)
                    cy = int(palm["y"] * height)

                    cv2.circle(
                        frame,
                        (cx, cy),
                        9,
                        (255, 0, 255),
                        -1,
                    )

                    cv2.putText(
                        frame,
                        "Palm Center",
                        (cx + 10, cy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 255),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Palm Size: {palm['size']:.3f}",
                        (15, height - 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                    )

                status = (
                    "TRACKING"
                    if active
                    else "STOP"
                )

                color = (
                    (0, 255, 0)
                    if active
                    else (0, 0, 255)
                )

                cv2.putText(
                    frame,
                    status,
                    (15, height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                )

                cv2.imshow(
                    "HandBot - Palm Tracking",
                    frame,
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

    finally:

        try:

            sock.sendto(
                b'{"active": false}',
                (HOST, PORT),
            )

        finally:

            sock.close()
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()