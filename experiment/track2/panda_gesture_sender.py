import argparse
import json
import socket
import sys
import time
import uuid
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


# ==============================
# 1. 기본 설정
# ==============================

BASE_DIR = Path(__file__).resolve().parent
TRACK1_DIR = BASE_DIR.parent / "track1"
PROJECT_DIR = BASE_DIR.parents[1]

sys.path.insert(0, str(PROJECT_DIR.parent))

sys.path.insert(0, str(TRACK1_DIR / "common"))
sys.path.insert(0, str(TRACK1_DIR / "realtime"))

from gesture_pipeline import predict_gesture
from temporal_filter import TemporalFilter

HOST = "127.0.0.1"
PORT = 5055

MODEL_PATH = (
    PROJECT_DIR
    / "assets"
    / "models"
    / "gesture_recognizer.task"
)

PALM_IDS = [0, 5, 9, 13, 17]

PALM_PAIRS = [
    (0, 5),
    (0, 9),
    (0, 13),
    (0, 17),
    (5, 17),
]

COMMANDS = {
    "Open_Palm": "TRACKING",
    "Closed_Fist": "HOLD",
    "Victory": "GRIPPER OPEN",
    "Thumb_Up": "GRIPPER CLOSE",
}


# ==============================
# 2. Landmark 변환
# ==============================

def landmarks_to_numpy(landmarks):

    return np.asarray(
        [[p.x, p.y, p.z] for p in landmarks],
        dtype=float
    )


# ==============================
# 3. 손바닥 위치 및 크기 계산
# ==============================

def extract_palm(points, width, height):

    center = points[PALM_IDS, :2].mean(axis=0)

    pixels = points[:, :2] * np.array(
        [width, height]
    )

    distances = [
        np.linalg.norm(pixels[a] - pixels[b])
        for a, b in PALM_PAIRS
    ]

    size = np.median(distances) / height

    values = np.array([
        center[0],
        center[1],
        size
    ])

    if not np.isfinite(values).all():
        return None

    if size < 1e-6:
        return None

    return values


# ==============================
# 4. Landmark 시각화
# ==============================

def draw_landmarks(frame, points):

    h, w = frame.shape[:2]

    for x, y, _ in points:

        cv2.circle(
            frame,
            (int(x * w), int(y * h)),
            4,
            (0, 255, 0),
            -1
        )


# ==============================
# 5. Main
# ==============================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    parser.add_argument(
        "--mirror",
        action="store_true"
    )

    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM
    )

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        sock.close()
        raise RuntimeError("Camera open failed")

    temporal_filter = TemporalFilter(
        confirm_frames=3
    )

    tracking_id = None
    last_timestamp = -1

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1
    )

    print("===== Panda Gesture Sender =====")
    print(f"Sending to {HOST}:{PORT}")
    print("Open_Palm  : Tracking")
    print("Closed_Fist: Hold")
    print("Victory    : Gripper Open")
    print("Thumb_Up   : Gripper Close")

    try:

        with mp.tasks.vision.GestureRecognizer.create_from_options(
            options
        ) as recognizer:

            while True:

                start = time.perf_counter()

                success, frame = cap.read()

                if not success:
                    break

                if args.mirror:
                    frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = max(
                    last_timestamp + 1,
                    time.monotonic_ns() // 1_000_000
                )

                last_timestamp = timestamp

                result = recognizer.recognize_for_video(
                    mp_image,
                    timestamp
                )

                raw_gesture = "NO_HAND"
                stage = "NO_HAND"
                baseline = "NO_HAND"
                palm = None

                # ------------------------------
                # Track 1 Hybrid V3
                # ------------------------------

                if (
                    result.hand_landmarks
                    and result.hand_world_landmarks
                ):

                    p2 = landmarks_to_numpy(
                        result.hand_landmarks[0]
                    )

                    p3 = landmarks_to_numpy(
                        result.hand_world_landmarks[0]
                    )

                    baseline = "None"
                    score = 0.0

                    if result.gestures and result.gestures[0]:

                        category = result.gestures[0][0]

                        baseline = category.category_name
                        score = category.score

                    prediction = predict_gesture(
                        baseline,
                        p3,
                        p2,
                        score,
                        True
                    )

                    raw_gesture = prediction.final
                    stage = prediction.stage

                    palm = extract_palm(
                        p2,
                        w,
                        h
                    )

                    draw_landmarks(frame, p2)

                # ------------------------------
                # Temporal Filter
                # ------------------------------

                stable_gesture = temporal_filter.update(
                    raw_gesture
                )

                # 기존 제스처의 잔류 명령 방지
                if stable_gesture != raw_gesture:
                    stable_gesture = "None"

                if raw_gesture == "NO_HAND":
                    stable_gesture = "NO_HAND"

                active = (
                    stable_gesture == "Open_Palm"
                    and palm is not None
                )

                # ------------------------------
                # Tracking 기준점 세션 관리
                # ------------------------------

                if active:

                    if tracking_id is None:

                        tracking_id = uuid.uuid4().hex

                else:
                    tracking_id = None

                # ------------------------------
                # UDP 메시지 생성
                # ------------------------------

                message = {
                    "gesture": stable_gesture,
                    "active": active,
                    "tracking_id": tracking_id
                }

                if palm is not None:

                    message.update({
                        "x": float(palm[0]),
                        "y": float(palm[1]),
                        "size": float(palm[2])
                    })

                sock.sendto(
                    json.dumps(message).encode(),
                    (HOST, PORT)
                )

                # ------------------------------
                # 화면 출력
                # ------------------------------

                command = COMMANDS.get(
                    stable_gesture,
                    "HOLD"
                )

                fps = 1 / max(
                    time.perf_counter() - start,
                    1e-6
                )

                lines = [
                    f"Baseline: {baseline}",
                    f"V3 Distance: {raw_gesture}",
                    f"Stage: {stage}",
                    f"Stable: {stable_gesture}",
                    f"Command: {command}",
                    f"FPS: {fps:.1f}",
                ]

                for i, line in enumerate(lines):

                    cv2.putText(
                        frame,
                        line,
                        (15, 30 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                cv2.imshow(
                    "HandBot Panda Gesture",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (27, ord("q")):
                    break

    finally:

        # 종료 시 위치 추종 중단
        sock.sendto(
            json.dumps({
                "gesture": "NO_HAND",
                "active": False
            }).encode(),
            (HOST, PORT)
        )

        sock.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
