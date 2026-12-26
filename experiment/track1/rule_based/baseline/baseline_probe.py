
import argparse
import csv
import json
import time
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
from uuid import uuid4

BASE_DIR = Path(__file__).resolve().parent

# 1. 실험 결과 집계
def summarize(root):
    groups = defaultdict(list)

    for path in sorted(root.glob("*/samples.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (
                    row["expected"],
                    row["direction"],
                    int(row["nominal_angle_deg"])
                )
                groups[key].append(row)

    if not groups:
        print("No samples found.")
        return

    print("\n========== Baseline Result ==========")

    for (label, direction, angle), rows in sorted(groups.items()):
        total = len(rows)
        correct = sum(r["predicted"] == label for r in rows)
        detected = sum(r["hand_detected"] == "1" for r in rows)
        latency = mean(float(r["inference_ms"]) for r in rows)
        trials = len({r["trial"] for r in rows})

        print(f"\nGesture        : {label}")
        print(f"Direction      : {direction}")
        print(f"Angle          : {angle} deg")
        print(f"Trials         : {trials}")
        print(f"Samples        : {total}")
        print(f"Accuracy       : {correct / total * 100:.2f}%")
        print(f"Detection Rate : {detected / total * 100:.2f}%")
        print(f"Inference Time : {latency:.2f} ms")
        print(f"Predictions    : {dict(Counter(r['predicted'] for r in rows))}")


# 2. Landmark 좌표 변환
def landmarks_to_list(landmarks):
    return [[p.x, p.y, p.z] for p in landmarks]


# 3. Argument 설정
parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    type=Path,
    default=Path("assets/models/gesture_recognizer.task")
)

parser.add_argument("--gesture", default="Open_Palm")
parser.add_argument("--angle", type=int, default=0)
parser.add_argument("--direction", default="yaw_left")
parser.add_argument("--subject", default="P01")
parser.add_argument("--session", default="S01")
parser.add_argument("--seconds", type=float, default=5)
parser.add_argument("--rate", type=float, default=5)
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--summary", action="store_true")
parser.add_argument(
    "--output",
    type=Path,
    default=BASE_DIR / "data" / "baseline"
)

args = parser.parse_args()

if args.summary:
    summarize(args.output)
    raise SystemExit

if not 0 <= args.angle <= 90:
    parser.error("Angle must be between 0 and 90.")

if args.seconds <= 0 or args.rate <= 0:
    parser.error("Seconds and rate must be positive.")


# 4. MediaPipe 초기화
import cv2
import mediapipe as mp

if not args.model.is_file():
    raise SystemExit(f"Model not found: {args.model}")

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = (
    mp.tasks.vision.GestureRecognizerOptions
)
RunningMode = mp.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options=BaseOptions(
        model_asset_path=str(args.model)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)


# 5. 실험 데이터 저장 설정
trial = uuid4().hex[:12]
save_dir = args.output / trial

records = []

start_time = None
next_sample = 0.0
previous_timestamp = -1

time_origin = time.monotonic()


# 6. 웹캠 초기화
cap = cv2.VideoCapture(args.camera)

if not cap.isOpened():
    cap.release()
    raise SystemExit("Camera Error")


# 7. 제스처 인식 및 데이터 수집
try:
    with GestureRecognizer.create_from_options(
        options
    ) as recognizer:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            now = time.monotonic()

            # BGR -> RGB
            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            # 단조 증가하는 타임스탬프 생성
            timestamp = max(
                previous_timestamp + 1,
                int((now - time_origin) * 1000)
            )

            previous_timestamp = timestamp

            # 추론 시간 측정
            inference_start = time.perf_counter()

            result = recognizer.recognize_for_video(
                mp_image,
                timestamp
            )

            inference_time = (
                time.perf_counter() - inference_start
            ) * 1000

            # 초기값
            predicted = "NO_HAND"
            confidence = None
            detected = bool(result.hand_landmarks)

            image_landmarks = []
            world_landmarks = []
            handedness = ""

            # 손 검출 결과
            if detected:

                predicted = "None"

                image_landmarks = landmarks_to_list(
                    result.hand_landmarks[0]
                )

                if result.hand_world_landmarks:
                    world_landmarks = landmarks_to_list(
                        result.hand_world_landmarks[0]
                    )

                if result.handedness:
                    handedness = (
                        result.handedness[0][0].category_name
                    )

                if result.gestures and result.gestures[0]:

                    gesture = max(
                        result.gestures[0],
                        key=lambda g: g.score
                    )

                    predicted = gesture.category_name
                    confidence = gesture.score

            # 데이터 수집
            if start_time is not None:

                elapsed = now - start_time

                # 지정된 시간만큼 수집 후 종료
                if elapsed >= args.seconds:
                    break

                if elapsed >= next_sample:

                    save_dir.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    image_name = (
                        f"frame_{len(records):04d}.png"
                    )

                    # CNN 비교 실험을 위해 원본 이미지 저장
                    saved = cv2.imwrite(
                        str(save_dir / image_name),
                        frame
                    )

                    if not saved:
                        raise RuntimeError(
                            "Image save failed."
                        )

                    records.append({
                        "subject": args.subject,
                        "session": args.session,
                        "trial": trial,
                        "expected": args.gesture,
                        "direction": args.direction,
                        "nominal_angle_deg": args.angle,
                        "sample": len(records),
                        "elapsed_s": round(elapsed, 4),
                        "hand_detected": int(detected),
                        "predicted": predicted,
                        "score": confidence,
                        "inference_ms": inference_time,
                        "frame_path": image_name,
                        "image_landmarks": json.dumps(
                            image_landmarks
                        ),
                        "world_landmarks": json.dumps(
                            world_landmarks
                        ),
                        "handedness": handedness
                    })

                    next_sample = (
                        elapsed + 1 / args.rate
                    )

            # 화면 출력용 이미지
            display = cv2.flip(frame, 1)
            height, width = display.shape[:2]

            # Landmark 시각화
            if detected:

                for landmark in result.hand_landmarks[0]:

                    x = int((1 - landmark.x) * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        display,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

            # Confidence 문자열
            score_text = (
                f"{confidence:.3f}"
                if confidence is not None
                else "-"
            )

            # 데이터 수집 상태
            status = (
                f"Recording: {len(records)} samples"
                if start_time is not None
                else "Press SPACE to start"
            )

            texts = [
                f"Target: {args.gesture}",
                f"Angle: {args.angle} deg",
                f"Predicted: {predicted}",
                f"Confidence: {score_text}",
                status
            ]

            for i, text in enumerate(texts):

                cv2.putText(
                    display,
                    text,
                    (10, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            cv2.imshow(
                "HandBot Track 1 - Baseline",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            # SPACE: 데이터 수집 시작
            if key == 32 and start_time is None:

                print("Recording started")
                start_time = time.monotonic()

            # Q 또는 ESC: 종료
            if key == ord("q") or key == 27:
                break

finally:

    cap.release()
    cv2.destroyAllWindows()

    # CSV 저장
    if records:

        csv_path = save_dir / "samples.csv"

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=records[0].keys()
            )

            writer.writeheader()
            writer.writerows(records)

        print(f"\nSaved {len(records)} samples")
        print(f"Path: {save_dir}")

        summarize(args.output)
