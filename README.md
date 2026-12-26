# SUNGEM HandBot · 주간 개발

## 다음주 진행 방향

- 데이터셋 부족으로 인한 일반화, 신뢰성 부족 문제로 새로운 데이터셋을 찾아 학습
- 사전 학습 모델에 올려 모델 학습 예정

**주제:** 회전·자기 가림에 강건한 손동작 인식 및 가상 로봇팔 제어

> [!NOTE]
> 손 검출은 가능하지만 회전 시 제스처가 미인식되는 문제(각도에 따른 occlusion)를 발견하고, 기존 MediaPipe 모델을 재학습하지 않고 기하학적 특징과 단계별 Hybrid 분류를 추가했다. 동일 개발 데이터의 정확도는 **70.21% → 98.96% (+28.75%p)**, 45° 이상에서는 **50.32% → 98.27% (+47.95%p)**로 개선되었다. 이 결과를 기반으로 PyBullet 로봇팔 제어에 적용하기 위한 통합 코드 수정까지 진행했다.

### Track 1 · Vision / AI

**완료:** 7종 제스처 오프라인 성능 분석, V1~V3 개선, MLP 학습 및 일부 평가, 실시간 분류/필터 코드.

### Track 2 · Robot Control

**진행 중:** Panda 위치 추적·그리퍼 제어 코드 검토, V3 Distance 연동 코드 수정. 마지막 import 오류 해결안 제시, 재실행 및 통합 검증 대기.

## 1. 프로젝트 목표 및 문제 정의

- 목표: 노트북 카메라로 손동작을 인식하여 실물 장비 없이 PyBullet 내 Franka Panda 로봇팔을 제어하고 Pick & Place 작업을 수행한다.
- 문제: 손을 측면으로 회전시키면 손가락이 서로 겹치는 자기 가림(Self-Occlusion)이 발생하고, 동일한 손동작도 MediaPipe에서 None으로 인식되는 현상이 확인되었다.
- 가설: 손 검출뿐 아니라 검출된 Landmark의 기하학적 특징을 활용하면 기존 분류기의 미인식을 줄일 수 있다.
- 개발 방향: Track 1에서 먼저 인식의 회전 강건성을 개선하고, Track 2에서 분류 결과를 안정적인 제어 명령으로 연결한다.

## 2. Baseline 실험 설계 및 실패 원인

| 항목 | 실험 조건 |
| --- | --- |
| 입력 | 노트북 내장 RGB 카메라, MediaPipe Gesture Recognizer |
| 제스처 | Open_Palm, Closed_Fist, Victory, Thumb_Up, Thumb_Down, Pointing_Up, ILoveYou |
| 회전 | yaw_left 0°, 30°, 45°, 60°, 90° (명목 각도) |
| 데이터 | 참가자 1명, 35개 조건, 조건별 1회, 총 772프레임 |
| 지표 | Accuracy, Detection Rate, 고각도 Accuracy, 실패 유형 및 추론시간 |

| 회전 각도 | Baseline 정확도 |
| --- | ---: |
| 0° | 100.00% |
| 30° | 100.00% |
| 45° | 56.77% |
| 60° | 51.30% |
| 90° | 42.86% |

> **손 검출률 99.87% / 제스처 정확도 70.21% / 평균 MediaPipe 호출 14.57ms.**
>
> 실패 230건 중 226건(98.26%)이 None, 다른 제스처로 오분류 3건, NO_HAND 1건이었다. 핵심 개선 지점은 손을 찾는 것만이 아니라 검출된 손의 제스처를 판정하는 과정이다.

## 3. 개선 알고리즘(Rule-based) — V1에서 V3까지

### V1 · Landmark 기반 규칙 분류

- 21개 Landmark를 바탕으로 손가락 Straightness, 관절 내각, 엄지 방향 등 기하학적 특징 추출.
- MediaPipe의 정상 예측은 유지하고 None일 때만 Rule-based 분류를 추가하는 Hybrid 방식.
- Accuracy 95.98% 달성. 다만 오분류 26건으로 증가해 후속 제어에 잘못된 명령을 전달할 위험이 있었다.

### V2 · 오류 분석 및 FistGuard

- ILoveYou가 60°에서 Closed_Fist로 잘못 분류되는 문제 집중 분석.
- Middle Straightness 임계값 0.88 → 0.92, Pinky 0.83 → 0.80 조정.
- FistGuard로 불확실한 Closed_Fist 판정은 None으로 거부(엄지 Straightness ≥ 0.80, Thumb Dy ≥ 0.020 조건 추가).
- 전체 정확도 96.50%, 오분류 26 → 6건 감소(76.92%).

### V3 · 손 로컬 좌표계 및 추가 기하학적 특징

- 손목을 원점으로 하는 Hand Local Coordinate System 구성: 두 손바닥 방향으로 축을 정의하고 정규화하여 손의 크기 및 회전 영향을 줄이는 표현을 사용.
- 손가락 방향 15개, 관절각 10개, Tip-Base 거리 5개, Tip-Wrist 거리 5개, 손가락 사이 거리 3개로 총 38개 특징 추출.
- V2에도 None인 경우에 추가 특징으로 ILoveYou 복구. 대표 실험 조건: Index_Pinky_Dist ≥ 0.80, Index_Angle_1 ≥ 107.5°, Pinky_Dir_Y ≤ -0.55.

| 60° 데이터 그룹 | 검지–소지 정규화 거리 중앙값 | 검지 PIP 내각 중앙값 |
| --- | ---: | ---: |
| 실제 Closed_Fist | 0.641 | 96.554° |
| ILoveYou 실패(유효) | 1.012 | 118.865° |

같은 회전 조건에서도 손가락 사이 거리 차이가 남아 있어 이를 재분류에 활용했다. 로컬 좌표계가 가려진 관절을 직접 복원하는 것은 아니다.

## 4. 개선 결과 및 모델 선정

| 모델 | 전체 정확도 | 45° 이상 정확도 | 오분류 | None |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 70.21% | 50.32% | 3 | 226 |
| V1 Rule-based | 93.26% | 88.77% | 25 | 26 |
| V1 Hybrid | 95.98% | 93.30% | 26 | 4 |
| V2 All | 96.50% | 94.17% | 6 | 20 |
| V3 Distance | **98.96%** | **98.27%** | 6 | 1 |

- **전체 정확도 개선: +28.75%p** (70.21% → 98.96%)
- **45° 이상 정확도 개선: +47.95%p** (50.32% → 98.27%)
- V3 Distance가 공동 최고 정확도. 전체 정답 764/772.
- 제어용 첫 연동 후보는 단일 특징 기반 V3 Distance. 이전에는 다른 제스처의 조건 성립률이 낮은 Guarded를 보수적 후보로 선정했으므로, 실시간 안정성은 두 후보를 추가 비교해야 한다.

> [!IMPORTANT]
> 전체 수치는 동일 개발 데이터에서 임계값을 조정하고 평가한 결과이며 독립적인 일반화 성능이 아니다.

## 5. MLP 비교 실험

Rule-based 이외에 학습 기반 접근의 가능성을 탐색했다. 4개 모델(2D, 3D, Geometric, Combined)에 대해 Leave-One-Angle-Out 방식으로 5개의 테스트 각도를 구성해 CPU와 MPS에서 각각 20회 학습했다.

| 장치 | 학습 시간(20회) |
| --- | ---: |
| CPU | 29.47초 |
| MPS | 152.87초 |

MPS(Metal Performance Shaders)는 Apple Silicon의 GPU 가속을 활용하는 PyTorch 백엔드다. CUDA는 NVIDIA GPU를 위한 별도의 백엔드다.

이번 작은 MLP 모델의 학습 로그에서는 CPU가 약 5.19배 빠르게 나타났다. GPU 연산 오버헤드의 가능성을 고려하되 원인 자체는 프로파일링하지 않았다.

**MLP-Geometric 평가:** 726/772 = **94.04%**, 45° 이상 94.82%.

적용한 머신러닝 기법:

- Multi-class Classification
- Feature Engineering
- Mini-batch Training
- 교차검증(Leave-One-Angle-Out)

## 6. Track 2 — 손동작 기반 로봇팔 제어

```text
Webcam
  ↓
MediaPipe 21 landmarks
  ↓
Hybrid V3 Distance → Temporal Filter (연속 3프레임)
  ↓
UDP: 제스처 + 손바닥 위치·크기 + tracking_id
  ↓
Panda Controller
  ↓
목표 XYZ → Dead Zone → EMA → Workspace/속도 제한
  ↓
Inverse Kinematics → 관절 위치 및 그리퍼 제어
  ↓
PyBullet Pick & Place
```

| 제스처 | 명령 |
| --- | --- |
| Open_Palm | XYZ 손 위치 추적 |
| Closed_Fist | 위치 유지 |
| Victory | 그리퍼 열기 |
| Thumb_Up | 그리퍼 닫기 |
| None / NO_HAND | 추적 중단 |

- UDP 통신: 127.0.0.1:5055. 0.25초 수신 중단 시 추적 해제.
- XYZ 이동: 손바닥 중심 상대 이동 및 손바닥 크기 변화로 깊이 추정. 단안 카메라 실제 깊이 측정은 아님.
- 제어: IK 목표 60Hz, 물리 시뮬레이션 목표 240Hz, Cartesian 최대 0.45 m/s, EMA 시정수 0.06초(기존 코드 설정이며 실제 측정 결과 아님).
- 기존 Panda Controller와 Pick & Place 환경은 유지하고 분류기 및 import 경로 변경.
- 마지막 로컬 실행에서 `ModuleNotFoundError(HandBot)` 발생. 저장소 상위 검색 경로 추가 방안을 제시했다. 수정 후 재실행 및 제어 통합 확인이 남았다.

## 결론

- Hybrid V3 Distance 성능: **98.96%**
- MLP-Geometric 성능: **94.04%** (772프레임의 소규모 데이터셋)
- 현재 개발 범위: Rule-based 분류 기반 PyBullet 연동까지 진행. 재실행 및 통합 검증은 남아 있다.

## 다음주 진행 방향

- 데이터셋 부족으로 인한 일반화, 신뢰성 부족 문제로 새로운 데이터셋을 찾아 학습
- 사전 학습 모델에 올려 모델 학습 예정
