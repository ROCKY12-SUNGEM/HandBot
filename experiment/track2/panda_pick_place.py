import json
import socket
import time

import numpy as np
import pybullet as p
import pybullet_data

from panda_controller import (
    PandaRobot,
    draw_axes,
    HOST,
    PORT,
    TIMEOUT
)


# ==============================
# 1. 제어 파라미터 설정
# ==============================

PHYSICS_HZ = 240
IK_HZ = 60

DT = 1 / PHYSICS_HZ
IK_INTERVAL = 1 / IK_HZ

GAIN = np.array([
    1.2,
    0.8,
    1.2
])

DEAD_ZONE = np.array([
    0.010,
    0.035,
    0.010
])

FILTER_TAU = 0.06

MAX_CARTESIAN_SPEED = 0.45
MAX_JOINT_SPEED = 1.8

GRIPPER_SPEED = 0.2
GRIPPER_FORCE = 20.0

GRIPPER_OPEN = 0.04
GRIPPER_CLOSE = 0.0


# ==============================
# 2. Workspace 설정
# ==============================

WORKSPACE_MIN = np.array([
    0.25,
    -0.40,
    0.26
])

WORKSPACE_MAX = np.array([
    0.70,
    0.40,
    0.75
])


# ==============================
# 3. Pick & Place 환경 설정
# ==============================

TABLE_HEIGHT = 0.25

CUBE_SIZE = 0.04
CUBE_MASS = 0.05

PICK_POSITION = np.array([
    0.37,
    -0.10,
    TABLE_HEIGHT + CUBE_SIZE / 2
])

PLACE_POSITION = np.array([
    0.59,
    -0.10,
    TABLE_HEIGHT + CUBE_SIZE / 2
])

PLACE_TOLERANCE = 0.03

LIFT_THRESHOLD = 0.04

SETTLE_TIME = 0.5


# ==============================
# 4. Dead Zone
# ==============================

def apply_dead_zone(delta):

    return (
        np.sign(delta)
        * np.maximum(
            np.abs(delta) - DEAD_ZONE,
            0.0
        )
    )


# ==============================
# 5. 고속 Panda Controller
# ==============================

class FastPandaRobot(PandaRobot):

    # 기존 PandaRobot 상속
    # 관절 및 그리퍼 속도 제어 재정의

    def command_joints(self, angles):

        for joint, angle in zip(
            self.arm_joints,
            angles
        ):

            p.setJointMotorControl2(
                bodyUniqueId=self.robot,
                jointIndex=joint,
                controlMode=p.POSITION_CONTROL,
                targetPosition=float(angle),
                force=self.arm_force[joint],
                maxVelocity=MAX_JOINT_SPEED,
                positionGain=0.2,
                velocityGain=1.0
            )

    def set_gripper(self, target):

        self.gripper_target = float(
            np.clip(
                target,
                GRIPPER_CLOSE,
                GRIPPER_OPEN
            )
        )

        for joint in self.finger_joints:

            p.setJointMotorControl2(
                bodyUniqueId=self.robot,
                jointIndex=joint,
                controlMode=p.POSITION_CONTROL,
                targetPosition=self.gripper_target,
                force=GRIPPER_FORCE,
                maxVelocity=GRIPPER_SPEED
            )

    def open_gripper(self):

        self.set_gripper(GRIPPER_OPEN)

    def close_gripper(self):

        self.set_gripper(GRIPPER_CLOSE)


# ==============================
# 6. Box 생성 함수
# ==============================

def create_box(
    position,
    half_extents,
    color,
    mass=0,
    collision=True
):

    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
        rgbaColor=color
    )

    collision_shape = -1

    if collision:

        collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents
        )

    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision_shape,
        baseVisualShapeIndex=visual,
        basePosition=position
    )


# ==============================
# 7. Pick & Place 환경
# ==============================

class PickPlaceEnvironment:

    def __init__(self):

        thickness = 0.04

        # ------------------------------
        # 작업대
        # ------------------------------

        self.table = create_box(
            position=[
                0.485,
                0,
                TABLE_HEIGHT - thickness / 2
            ],
            half_extents=[
                0.215,
                0.32,
                thickness / 2
            ],
            color=[0.65, 0.65, 0.68, 1],
            mass=0
        )

        # 작업대 다리
        for x in [0.30, 0.67]:

            for y in [-0.28, 0.28]:

                create_box(
                    position=[
                        x,
                        y,
                        (TABLE_HEIGHT - thickness) / 2
                    ],
                    half_extents=[
                        0.018,
                        0.018,
                        (TABLE_HEIGHT - thickness) / 2
                    ],
                    color=[0.3, 0.3, 0.35, 1],
                    mass=0
                )

        p.changeDynamics(
            self.table,
            -1,
            lateralFriction=0.8
        )

        # ------------------------------
        # 이동 대상 큐브
        # ------------------------------

        self.cube = create_box(
            position=PICK_POSITION.tolist(),
            half_extents=[
                CUBE_SIZE / 2,
                CUBE_SIZE / 2,
                CUBE_SIZE / 2
            ],
            color=[1.0, 0.5, 0.0, 1.0],
            mass=CUBE_MASS
        )

        p.changeDynamics(
            self.cube,
            -1,
            lateralFriction=1.2,
            spinningFriction=0.01,
            rollingFriction=0.001,
            restitution=0.0
        )

        # ------------------------------
        # 목표 영역
        # ------------------------------

        self.goal = create_box(
            position=[
                PLACE_POSITION[0],
                PLACE_POSITION[1],
                TABLE_HEIGHT + 0.001
            ],
            half_extents=[
                0.05,
                0.05,
                0.001
            ],
            color=[0.1, 0.9, 0.2, 0.65],
            mass=0,
            collision=False
        )

        p.addUserDebugText(
            "PICK",
            [
                PICK_POSITION[0],
                PICK_POSITION[1],
                TABLE_HEIGHT + 0.08
            ],
            textColorRGB=[1, 0.4, 0],
            textSize=1.5
        )

        p.addUserDebugText(
            "PLACE",
            [
                PLACE_POSITION[0],
                PLACE_POSITION[1],
                TABLE_HEIGHT + 0.08
            ],
            textColorRGB=[0, 0.7, 0],
            textSize=1.5
        )

        print(
            "Pick & Place environment created"
        )

    # ------------------------------
    # 큐브 위치
    # ------------------------------

    def cube_position(self):

        position, _ = (
            p.getBasePositionAndOrientation(
                self.cube
            )
        )

        return np.asarray(position)

    # ------------------------------
    # 그리퍼 접촉력
    # ------------------------------

    def finger_contact_forces(self, robot):

        forces = []

        for finger in robot.finger_joints:

            contacts = p.getContactPoints(
                bodyA=robot.robot,
                bodyB=self.cube,
                linkIndexA=finger
            )

            force = sum(
                contact[9]
                for contact in contacts
            )

            forces.append(force)

        return np.asarray(forces)

    # ------------------------------
    # 작업대 접촉 확인
    # ------------------------------

    def on_table(self):

        contacts = p.getContactPoints(
            bodyA=self.cube,
            bodyB=self.table
        )

        return any(
            contact[9] > 0.01
            for contact in contacts
        )

    # ------------------------------
    # 큐브 안정 상태
    # ------------------------------

    def cube_is_stable(self):

        linear, angular = (
            p.getBaseVelocity(self.cube)
        )

        return (
            np.linalg.norm(linear) < 0.02
            and np.linalg.norm(angular) < 0.2
        )


# ==============================
# 8. 작업 성공 평가
# ==============================

class TaskEvaluator:

    def __init__(self):

        self.grasped = False
        self.lifted = False
        self.success = False

        self.settle_time = 0.0

        self.start_time = None
        self.finish_time = None

        self.state = "READY"

    def update(
        self,
        environment,
        robot,
        tracking
    ):

        if self.success:
            return

        cube = environment.cube_position()

        forces = (
            environment.finger_contact_forces(
                robot
            )
        )

        # ------------------------------
        # 양쪽 그리퍼 접촉 판정
        # ------------------------------

        bilateral_contact = (
            forces[0] > 0.1
            and forces[1] > 0.1
        )

        closing = (
            robot.gripper_target < 0.02
        )

        grasped_now = (
            bilateral_contact
            and closing
        )

        if self.start_time is None:

            if tracking or grasped_now:

                self.start_time = (
                    time.monotonic()
                )

        # ------------------------------
        # Grasp 판정
        # ------------------------------

        if grasped_now and not self.grasped:

            self.grasped = True

            print("\nGRASP DETECTED")

        # ------------------------------
        # Lift 판정
        # ------------------------------

        height_gain = (
            cube[2] - PICK_POSITION[2]
        )

        if (
            grasped_now
            and height_gain >= LIFT_THRESHOLD
            and not self.lifted
        ):

            self.lifted = True

            print("\nLIFT DETECTED")

        # ------------------------------
        # 목표 위치 오차
        # ------------------------------

        xy_error = np.linalg.norm(
            cube[:2] - PLACE_POSITION[:2]
        )

        near_goal = (
            xy_error <= PLACE_TOLERANCE
        )

        height_ok = (
            abs(
                cube[2] - PLACE_POSITION[2]
            ) < 0.015
        )

        gripper_released = (
            not closing
            and np.all(forces < 0.1)
            and robot.gripper_width() >= 0.06
        )

        # ------------------------------
        # 최종 성공 조건
        # ------------------------------

        placed = (
            self.lifted
            and near_goal
            and height_ok
            and gripper_released
            and environment.on_table()
            and environment.cube_is_stable()
        )

        if placed:

            self.settle_time += DT

        else:

            self.settle_time = 0.0

        if self.settle_time >= SETTLE_TIME:

            self.success = True

            self.state = "SUCCESS"

            self.finish_time = (
                time.monotonic()
            )

            elapsed = (
                self.finish_time
                - self.start_time
            )

            print("\n")
            print("=" * 50)
            print("PICK & PLACE SUCCESS")

            print(
                f"Task time: "
                f"{elapsed:.2f} s"
            )

            print(
                f"Place error: "
                f"{xy_error * 1000:.2f} mm"
            )

            print("=" * 50)

            return

        # ------------------------------
        # 작업 상태 업데이트
        # ------------------------------

        if grasped_now and self.lifted:

            self.state = "TRANSPORTING"

            if near_goal:

                self.state = "AT TARGET"

        elif grasped_now:

            self.state = "GRASPED"

        elif self.lifted:

            self.state = "RELEASED"

        elif tracking:

            self.state = "APPROACHING"

        else:

            self.state = "READY"


# ==============================
# 9. Main
# ==============================

def main():

    # ------------------------------
    # PyBullet 초기화
    # ------------------------------

    client = p.connect(p.GUI)

    if client < 0:

        raise RuntimeError(
            "PyBullet connection failed"
        )

    p.setAdditionalSearchPath(
        pybullet_data.getDataPath()
    )

    p.setGravity(0, 0, -9.81)

    p.setTimeStep(DT)

    p.setRealTimeSimulation(0)

    p.setPhysicsEngineParameter(
        numSolverIterations=100
    )

    p.loadURDF("plane.urdf")

    p.resetDebugVisualizerCamera(
        cameraDistance=1.45,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[
            0.40,
            0,
            0.35
        ]
    )

    draw_axes()

    # ------------------------------
    # Panda 생성
    # ------------------------------

    robot = FastPandaRobot()

    for finger in robot.finger_joints:

        p.changeDynamics(
            robot.robot,
            finger,
            lateralFriction=1.5,
            spinningFriction=0.01,
            restitution=0.0
        )

    environment = PickPlaceEnvironment()

    evaluator = TaskEvaluator()

    # ------------------------------
    # 목표 위치 시각화
    # ------------------------------

    marker_visual = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=0.008,
        rgbaColor=[1, 0, 0, 1]
    )

    marker = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=marker_visual,
        baseCollisionShapeIndex=-1,
        basePosition=robot.position().tolist()
    )

    # 초기 물리 안정화
    for _ in range(120):

        p.stepSimulation()

    target = robot.position().copy()

    # ------------------------------
    # UDP 연결
    # ------------------------------

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM
    )

    sock.bind((HOST, PORT))

    sock.setblocking(False)

    latest = {}

    last_received = -float("inf")

    tracking = False
    tracking_id = None

    palm_ref = None
    robot_ref = None

    previous_gesture = "None"

    previous_time = time.monotonic()

    last_ik_time = -float("inf")

    last_log = 0.0

    debug_text = -1

    # 실제 루프 주파수 측정
    loop_count = 0

    frequency_start = time.monotonic()

    actual_hz = 0.0

    print("\n===== HandBot Pick & Place V2 =====")

    print("Physics target Hz:", PHYSICS_HZ)
    print("IK target Hz:", IK_HZ)

    print("Position Gain:", GAIN)

    print(
        "Max Cartesian Speed:",
        MAX_CARTESIAN_SPEED
    )

    print(
        "Max Joint Speed:",
        MAX_JOINT_SPEED
    )

    print("Workspace Min:", WORKSPACE_MIN)
    print("Workspace Max:", WORKSPACE_MAX)

    print("\nGesture Commands")

    print("Open_Palm   : Tracking")
    print("Closed_Fist : Hold")
    print("Victory     : Gripper Open")
    print("Thumb_Up    : Gripper Close")

    try:

        while p.isConnected():

            # ------------------------------
            # 루프 시간 계산
            # ------------------------------

            now = time.monotonic()

            dt = np.clip(
                now - previous_time,
                0.0,
                0.05
            )

            previous_time = now

            # ------------------------------
            # UDP 메시지 수신
            # ------------------------------

            while True:

                try:

                    data, _ = sock.recvfrom(4096)

                except BlockingIOError:

                    break

                try:

                    message = json.loads(
                        data.decode()
                    )

                    if isinstance(message, dict):

                        latest = message

                        last_received = (
                            time.monotonic()
                        )

                except (
                    ValueError,
                    UnicodeDecodeError
                ):

                    continue

            fresh = (
                time.monotonic() - last_received
                < TIMEOUT
            )

            gesture = (
                latest.get("gesture", "None")
                if fresh
                else "NO_HAND"
            )

            active = (
                fresh
                and gesture == "Open_Palm"
                and latest.get("active", False)
            )

            palm = None

            if active:

                try:

                    palm = np.array([
                        latest["x"],
                        latest["y"],
                        latest["size"]
                    ], dtype=float)

                    if (
                        not np.isfinite(palm).all()
                        or palm[2] < 1e-6
                    ):

                        active = False

                except (
                    KeyError,
                    ValueError,
                    TypeError
                ):

                    active = False

            # ------------------------------
            # XYZ 위치 제어
            # ------------------------------

            if active:

                current_id = latest.get(
                    "tracking_id"
                )

                # 새로운 Tracking 시작
                if (
                    not tracking
                    or current_id != tracking_id
                ):

                    tracking = True

                    tracking_id = current_id

                    palm_ref = palm.copy()

                    robot_ref = robot.position()

                    target = robot_ref.copy()

                    last_ik_time = -float("inf")

                    print(
                        "\nTracking reference set"
                    )

                # 손바닥 상대 이동량
                delta = np.array([

                    # X축
                    palm[0] - palm_ref[0],

                    # Y축
                    1.0 - palm_ref[2] / palm[2],

                    # Z축
                    palm_ref[1] - palm[1]
                ])

                delta = apply_dead_zone(delta)

                desired = (
                    robot_ref + delta * GAIN
                )

                # Workspace 제한
                desired = np.clip(
                    desired,
                    WORKSPACE_MIN,
                    WORKSPACE_MAX
                )

                # ------------------------------
                # EMA 필터
                # ------------------------------

                alpha = (
                    1 - np.exp(
                        -dt / FILTER_TAU
                    )
                )

                filtered = (
                    target
                    + alpha * (
                        desired - target
                    )
                )

                # ------------------------------
                # Cartesian 속도 제한
                # ------------------------------

                step = filtered - target

                distance = np.linalg.norm(step)

                max_step = (
                    MAX_CARTESIAN_SPEED * dt
                )

                if distance > max_step:

                    step *= (
                        max_step / distance
                    )

                target += step

                # ------------------------------
                # IK 연산 주기 제한: 최대 60Hz
                # ------------------------------

                if (
                    now - last_ik_time
                    >= IK_INTERVAL
                ):

                    robot.move(target)

                    last_ik_time = now

            else:

                # Tracking 정지
                if tracking:

                    robot.hold()

                    target = robot.position()

                    tracking = False

                    tracking_id = None

                    palm_ref = None

                    robot_ref = None

                    print("\nTracking STOP")

            # ------------------------------
            # 그리퍼 제어
            # ------------------------------

            if gesture != previous_gesture:

                if gesture == "Victory":

                    robot.open_gripper()

                    print("\nGRIPPER OPEN")

                elif gesture == "Thumb_Up":

                    robot.close_gripper()

                    print("\nGRIPPER CLOSE")

                previous_gesture = gesture

            # ------------------------------
            # 물리 시뮬레이션
            # ------------------------------

            p.stepSimulation()

            actual = robot.position()

            p.resetBasePositionAndOrientation(
                marker,
                target.tolist(),
                [0, 0, 0, 1]
            )

            # ------------------------------
            # 작업 성공 평가
            # ------------------------------

            evaluator.update(
                environment,
                robot,
                tracking
            )

            # ------------------------------
            # 실제 시뮬레이션 Hz 측정
            # ------------------------------

            loop_count += 1

            frequency_elapsed = (
                now - frequency_start
            )

            if frequency_elapsed >= 1.0:

                actual_hz = (
                    loop_count / frequency_elapsed
                )

                loop_count = 0

                frequency_start = now

            # ------------------------------
            # 실시간 상태 출력
            # ------------------------------

            if now - last_log >= 0.2:

                last_log = now

                cube = (
                    environment.cube_position()
                )

                forces = (
                    environment.finger_contact_forces(
                        robot
                    )
                )

                ee_error = (
                    np.linalg.norm(
                        target - actual
                    ) * 1000
                )

                place_error = (
                    np.linalg.norm(
                        cube[:2]
                        - PLACE_POSITION[:2]
                    ) * 1000
                )

                width = (
                    robot.gripper_width()
                    * 1000
                )

                status = (
                    f"{evaluator.state} | "
                    f"Gesture: {gesture} | "
                    f"Grip: {width:.1f}mm | "
                    f"Contact: "
                    f"{forces[0]:.1f}/"
                    f"{forces[1]:.1f}N | "
                    f"EE Error: "
                    f"{ee_error:.1f}mm | "
                    f"Place Error: "
                    f"{place_error:.1f}mm | "
                    f"Physics: {actual_hz:.1f}Hz"
                )

                print(
                    "\r" + status.ljust(180),
                    end="",
                    flush=True
                )

                debug_text = p.addUserDebugText(
                    f"Task: {evaluator.state}\n"
                    f"Gesture: {gesture}\n"
                    f"Grip: {width:.1f} mm\n"
                    f"EE Error: "
                    f"{ee_error:.1f} mm\n"
                    f"Place Error: "
                    f"{place_error:.1f} mm\n"
                    f"Physics: {actual_hz:.1f} Hz",
                    [0.1, 0, 1.0],
                    textColorRGB=[0.1, 0.1, 0.1],
                    textSize=1.2,
                    replaceItemUniqueId=debug_text
                )

            # ------------------------------
            # 시뮬레이션 루프 시간 보정
            # ------------------------------

            loop_elapsed = (
                time.monotonic() - now
            )

            sleep_time = max(
                0.0,
                DT - loop_elapsed
            )

            time.sleep(sleep_time)

    except KeyboardInterrupt:

        print("\nSimulation stopped")

    finally:

        sock.close()

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()