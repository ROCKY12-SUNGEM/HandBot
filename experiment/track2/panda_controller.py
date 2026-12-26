import json
import socket
import time

import numpy as np
import pybullet as p
import pybullet_data


# ==============================
# 1. 기본 설정
# ==============================

HOST = "127.0.0.1"
PORT = 5055
TIMEOUT = 0.25

DT = 1 / 240

HOME = np.array([
    0.45,
    0.0,
    0.50
])

WORKSPACE_MIN = np.array([
    0.28, -0.30, 0.22
])

WORKSPACE_MAX = np.array([
    0.65, 0.30, 0.70
])

GAIN = np.array([
    1.2, 0.8, 1.2
])

DEAD_ZONE = np.array([
    0.010, 0.035, 0.010
])

FILTER_TAU = 0.06

MAX_CARTESIAN_SPEED = 0.45
MAX_JOINT_SPEED = 1.8

GRIPPER_OPEN = 0.04
GRIPPER_CLOSE = 0.0
GRIPPER_FORCE = 20.0


# ==============================
# 2. Dead Zone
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
# 3. XYZ 축 시각화
# ==============================

def draw_axes():

    origin = [0, 0, 0]

    axes = [
        ([0.8, 0, 0], [1, 0, 0], "X"),
        ([0, 0.8, 0], [0, 1, 0], "Y"),
        ([0, 0, 0.8], [0, 0, 1], "Z"),
    ]

    for endpoint, color, label in axes:

        p.addUserDebugLine(
            origin,
            endpoint,
            color,
            lineWidth=3
        )

        p.addUserDebugText(
            label,
            endpoint,
            color,
            textSize=1.5
        )


# ==============================
# 4. Franka Panda 클래스
# ==============================

class PandaRobot:

    def __init__(self):

        self.robot = p.loadURDF(
            "franka_panda/panda.urdf",
            basePosition=[0, 0, 0],
            useFixedBase=True
        )

        joint_count = p.getNumJoints(
            self.robot
        )

        # Joint 이름으로 인덱스 검색
        joint_info = {
            i: p.getJointInfo(self.robot, i)
            for i in range(joint_count)
        }

        names = {
            info[1].decode(): i
            for i, info in joint_info.items()
        }

        links = {
            info[12].decode(): i
            for i, info in joint_info.items()
        }

        self.arm_joints = [
            names[f"panda_joint{i}"]
            for i in range(1, 8)
        ]

        self.finger_joints = [
            names["panda_finger_joint1"],
            names["panda_finger_joint2"]
        ]

        self.ee_link = links["panda_grasptarget"]

        # IK 결과 순서와 Joint 인덱스 매핑
        self.movable_joints = sorted(
            [
                i for i, info in joint_info.items()
                if info[2] != p.JOINT_FIXED
            ],
            key=lambda i: joint_info[i][3]
        )

        self.ik_index = {
            joint: i
            for i, joint in enumerate(
                self.movable_joints
            )
        }

        self.lower = [
            joint_info[j][8]
            for j in self.movable_joints
        ]

        self.upper = [
            joint_info[j][9]
            for j in self.movable_joints
        ]

        self.ranges = [
            upper - lower
            for lower, upper in zip(
                self.lower,
                self.upper
            )
        ]

        self.arm_force = {
            j: joint_info[j][10]
            for j in self.arm_joints
        }

        # 그리퍼가 아래를 바라보도록 고정
        self.orientation = p.getQuaternionFromEuler(
            [np.pi, 0, 0]
        )

        self.gripper_target = GRIPPER_OPEN

        initial_angles = [
            0.0,
            -0.5,
            0.0,
            -2.4,
            0.0,
            2.0,
            0.8
        ]

        for joint, angle in zip(
            self.arm_joints,
            initial_angles
        ):

            p.resetJointState(
                self.robot,
                joint,
                angle
            )

        for joint in self.finger_joints:

            p.resetJointState(
                self.robot,
                joint,
                GRIPPER_OPEN
            )

        # 시작 위치 IK 초기화
        # resetJointState는 초기화에서만 사용
        for _ in range(8):

            angles = self.solve_ik(HOME)

            for joint, angle in zip(
                self.arm_joints,
                angles
            ):

                p.resetJointState(
                    self.robot,
                    joint,
                    float(angle)
                )

        self.hold()
        self.set_gripper(GRIPPER_OPEN)

        print("Robot loaded: Franka Panda")
        print("URDF joint count:", joint_count)
        print("Arm joints:", self.arm_joints)
        print("Finger joints:", self.finger_joints)
        print("End-effector link:", self.ee_link)

    # ------------------------------
    # 현재 관절 각도
    # ------------------------------

    def joint_positions(self):

        return np.array([
            p.getJointState(self.robot, j)[0]
            for j in self.arm_joints
        ])

    # ------------------------------
    # 현재 End-Effector 위치
    # ------------------------------

    def position(self):

        state = p.getLinkState(
            self.robot,
            self.ee_link,
            computeForwardKinematics=True
        )

        return np.asarray(state[4])

    # ------------------------------
    # Inverse Kinematics
    # ------------------------------

    def solve_ik(self, target):

        rest = [
            p.getJointState(self.robot, j)[0]
            for j in self.movable_joints
        ]

        solution = p.calculateInverseKinematics(
            bodyUniqueId=self.robot,
            endEffectorLinkIndex=self.ee_link,
            targetPosition=target.tolist(),
            targetOrientation=self.orientation,
            lowerLimits=self.lower,
            upperLimits=self.upper,
            jointRanges=self.ranges,
            restPoses=rest,
            maxNumIterations=100,
            residualThreshold=0.001
        )

        angles = []

        for joint in self.arm_joints:

            index = self.ik_index[joint]

            angle = np.clip(
                solution[index],
                self.lower[index],
                self.upper[index]
            )

            angles.append(angle)

        return np.asarray(angles)

    # ------------------------------
    # 관절 위치 제어
    # ------------------------------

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

    def move(self, target):

        angles = self.solve_ik(target)

        self.command_joints(angles)

    def hold(self):

        self.command_joints(
            self.joint_positions()
        )

    # ------------------------------
    # 그리퍼 위치 제어
    # ------------------------------

    def set_gripper(self, target):

        self.gripper_target = float(
            np.clip(target, 0.0, 0.04)
        )

        for joint in self.finger_joints:

            p.setJointMotorControl2(
                bodyUniqueId=self.robot,
                jointIndex=joint,
                controlMode=p.POSITION_CONTROL,
                targetPosition=self.gripper_target,
                force=GRIPPER_FORCE,
                maxVelocity=0.2
            )

    def open_gripper(self):

        self.set_gripper(GRIPPER_OPEN)

    def close_gripper(self):

        self.set_gripper(GRIPPER_CLOSE)

    def gripper_width(self):

        return sum(
            p.getJointState(self.robot, j)[0]
            for j in self.finger_joints
        )

    def gripper_state(self):

        if self.gripper_target > 0.02:
            return "OPEN COMMAND"

        return "CLOSE COMMAND"


# ==============================
# 5. Main
# ==============================

def main():

    # PyBullet 초기화

    client = p.connect(p.GUI)

    if client < 0:
        raise RuntimeError("PyBullet connection failed")

    p.setAdditionalSearchPath(
        pybullet_data.getDataPath()
    )

    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)
    p.setRealTimeSimulation(0)

    p.loadURDF("plane.urdf")

    p.resetDebugVisualizerCamera(
    cameraDistance=1.6,
    cameraYaw=45,
    cameraPitch=-25,
    cameraTargetPosition=[0.35, 0, 0.4]
    )

    draw_axes()

    robot = PandaRobot()

    # 목표 위치 표시용 구
    visual = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=0.012,
        rgbaColor=[1, 0, 0, 0.8]
    )

    marker = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=visual,
        baseCollisionShapeIndex=-1,
        basePosition=robot.position().tolist()
    )

    # 초기 상태 안정화
    for _ in range(120):
        p.stepSimulation()

    target = robot.position().copy()

    print("Initial EE:", target)

    print(
        "Initial error:",
        np.linalg.norm(HOME - target) * 1000,
        "mm"
    )

    # ------------------------------
    # UDP 설정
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
    last_log = 0.0

    debug_text = -1

    print("\n===== HandBot Franka Panda =====")
    print(f"Listening: {HOST}:{PORT}")
    print("Open_Palm   : Tracking")
    print("Closed_Fist : Hold")
    print("Victory     : Gripper Open")
    print("Thumb_Up    : Gripper Close")

    try:

        while p.isConnected():

            now = time.monotonic()

            dt = np.clip(
                now - previous_time,
                0.0,
                0.05
            )

            previous_time = now

            # ------------------------------
            # 최신 UDP 메시지 수신
            # ------------------------------

            while True:

                try:

                    data, address = sock.recvfrom(4096)

                except BlockingIOError:
                    break

                try:

                    message = json.loads(
                        data.decode()
                    )

                    if isinstance(message, dict):

                        latest = message
                        last_received = time.monotonic()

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
            # XYZ 위치 추종
            # ------------------------------

            if active:

                current_id = latest.get(
                    "tracking_id"
                )

                # Open_Palm 시작 시 기준점 설정
                if (
                    not tracking
                    or current_id != tracking_id
                ):

                    tracking = True
                    tracking_id = current_id

                    palm_ref = palm.copy()

                    robot_ref = robot.position()

                    target = robot_ref.copy()

                    print("\nTracking reference set")

                # 손바닥 상대 변위
                delta = np.array([

                    # X: 좌우
                    palm[0] - palm_ref[0],

                    # Y: 앞뒤
                    1.0 - palm_ref[2] / palm[2],

                    # Z: 상하
                    palm_ref[1] - palm[1]
                ])

                delta = apply_dead_zone(delta)

                desired = robot_ref + delta * GAIN

                # Workspace 제한
                desired = np.clip(
                    desired,
                    WORKSPACE_MIN,
                    WORKSPACE_MAX
                )

                # EMA 필터
                alpha = 1 - np.exp(
                    -dt / FILTER_TAU
                )

                filtered = (
                    target
                    + alpha * (desired - target)
                )

                # Cartesian 속도 제한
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

                robot.move(target)

            else:

                if tracking:

                    print("\nTracking STOP")

                    robot.hold()

                    target = robot.position()

                    tracking = False
                    tracking_id = None

                    palm_ref = None
                    robot_ref = None

            # ------------------------------
            # 그리퍼 제어
            # ------------------------------

            # 제스처 변경 시 한 번만 명령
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

            error = (
                np.linalg.norm(target - actual)
                * 1000
            )

            p.resetBasePositionAndOrientation(
                marker,
                target.tolist(),
                [0, 0, 0, 1]
            )

            # ------------------------------
            # 상태 출력
            # ------------------------------

            if now - last_log > 0.2:

                last_log = now

                mode = (
                    "TRACKING"
                    if tracking
                    else "HOLD"
                )

                width_mm = (
                    robot.gripper_width() * 1000
                )

                status = (
                    f"{mode} | "
                    f"Gesture: {gesture} | "
                    f"Gripper: {robot.gripper_state()} | "
                    f"Width: {width_mm:.1f} mm | "
                    f"Error: {error:.1f} mm"
                )

                print(
                    "\r" + status.ljust(120),
                    end="",
                    flush=True
                )

                debug_text = p.addUserDebugText(
                    f"{mode} | {gesture}\n"
                    f"Gripper: {width_mm:.1f} mm\n"
                    f"Error: {error:.1f} mm",
                    [0.1, 0, 1.1],
                    textColorRGB=[0.1, 0.1, 0.1],
                    textSize=1.3,
                    replaceItemUniqueId=debug_text
                )

            time.sleep(DT)

    except KeyboardInterrupt:

        print("\nSimulation stopped")

    finally:

        sock.close()

        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()