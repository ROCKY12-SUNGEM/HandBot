import argparse
import json
import socket
import time

import numpy as np
import pybullet as p
import pybullet_data

from position_controller import (
    HOST,
    PORT,
    TIMEOUT,
    apply_dead_zone,
    draw_axes,
)


# ==========================================
# 1. Robot settings
# ==========================================

ROBOT_URDF = "kuka_iiwa/model.urdf"

END_EFFECTOR_INDEX = 6

JOINT_COUNT = 7

TIME_STEP = 1.0 / 240.0

MAX_SPEED = 0.25

MAX_JOINT_VELOCITY = 1.2

MOTOR_FORCE = 150.0

FILTER_TAU = 0.10


# ==========================================
# 2. Workspace and position gain
# ==========================================

GAIN = np.array([
    0.8,    # X
    0.5,    # Y
    0.8,    # Z
])

MIN_POSITION = np.array([
    0.25,
    -0.35,
    0.25,
])

MAX_POSITION = np.array([
    0.65,
    0.35,
    0.80,
])

HOME_POSITION = np.array([
    0.45,
    0.0,
    0.55,
])

REST_POSE = [
    0.0,
    0.6,
    0.0,
    -1.4,
    0.0,
    0.9,
    0.0,
]


# ==========================================
# 3. Robot arm class
# ==========================================

class RobotArm:

    def __init__(self):

        self.robot = p.loadURDF(
            ROBOT_URDF,
            basePosition=[0, 0, 0],
            useFixedBase=True,
        )

        self.joints = list(
            range(p.getNumJoints(self.robot))
        )

        if len(self.joints) != JOINT_COUNT:
            raise RuntimeError(
                "Unexpected robot joint count."
            )

        # Get joint limits from URDF
        self.lower_limits = []
        self.upper_limits = []

        for joint in self.joints:

            info = p.getJointInfo(
                self.robot,
                joint,
            )

            self.lower_limits.append(info[8])

            self.upper_limits.append(info[9])

        self.joint_ranges = [
            upper - lower
            for lower, upper in zip(
                self.lower_limits,
                self.upper_limits,
            )
        ]

        # Set initial rest pose
        for joint, angle in zip(
            self.joints,
            REST_POSE,
        ):

            p.resetJointState(
                self.robot,
                joint,
                angle,
            )

        # Initialize robot at home position
        for _ in range(4):

            home_angles = self.inverse_kinematics(
                HOME_POSITION
            )

            for joint, angle in zip(
                self.joints,
                home_angles,
            ):

                p.resetJointState(
                    self.robot,
                    joint,
                    angle,
                )

        self.hold()

        actual = self.get_position()

        print("Robot joint count:", len(self.joints))

        print(
            "Initial EE position:",
            np.round(actual, 3),
        )

        print(
            "Initial position error:",
            np.linalg.norm(HOME_POSITION - actual),
        )

    # ======================================
    # Get joint angles
    # ======================================

    def get_joint_angles(self):

        states = p.getJointStates(
            self.robot,
            self.joints,
        )

        return [
            state[0]
            for state in states
        ]

    # ======================================
    # Inverse Kinematics
    # ======================================

    def inverse_kinematics(self, target):

        angles = p.calculateInverseKinematics(

            self.robot,

            END_EFFECTOR_INDEX,

            targetPosition=target.tolist(),

            lowerLimits=self.lower_limits,

            upperLimits=self.upper_limits,

            jointRanges=self.joint_ranges,

            restPoses=self.get_joint_angles(),

            maxNumIterations=100,

            residualThreshold=0.001,
        )

        angles = np.asarray(
            angles[:JOINT_COUNT],
            dtype=float,
        )

        return np.clip(
            angles,
            self.lower_limits,
            self.upper_limits,
        )

    # ======================================
    # Joint motor control
    # ======================================

    def set_joint_angles(self, angles):

        for joint, angle in zip(
            self.joints,
            angles,
        ):

            p.setJointMotorControl2(

                bodyUniqueId=self.robot,

                jointIndex=joint,

                controlMode=p.POSITION_CONTROL,

                targetPosition=float(angle),

                force=MOTOR_FORCE,

                maxVelocity=MAX_JOINT_VELOCITY,

                positionGain=0.2,

                velocityGain=1.0,
            )

    # ======================================
    # Move End-Effector
    # ======================================

    def move(self, target):

        angles = self.inverse_kinematics(target)

        if np.isfinite(angles).all():

            self.set_joint_angles(angles)

    # ======================================
    # Get actual End-Effector position
    # ======================================

    def get_position(self):

        state = p.getLinkState(

            self.robot,

            END_EFFECTOR_INDEX,

            computeForwardKinematics=True,
        )

        return np.array(
            state[4],
            dtype=float,
        )

    # ======================================
    # Hold current joint positions
    # ======================================

    def hold(self):

        self.set_joint_angles(
            self.get_joint_angles()
        )


# ==========================================
# 4. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gain",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    if args.gain <= 0:
        raise ValueError("Gain must be positive.")

    # ======================================
    # UDP receiver
    # ======================================

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM,
    )

    sock.bind((HOST, PORT))
    sock.setblocking(False)

    client = -1

    try:

        # ==================================
        # PyBullet initialization
        # ==================================

        client = p.connect(p.GUI)

        if client < 0:
            raise RuntimeError(
                "PyBullet GUI failed."
            )

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath()
        )

        p.setGravity(0, 0, -9.81)

        p.setTimeStep(TIME_STEP)

        p.setRealTimeSimulation(0)

        p.configureDebugVisualizer(
            p.COV_ENABLE_GUI,
            0,
        )

        p.loadURDF("plane.urdf")

        p.resetDebugVisualizerCamera(
            cameraDistance=1.8,
            cameraYaw=45,
            cameraPitch=-25,
            cameraTargetPosition=[0.3, 0, 0.5],
        )

        draw_axes()

        # ==================================
        # Initialize robot arm
        # ==================================

        robot = RobotArm()

        position = robot.get_position()

        filtered_target = position.copy()

        # ==================================
        # Target position marker
        # ==================================

        target_visual = p.createVisualShape(

            shapeType=p.GEOM_SPHERE,

            radius=0.025,

            rgbaColor=[1, 0, 0, 0.8],
        )

        target_marker = p.createMultiBody(

            baseMass=0,

            baseCollisionShapeIndex=-1,

            baseVisualShapeIndex=target_visual,

            basePosition=position.tolist(),
        )

        # ==================================
        # Tracking state
        # ==================================

        tracking = False

        palm_reference = None
        robot_reference = None

        current_tracking_id = None

        packet = {"active": False}

        last_packet_time = None

        previous_time = time.monotonic()

        previous_print = previous_time

        text_id = -1
        line_id = -1

        print("\n===== HandBot Robot Arm =====")

        print(f"Listening: {HOST}:{PORT}")

        print("Open_Palm : Tracking")

        print("Other     : Hold")

        # ==================================
        # Simulation loop
        # ==================================

        while p.isConnected():

            now = time.monotonic()

            dt = min(
                now - previous_time,
                0.05,
            )

            previous_time = now

            # ==================================
            # Receive UDP packets
            # ==================================

            for _ in range(100):

                try:

                    data, address = sock.recvfrom(
                        4096
                    )

                except BlockingIOError:

                    break

                try:

                    received = json.loads(
                        data.decode("utf-8")
                    )

                    if isinstance(received, dict):

                        packet = received

                        last_packet_time = (
                            time.monotonic()
                        )

                    else:

                        packet = {"active": False}

                except (
                    ValueError,
                    UnicodeDecodeError,
                ):

                    packet = {"active": False}

            # ==================================
            # Communication timeout
            # ==================================

            timeout = (

                last_packet_time is None

                or time.monotonic()
                - last_packet_time
                > TIMEOUT
            )

            active = (

                packet.get("active") is True

                and not timeout

                and packet.get("gesture")
                == "Open_Palm"
            )

            # ==================================
            # Parse palm position
            # ==================================

            palm = None

            if active:

                try:

                    palm = np.array([

                        packet["x"],

                        packet["y"],

                        packet["size"],

                    ], dtype=float)

                    if (
                        not np.isfinite(palm).all()

                        or palm[2] < 1e-6

                        or not packet.get("tracking_id")
                    ):

                        active = False

                except (
                    KeyError,
                    ValueError,
                    TypeError,
                ):

                    active = False

            actual_position = robot.get_position()

            # ==================================
            # Active position tracking
            # ==================================

            if active:

                tracking_id = packet.get(
                    "tracking_id"
                )

                # Reference initialization
                if (
                    not tracking

                    or tracking_id
                    != current_tracking_id
                ):

                    palm_reference = palm.copy()

                    robot_reference = (
                        actual_position.copy()
                    )

                    filtered_target = (
                        actual_position.copy()
                    )

                    current_tracking_id = (
                        tracking_id
                    )

                    tracking = True

                    print(
                        "\nTracking reference set"
                    )

                # ==============================
                # X: Horizontal movement
                # ==============================

                dx = (
                    palm[0]
                    - palm_reference[0]
                )

                # ==============================
                # Y: Relative depth
                # ==============================

                dy = (
                    1.0
                    - palm_reference[2] / palm[2]
                )

                # ==============================
                # Z: Vertical movement
                # ==============================

                dz = (
                    palm_reference[1]
                    - palm[1]
                )

                delta = np.array([
                    dx,
                    dy,
                    dz,
                ])

                delta = apply_dead_zone(delta)

                # Cartesian target
                target = (

                    robot_reference

                    + delta * GAIN * args.gain
                )

                # Workspace limits
                target = np.clip(

                    target,

                    MIN_POSITION,

                    MAX_POSITION,
                )

                # ==============================
                # EMA filtering
                # ==============================

                alpha = (
                    1.0
                    - np.exp(-dt / FILTER_TAU)
                )

                step = alpha * (
                    target - filtered_target
                )

                # Cartesian speed limit
                step_norm = np.linalg.norm(step)

                max_step = MAX_SPEED * dt

                if step_norm > max_step:

                    step *= (
                        max_step / step_norm
                    )

                filtered_target += step

                # ==============================
                # Inverse Kinematics
                # ==============================

                robot.move(filtered_target)

            # ==================================
            # Stop and hold
            # ==================================

            else:

                if tracking:

                    robot.hold()

                    print("\nTracking STOP")

                tracking = False

                current_tracking_id = None

                palm_reference = None
                robot_reference = None

                filtered_target = (
                    actual_position.copy()
                )

            # ==================================
            # Simulation
            # ==================================

            p.stepSimulation()

            actual_position = robot.get_position()

            # ==================================
            # Update target marker
            # ==================================

            p.resetBasePositionAndOrientation(
                target_marker,
                filtered_target.tolist(),
                [0, 0, 0, 1],
            )

            # Position tracking error
            error = np.linalg.norm(
                filtered_target
                - actual_position
            )

            # ==================================
            # Visualization
            # ==================================

            if now - previous_print >= 0.1:

                previous_print = now

                status = (
                    "TRACKING"
                    if tracking
                    else "HOLD"
                )

                message = (
                    f"{status} | "
                    f"Error: {error * 1000:.1f} mm"
                )

                text_id = p.addUserDebugText(

                    message,

                    (
                        actual_position
                        + [0, 0, 0.12]
                    ).tolist(),

                    textColorRGB=[
                        0, 0.5, 0
                    ] if tracking else [
                        1, 0, 0
                    ],

                    textSize=1.3,

                    replaceItemUniqueId=text_id,
                )

                line_id = p.addUserDebugLine(

                    actual_position.tolist(),

                    filtered_target.tolist(),

                    lineColorRGB=[1, 0, 0],

                    lineWidth=2,

                    replaceItemUniqueId=line_id,
                )

                print(

                    f"\r{status:8s} | "

                    f"Target: "

                    f"{filtered_target[0]:.3f}, "

                    f"{filtered_target[1]:.3f}, "

                    f"{filtered_target[2]:.3f} | "

                    f"Actual: "

                    f"{actual_position[0]:.3f}, "

                    f"{actual_position[1]:.3f}, "

                    f"{actual_position[2]:.3f} | "

                    f"Error: {error * 1000:.1f} mm",

                    end="",

                    flush=True,
                )

            time.sleep(TIME_STEP)

    except KeyboardInterrupt:

        pass

    finally:

        sock.close()

        if client >= 0 and p.isConnected():

            p.disconnect()

        print("\nRobot controller terminated.")


if __name__ == "__main__":
    main()