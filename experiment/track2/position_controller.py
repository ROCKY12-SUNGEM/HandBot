import argparse
import json
import socket
import time

import numpy as np
import pybullet as p
import pybullet_data


# ==========================================
# 1. Settings
# ==========================================

HOST = "127.0.0.1"
PORT = 5055

TIMEOUT = 0.25

# Position gain
GAIN_X = 1.5
GAIN_Y = 0.7
GAIN_Z = 1.2

# Dead zone
DEAD_ZONE = np.array([
    0.015,
    0.05,
    0.015,
])

# EMA time constant
FILTER_TAU = 0.10

# Maximum movement speed
MAX_SPEED = 0.5

# Workspace
MIN_POSITION = np.array([
    -0.8,
    -0.8,
    0.1,
])

MAX_POSITION = np.array([
    0.8,
    0.8,
    1.2,
])

START_POSITION = np.array([
    0.0,
    0.0,
    0.5,
])


# ==========================================
# 2. Draw coordinate axes
# ==========================================

def draw_axes():

    origin = [0, 0, 0.01]

    axes = [
        ([1, 0, 0.01], [1, 0, 0], "X"),
        ([0, 1, 0.01], [0, 1, 0], "Y"),
        ([0, 0, 1], [0, 0, 1], "Z"),
    ]

    for end, color, label in axes:

        p.addUserDebugLine(
            origin,
            end,
            lineColorRGB=color,
            lineWidth=4,
        )

        p.addUserDebugText(
            label,
            end,
            textColorRGB=color,
            textSize=2,
        )


# ==========================================
# 3. Dead zone
# ==========================================

def apply_dead_zone(delta):

    return (
        np.sign(delta)
        * np.maximum(
            np.abs(delta) - DEAD_ZONE,
            0.0,
        )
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
            raise RuntimeError("PyBullet GUI failed.")

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath()
        )

        p.setGravity(0, 0, -9.81)

        p.setTimeStep(1.0 / 240.0)

        p.setRealTimeSimulation(0)

        p.configureDebugVisualizer(
            p.COV_ENABLE_GUI,
            0,
        )

        p.loadURDF("plane.urdf")

        p.resetDebugVisualizerCamera(
            cameraDistance=2.5,
            cameraYaw=45,
            cameraPitch=-35,
            cameraTargetPosition=[0, 0, 0.5],
        )

        draw_axes()

        # ==================================
        # Create cube
        # ==================================

        visual = p.createVisualShape(

            shapeType=p.GEOM_BOX,

            halfExtents=[
                0.05,
                0.05,
                0.05,
            ],

            rgbaColor=[
                1.0,
                0.65,
                0.0,
                1.0,
            ],
        )

        cube = p.createMultiBody(

            baseMass=0,

            baseCollisionShapeIndex=-1,

            baseVisualShapeIndex=visual,

            basePosition=START_POSITION.tolist(),
        )

        position = START_POSITION.copy()

        target = position.copy()

        orientation = [0, 0, 0, 1]

        palm_reference = None

        robot_reference = None

        current_tracking_id = None

        tracking = False

        last_packet_time = None

        packet = {"active": False}

        previous_time = time.monotonic()

        previous_print = previous_time

        text_id = -1

        print("===== HandBot XYZ Tracking =====")
        print(f"Listening: {HOST}:{PORT}")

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
            # Receive UDP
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
                packet.get("active", False) is True
                and not timeout
            )

            # ==================================
            # Parse palm measurement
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

            # ==================================
            # Tracking control
            # ==================================

            if active:

                tracking_id = packet.get(
                    "tracking_id"
                )

                # Initialize reference position
                if (
                    not tracking
                    or tracking_id != current_tracking_id
                ):

                    palm_reference = palm.copy()

                    robot_reference = position.copy()

                    current_tracking_id = (
                        tracking_id
                    )

                    tracking = True

                    print("\nTracking reference set")

                # ==============================
                # X-axis: horizontal movement
                # ==============================

                dx = (
                    palm[0]
                    - palm_reference[0]
                )

                # ==============================
                # Z-axis: vertical movement
                # ==============================

                dz = (
                    palm_reference[1]
                    - palm[1]
                )

                # ==============================
                # Y-axis: relative depth
                # ==============================

                dy = (
                    1.0
                    - palm_reference[2] / palm[2]
                )

                delta = np.array([
                    dx,
                    dy,
                    dz,
                ])

                # Remove small movements
                delta = apply_dead_zone(delta)

                gains = np.array([
                    GAIN_X,
                    GAIN_Y,
                    GAIN_Z,
                ]) * args.gain

                # Target position
                target = (
                    robot_reference
                    + delta * gains
                )

                # Workspace limit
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

                step = (
                    alpha * (target - position)
                )

                # Speed limit
                step_norm = np.linalg.norm(step)

                max_step = MAX_SPEED * dt

                if step_norm > max_step:

                    step *= (
                        max_step / step_norm
                    )

                position = position + step

            else:

                if tracking:
                    print("\nTracking STOP")

                tracking = False

                current_tracking_id = None

                palm_reference = None

                robot_reference = None

                # Hold current position
                target = position.copy()

            # ==================================
            # Update cube
            # ==================================

            p.resetBasePositionAndOrientation(
                cube,
                position.tolist(),
                orientation,
            )

            # ==================================
            # Display tracking state
            # ==================================

            if now - previous_print >= 0.15:

                previous_print = now

                status = (
                    "TRACKING"
                    if tracking
                    else "STOP"
                )

                message = (
                    f"{status} | "
                    f"X:{position[0]:.2f} "
                    f"Y:{position[1]:.2f} "
                    f"Z:{position[2]:.2f}"
                )

                text_id = p.addUserDebugText(

                    message,

                    (
                        position + [0, 0, 0.12]
                    ).tolist(),

                    textColorRGB=(
                        [0, 0.6, 0]
                        if tracking
                        else [1, 0, 0]
                    ),

                    textSize=1.2,

                    replaceItemUniqueId=text_id,
                )

                print(
                    f"\r{message}",
                    end="",
                    flush=True,
                )

            p.stepSimulation()

            time.sleep(1.0 / 240.0)

    except KeyboardInterrupt:

        pass

    finally:

        sock.close()

        if client >= 0 and p.isConnected():

            p.disconnect()

        print("\nController terminated.")


if __name__ == "__main__":
    main()