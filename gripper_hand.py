#!/usr/bin/env python3
"""Legacy launcher — hand teleop is integrated in moveit_bridge (ROS 2).

Run the real arm with hand tracking:

  source /opt/ros/humble/setup.bash
  cd ~/Desktop/ws_moveit
  source install/setup.bash
  ros2 launch moveit_bridge dexia_hand_teleop.launch.py serial_port:=/dev/ttyACM0

Preview camera only (no arm):

  ros2 run moveit_bridge hand_teleop_node --ros-args -p send_home_on_start:=false
  # (still needs arduino_bridge for motion, or use --no-serial mode below)

Direct serial (no ROS, same as original script):

  python3 gripper_hand.py --direct-serial [--port /dev/ttyACM0]
"""

from __future__ import annotations

import argparse
import sys


def _run_direct_serial() -> None:
    """Original standalone serial path (bypass arduino_bridge)."""
    import math
    import ssl
    import time
    import urllib.error
    import urllib.request
    from pathlib import Path

    import certifi
    import cv2
    import serial
    import serial.tools.list_ports
    from mediapipe.tasks.python import BaseOptions
    from moveit_bridge.hand_teleop_node import open_camera, rgb_array_to_mp_image
    from mediapipe.tasks.python.vision import (
        HandLandmarker,
        HandLandmarkerOptions,
        RunningMode,
    )

    from moveit_bridge.dexia_servo_mapping import GRIPPER_CLOSE_DEG, GRIPPER_OPEN_DEG, JOINT_TO_SERVO
    from moveit_bridge.hand_teleop_gestures import (
        HOME_ANGLE,
        MODEL_PATH,
        MODEL_URL,
        MOVE_SPEED,
        WINDOW_NAME,
        detect_peace_sign,
        is_five_fingers_up,
        is_punch_fist,
        is_thumbs_up,
        palm_center,
        update_arm_mode,
        update_grip_state,
        update_upper_arm_tilt,
    )
    from moveit_bridge.hand_teleop_gestures import (
        JOINT_BASE,
        JOINT_FOREARM,
        JOINT_LOWER_ARM,
        JOINT_UPPER_ARM,
        hand_roll_radians,
        map_frame_to_angle,
        tilt_direction,
    )
    from moveit_bridge.hand_teleop_gestures import (
        draw_control_zones,
        draw_hand,
        palm_xyz,
        setup_teleop_window,
        show_teleop_frame,
    )
    from moveit_bridge.hand_teleop_node import ensure_hand_model

    BAUD = 9600
    JOINT_GRIPPER = "joint_7_left"

    def list_serial_ports() -> list[str]:
        return [p.device for p in serial.tools.list_ports.comports()]

    def find_arduino_port() -> str | None:
        hints = ("usbmodem", "usbserial", "wchusbserial", "arduino", "acm", "ttyUSB")
        matches = [p for p in list_serial_ports() if any(h in p.lower() for h in hints)]
        if len(matches) == 1:
            return matches[0]
        return matches[0] if matches else None

    def send(ser: serial.Serial, cmd: str) -> None:
        ser.write((cmd.strip() + "\n").encode("utf-8"))
        ser.flush()

    def home_center(ser: serial.Serial) -> None:
        send(ser, "MODE 0")
        time.sleep(0.05)
        for n in range(1, 8):
            send(ser, f"{n} {HOME_ANGLE}")
            time.sleep(0.02)
        send(ser, "MODE 1")
        send(ser, f"SPD {MOVE_SPEED}")

    parser = argparse.ArgumentParser(description="Hand tracking (direct serial)")
    parser.add_argument("--port", help="Arduino serial port")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    port = args.port or find_arduino_port()
    if not port:
        print("No serial port. Use --port /dev/ttyACM0", file=sys.stderr)
        sys.exit(1)
    print(f"Direct serial: {port}")
    ser = serial.Serial(port, BAUD, timeout=0.1)
    time.sleep(2)
    home_center(ser)

    model_path = ensure_hand_model()
    landmarker = HandLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
    )
    cap = cv2.VideoCapture(args.camera)
    setup_teleop_window()
    last_sent: dict[str, int] = {}
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            camera_view = frame.copy()
            draw_control_zones(camera_view)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy()
            mp_image = rgb_array_to_mp_image(rgb)
            result = landmarker.detect_for_video(mp_image, int(frame_idx * 1000 / 30))
            frame_idx += 1
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                draw_hand(camera_view, hand)
                px, py = palm_center(hand)
                base_angle = map_frame_to_angle(px)
                vertical_angle = map_frame_to_angle(py, invert=True)
                roll = hand_roll_radians(hand)
                upper_arm_angle, _ = update_upper_arm_tilt(HOME_ANGLE, roll, frame_idx, -1)
                for joint_name, angle in (
                    (JOINT_BASE, base_angle),
                    (JOINT_UPPER_ARM, upper_arm_angle),
                    (JOINT_LOWER_ARM, vertical_angle),
                ):
                    servo = JOINT_TO_SERVO[joint_name]
                    if last_sent.get(joint_name) != angle:
                        send(ser, f"{servo} {angle}")
                        last_sent[joint_name] = angle
                if is_five_fingers_up(hand):
                    send(ser, f"{JOINT_TO_SERVO[JOINT_GRIPPER]} {GRIPPER_OPEN_DEG:.0f}")
                elif is_punch_fist(hand):
                    send(ser, f"{JOINT_TO_SERVO[JOINT_GRIPPER]} {GRIPPER_CLOSE_DEG:.0f}")
            xyz = (
                palm_xyz(result.hand_landmarks[0])
                if result.hand_landmarks
                else (None, None, None)
            )
            show_teleop_frame(
                camera_view, x=xyz[0], y=xyz[1], z=xyz[2], system_active=True
            )
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        landmarker.close()
        ser.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dexia hand teleop",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Recommended (real arm + camera):
  source /opt/ros/humble/setup.bash
  cd ~/Desktop/ws_moveit && source install/setup.bash
  ros2 launch moveit_bridge dexia_hand_teleop.launch.py serial_port:=/dev/ttyACM0 camera_index:=0

Camera only via this script (no ROS, no arm):
  python3 gripper_hand.py --preview --camera 0

Direct serial + camera (no ROS launch):
  python3 gripper_hand.py --direct-serial --port /dev/ttyACM0 --camera 0
""",
    )
    parser.add_argument(
        "--direct-serial",
        action="store_true",
        help="Bypass ROS; open serial port directly (do not use with arduino_bridge running).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Webcam + hand overlay only (no ROS, no serial).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (often 0 or 2)")
    args, ros_args = parser.parse_known_args()
    if args.direct_serial:
        _run_direct_serial()
        return
    if args.preview:
        _run_preview(args.camera)
        return
    print("Starting ROS hand teleop — use the launch command above for the full stack.")
    import rclpy
    from moveit_bridge.hand_teleop_node import HandTeleopNode

    rclpy.init(args=ros_args)
    node = HandTeleopNode()
    try:
        node.spin_camera_loop()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _run_preview(camera_index: int) -> None:
    """Open camera window without ROS or Arduino."""
    import cv2
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    from moveit_bridge.hand_teleop_gestures import (
        draw_control_zones,
        draw_hand,
        palm_xyz,
        setup_teleop_window,
        show_teleop_frame,
    )
    from moveit_bridge.hand_teleop_node import ensure_hand_model, open_camera, rgb_array_to_mp_image

    model_path = ensure_hand_model()
    landmarker = HandLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
    )
    cap = open_camera(camera_index)
    if not cap.isOpened():
        print(f"Camera {camera_index} not found. Try --camera 1 or --camera 2", file=sys.stderr)
        raise SystemExit(1)
    setup_teleop_window()
    print(f"Preview mode — camera {camera_index}. Press q to quit.")
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            camera_view = frame.copy()
            draw_control_zones(camera_view)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy()
            result = landmarker.detect_for_video(
                rgb_array_to_mp_image(rgb), int(frame_idx * 1000 / 30)
            )
            frame_idx += 1
            if result.hand_landmarks:
                draw_hand(camera_view, result.hand_landmarks[0])
            xyz = (
                palm_xyz(result.hand_landmarks[0])
                if result.hand_landmarks
                else (None, None, None)
            )
            show_teleop_frame(
                camera_view, x=xyz[0], y=xyz[1], z=xyz[2], system_active=True
            )
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
