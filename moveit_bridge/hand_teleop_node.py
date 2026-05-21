#!/usr/bin/env python3
"""Webcam hand tracking -> Dexia real arm via ROS (/joint_command + gripper topic)."""

from __future__ import annotations

import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import certifi
import cv2
import rclpy
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from mediapipe.python._framework_bindings import image as mp_image_module
from mediapipe.python._framework_bindings import image_frame

MP_IMAGE_FORMAT_SRGB = image_frame.ImageFormat.SRGB
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from moveit_bridge.dexia_servo_mapping import (
    GRIPPER_CLOSE_DEG,
    GRIPPER_OPEN_DEG,
    JOINT_ORDER,
    JOINT_TO_SERVO,
    deg_to_joint_rad,
)
from moveit_bridge.hand_teleop_gestures import (
    ANGLE_STEP,
    GRIP_RESEND_EVERY,
    HOME_ANGLE,
    JOINT_BASE,
    JOINT_FOREARM,
    JOINT_LOWER_ARM,
    JOINT_UPPER_ARM,
    MODEL_PATH,
    MODEL_URL,
    MOVE_SPEED,
    PAUSE_COOLDOWN_SEC,
    THUMB_TOGGLE_FRAMES,
    WINDOW_NAME,
    draw_control_zones,
    draw_hand,
    draw_palm_marker,
    setup_teleop_window,
    show_teleop_frame,
    hand_roll_radians,
    is_five_fingers_up,
    is_punch_fist,
    is_thumbs_up,
    map_frame_to_angle,
    palm_center,
    palm_xyz,
    tilt_direction,
    update_arm_mode,
    update_grip_state,
    update_upper_arm_tilt,
)

JOINT_GRIPPER = "joint_7_left"


def rgb_array_to_mp_image(rgb):
    """Build a MediaPipe Image from an RGB uint8 numpy array (H, W, 3)."""
    return mp_image_module.Image(image_format=MP_IMAGE_FORMAT_SRGB, data=rgb)


def open_camera(index: int) -> cv2.VideoCapture:
    """Open webcam; on Linux try V4L2 first."""
    backends = []
    if hasattr(cv2, "CAP_V4L2"):
        backends.append(cv2.CAP_V4L2)
    backends.append(cv2.CAP_ANY)
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def download_hand_model(dest: Path) -> None:
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=120) as response:
        dest.write_bytes(response.read())


def ensure_hand_model() -> Path:
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        return MODEL_PATH
    print("Downloading hand tracking model (one-time)...")
    try:
        download_hand_model(MODEL_PATH)
    except urllib.error.URLError as exc:
        print(
            "\nCould not download the hand model.\n"
            f"Save manually as: {MODEL_PATH}\n"
            f"URL: {MODEL_URL}\n",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    print(f"Saved model to {MODEL_PATH}")
    return MODEL_PATH


class HandTeleopNode(Node):
    """Publishes servo commands on /joint_command for arduino_bridge (real arm)."""

    def __init__(self) -> None:
        super().__init__("hand_teleop")

        self.declare_parameter("camera_index", 0)
        self.declare_parameter("joint_command_topic", "/joint_command")
        self.declare_parameter("gripper_cmd_topic", "/dexia/command/gripper")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("publish_joint_states", True)
        self.declare_parameter("move_speed", MOVE_SPEED)
        self.declare_parameter("send_home_on_start", True)
        self.declare_parameter("model_path", str(MODEL_PATH))

        self._camera = int(self.get_parameter("camera_index").value)
        self._jc_topic = str(self.get_parameter("joint_command_topic").value)
        self._grip_topic = str(self.get_parameter("gripper_cmd_topic").value)
        self._js_topic = str(self.get_parameter("joint_states_topic").value)
        self._publish_js = bool(self.get_parameter("publish_joint_states").value)
        self._move_speed = int(self.get_parameter("move_speed").value)
        model_path = Path(str(self.get_parameter("model_path").value))

        self._cmd_pub = self.create_publisher(String, self._jc_topic, 50)
        self._grip_pub = self.create_publisher(String, self._grip_topic, 10)
        if self._publish_js:
            self._js_pub = self.create_publisher(
                JointState, self._js_topic, qos_profile_sensor_data
            )
        else:
            self._js_pub = None

        self._last_sent: dict[str, int] = {}
        self._last_grip_cmd: str | None = None
        self._servo_deg: dict[str, float] = {j: float(HOME_ANGLE) for j in JOINT_ORDER}
        self._servo_deg[JOINT_GRIPPER] = GRIPPER_OPEN_DEG

        if bool(self.get_parameter("send_home_on_start").value):
            self._send_startup()

        self.get_logger().info(
            f"Hand teleop -> {self._jc_topic} + {self._grip_topic} | "
            f"joint_1=base joint_2=forearm joint_3=lower_arm joint_4=upper_arm "
            f"joint_7=gripper (servos via dexia_servo_mapping)"
        )

        if not model_path.is_file():
            model_path = ensure_hand_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._landmarker_ready = True
        self._cap = open_camera(self._camera)
        if not self._cap.isOpened():
            tried = []
            for alt in (0, 1, 2, 3):
                if alt == self._camera:
                    continue
                cap = open_camera(alt)
                if cap.isOpened():
                    self._cap = cap
                    self.get_logger().warn(
                        f"Camera {self._camera} unavailable; using index {alt} instead."
                    )
                    self._camera = alt
                    break
                cap.release()
                tried.append(alt)
            if not self._cap.isOpened():
                raise RuntimeError(
                    f"Could not open camera index {self._camera}. "
                    f"Tried alternates {tried}. "
                    "Check USB webcam and run: v4l2-ctl --list-devices "
                    "then launch with camera_index:=N"
                )
        self.get_logger().info(f"Camera opened (index {self._camera})")

        setup_teleop_window()
        self.get_logger().info(
            "Gestures: 5 fingers=open | fist=close | thumbs up=pause | "
            "open palm+Y=joint_3 | peace+Y=joint_2 | X=joint_1 | tilt=joint_4 | q=quit"
        )

    def _publish_cmd(self, line: str) -> None:
        self._cmd_pub.publish(String(data=line))

    def _send_startup(self) -> None:
        self._publish_cmd("MODE 0")
        time.sleep(0.05)
        for joint_name in JOINT_ORDER:
            servo = JOINT_TO_SERVO[joint_name]
            deg = GRIPPER_OPEN_DEG if joint_name == JOINT_GRIPPER else HOME_ANGLE
            self._publish_cmd(f"{servo} {deg:.1f}")
            self._servo_deg[joint_name] = deg
            time.sleep(0.02)
        self._publish_cmd("MODE 1")
        self._publish_cmd(f"SPD {self._move_speed}")

    def _send_servo_if_changed(self, joint_name: str, angle_deg: int) -> None:
        prev = self._last_sent.get(joint_name)
        if prev is not None and abs(angle_deg - prev) < ANGLE_STEP:
            return
        servo = JOINT_TO_SERVO[joint_name]
        self._publish_cmd(f"{servo} {angle_deg}")
        self._last_sent[joint_name] = angle_deg
        self._servo_deg[joint_name] = float(angle_deg)

    def _send_gripper(self, is_open: bool, frame_idx: int) -> None:
        cmd = "open" if is_open else "close"
        changed = self._last_grip_cmd != cmd
        resend = frame_idx % GRIP_RESEND_EVERY == 0 and self._last_grip_cmd is not None
        if changed or resend:
            self._grip_pub.publish(String(data=cmd))
            self._last_grip_cmd = cmd
            self._servo_deg[JOINT_GRIPPER] = GRIPPER_OPEN_DEG if is_open else GRIPPER_CLOSE_DEG
            if changed:
                servo = JOINT_TO_SERVO[JOINT_GRIPPER]
                deg = self._servo_deg[JOINT_GRIPPER]
                self._publish_cmd(f"{servo} {deg:.1f}")

    def _publish_joint_states(self) -> None:
        if self._js_pub is None:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_ORDER) + ["joint_7_right"]
        msg.position = []
        for jn in JOINT_ORDER:
            msg.position.append(deg_to_joint_rad(self._servo_deg[jn], jn))
        grip_m = deg_to_joint_rad(self._servo_deg[JOINT_GRIPPER], JOINT_GRIPPER)
        msg.position.append(grip_m)
        self._js_pub.publish(msg)

    def spin_camera_loop(self) -> None:
        tracking_active = True
        hand_was_absent = False
        thumb_streak = 0
        last_resume_time = 0.0
        pause_msg = ""
        grip_is_open = True
        grip_open_streak = 0
        grip_close_streak = 0
        grip_label = ""
        arm_mode = "lower_arm"
        peace_streak = 0
        open_streak = 0
        peace_dbg = ""
        upper_arm_angle = HOME_ANGLE
        upper_tilt_last_step = -1
        tilt_dir = 0
        frame_idx = 0

        try:
            while rclpy.ok():
                ok, frame = self._cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                camera_view = frame.copy()
                draw_control_zones(camera_view)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy()
                mp_image = rgb_array_to_mp_image(rgb)
                result = self._landmarker.detect_for_video(
                    mp_image, int(frame_idx * 1000 / 30)
                )
                frame_idx += 1

                has_hand = bool(result.hand_landmarks)
                hand = result.hand_landmarks[0] if has_hand else None
                thumbs = is_thumbs_up(hand) if has_hand else False

                coord_x = coord_y = coord_z = None
                base_angle = lower_angle = forearm_angle = HOME_ANGLE
                upper_angle = upper_arm_angle
                arm_label = arm_mode
                if has_hand:
                    draw_hand(camera_view, hand)
                    coord_x, coord_y, coord_z = palm_xyz(hand)
                    draw_palm_marker(camera_view, coord_x, coord_y)

                pause_locked = (
                    tracking_active
                    and last_resume_time > 0
                    and (time.time() - last_resume_time) < PAUSE_COOLDOWN_SEC
                )
                if tracking_active:
                    if has_hand and thumbs:
                        if pause_locked:
                            thumb_streak = 0
                            left = PAUSE_COOLDOWN_SEC - (time.time() - last_resume_time)
                            pause_msg = f"Pause locked ({left:.0f}s)"
                        else:
                            thumb_streak += 1
                            if thumb_streak >= THUMB_TOGGLE_FRAMES:
                                tracking_active = False
                                thumb_streak = 0
                                hand_was_absent = False
                                pause_msg = "Move hand out of frame, then thumbs up"
                    else:
                        thumb_streak = 0
                else:
                    if not has_hand:
                        hand_was_absent = True
                        thumb_streak = 0
                        pause_msg = "Thumbs up to resume tracking"
                    elif thumbs and hand_was_absent:
                        thumb_streak += 1
                        if thumb_streak >= THUMB_TOGGLE_FRAMES:
                            tracking_active = True
                            thumb_streak = 0
                            hand_was_absent = False
                            last_resume_time = time.time()
                            pause_msg = ""
                        else:
                            pause_msg = "Hold thumbs up..."
                    else:
                        thumb_streak = 0
                        pause_msg = (
                            "Move hand out of frame first"
                            if has_hand
                            else "Thumbs up to resume tracking"
                        )

                if tracking_active and has_hand:
                    base_angle = map_frame_to_angle(coord_x)
                    vertical_angle = map_frame_to_angle(coord_y, invert=True)
                    roll = hand_roll_radians(hand)
                    tilt_dir = tilt_direction(roll)
                    upper_arm_angle, upper_tilt_last_step = update_upper_arm_tilt(
                        upper_arm_angle, roll, frame_idx, upper_tilt_last_step
                    )
                    upper_angle = upper_arm_angle
                    arm_mode, peace_streak, open_streak, peace_dbg = update_arm_mode(
                        hand, arm_mode, peace_streak, open_streak
                    )
                    lower_angle = int(self._servo_deg.get(JOINT_LOWER_ARM, HOME_ANGLE))
                    forearm_angle = int(self._servo_deg.get(JOINT_FOREARM, HOME_ANGLE))
                    if arm_mode == "forearm":
                        forearm_angle = vertical_angle
                        arm_label = f"{JOINT_FOREARM} (peace)"
                    elif arm_mode == "lower_arm":
                        lower_angle = vertical_angle
                        arm_label = f"{JOINT_LOWER_ARM} (open hand)"

                    grip_is_open, grip_open_streak, grip_close_streak, grip_label = (
                        update_grip_state(
                            hand, grip_is_open, grip_open_streak, grip_close_streak
                        )
                    )
                    self._send_gripper(grip_is_open, frame_idx)
                    self._send_servo_if_changed(JOINT_BASE, base_angle)
                    self._send_servo_if_changed(JOINT_UPPER_ARM, upper_angle)
                    if arm_mode == "forearm":
                        self._send_servo_if_changed(JOINT_FOREARM, forearm_angle)
                    elif arm_mode == "lower_arm":
                        self._send_servo_if_changed(JOINT_LOWER_ARM, lower_angle)

                self._publish_joint_states()

                show_teleop_frame(
                    camera_view,
                    x=coord_x if has_hand else None,
                    y=coord_y if has_hand else None,
                    z=coord_z if has_hand else None,
                    system_active=tracking_active,
                )
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                rclpy.spin_once(self, timeout_sec=0)
        finally:
            self._cap.release()
            self._landmarker.close()
            cv2.destroyAllWindows()

    def destroy_node(self) -> None:
        if hasattr(self, "_cap") and self._cap is not None:
            self._cap.release()
        if getattr(self, "_landmarker_ready", False) and hasattr(self, "_landmarker"):
            try:
                self._landmarker.close()
            except ValueError:
                pass
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HandTeleopNode()
    try:
        node.spin_camera_loop()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
