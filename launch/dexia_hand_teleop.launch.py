"""Dexia real arm + webcam hand teleop (arduino_bridge + hand_teleop_node)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    dexia_desc_dir = get_package_share_directory("mon_robot_description")
    bridge_share = get_package_share_directory("moveit_bridge")
    urdf_path = os.path.join(dexia_desc_dir, "urdf", "robot.urdf")
    rviz_config_path = os.path.join(bridge_share, "config", "dexia_moveit.rviz")
    calib_yaml = os.path.join(bridge_share, "config", "dexia_calibration.yaml")

    with open(urdf_path, encoding="utf-8") as f:
        robot_description = {"robot_description": f.read()}

    serial_port = LaunchConfiguration("serial_port")
    baudrate = LaunchConfiguration("baudrate")
    default_speed = LaunchConfiguration("default_speed")
    deadband_deg = LaunchConfiguration("deadband_deg")
    auto_mode = LaunchConfiguration("auto_mode")
    dry_run = LaunchConfiguration("dry_run")
    use_rviz = LaunchConfiguration("use_rviz")
    camera_index = LaunchConfiguration("camera_index")
    startup_arm_home_90 = LaunchConfiguration("startup_arm_home_90")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "serial_port",
                default_value="/dev/ttyACM0",
                description="Arduino serial port for real arm.",
            ),
            DeclareLaunchArgument("baudrate", default_value="9600"),
            DeclareLaunchArgument("default_speed", default_value="35"),
            DeclareLaunchArgument("deadband_deg", default_value="1.0"),
            DeclareLaunchArgument("auto_mode", default_value="true"),
            DeclareLaunchArgument(
                "dry_run",
                default_value="false",
                description="Log serial commands without opening the port.",
            ),
            DeclareLaunchArgument(
                "use_rviz",
                default_value="false",
                description="RViz MoveIt config needs move_group; keep false for hand teleop.",
            ),
            DeclareLaunchArgument("camera_index", default_value="0"),
            DeclareLaunchArgument(
                "startup_arm_home_90",
                default_value="false",
                description="If true, arduino_bridge homes arm at boot (hand_teleop also sends home).",
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="static_transform_publisher",
                output="log",
                arguments=["0", "0", "0", "0", "0", "0", "world", "base_link"],
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[robot_description],
            ),
            Node(
                package="moveit_bridge",
                executable="arduino_bridge_node",
                name="arduino_bridge",
                output="screen",
                parameters=[
                    calib_yaml,
                    {"dry_run": dry_run},
                    {"command_source": "joint_command"},
                    {"serial_port": serial_port},
                    {"baudrate": baudrate},
                    {"default_speed": default_speed},
                    {"deadband_deg": deadband_deg},
                    {"auto_mode": auto_mode},
                    {"startup_arm_home_90": startup_arm_home_90},
                ],
            ),
            Node(
                package="moveit_bridge",
                executable="hand_teleop_node",
                name="hand_teleop",
                output="screen",
                parameters=[
                    {"camera_index": camera_index},
                    {"move_speed": default_speed},
                    {"send_home_on_start": True},
                ],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_config_path],
                parameters=[robot_description],
                condition=IfCondition(use_rviz),
            ),
        ]
    )
