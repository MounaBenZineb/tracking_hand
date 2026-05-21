from setuptools import setup

package_name = "moveit_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (
            f"share/{package_name}/launch",
            [
                "launch/moveit_bridge.launch.py",
                "launch/dexia_moveit_stack.launch.py",
                "launch/dexia_real_pickplace.launch.py",
                "launch/dexia_real_headless.launch.py",
                "launch/dexia_pick_place_vision.launch.py",
                "launch/dexia_hand_teleop.launch.py",
            ],
        ),
        (
            f"share/{package_name}/config",
            [
                "config/dexia.srdf",
                "config/kinematics.yaml",
                "config/ompl_planning.yaml",
                "config/joint_limits.yaml",
                "config/fake_controllers.yaml",
                "config/dexia_real_controllers.yaml",
                "config/dexia_calibration.yaml",
                "config/pick_place_config.yaml",
                "config/dexia_moveit.rviz",
            ],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="bessma",
    maintainer_email="bessma@local",
    description="Bridge between DeXia interface and MoveIt/ros2_control controllers.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "moveit_bridge_node = moveit_bridge.moveit_bridge_node:main",
            "arduino_bridge_node = moveit_bridge.arduino_bridge_node:main",
            "dexia_trajectory_bridge_node = moveit_bridge.dexia_trajectory_bridge_node:main",
            "dexia_command_joint_states_node = moveit_bridge.dexia_command_joint_states_node:main",
            "joint_calibration_node = moveit_bridge.joint_calibration_node:main",
            "pick_place_orchestrator_node = moveit_bridge.pick_place_orchestrator:main",
            "hand_teleop_node = moveit_bridge.hand_teleop_node:main",
        ],
    },
)
