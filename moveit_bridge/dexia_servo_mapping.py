"""Shared Dexia URDF joint -> PCA9685 servo index + degree mapping.

Angle policy for arm joints (joint_1..joint_6):
- Interface / MoveIt sends radians where 0 rad is neutral.
- Servo neutral is 90 deg.
- Conversion is explicit: servo_deg = 90 + interface_deg.
  (after clamping interface angle to [-90 deg, +90 deg])
"""

from __future__ import annotations

import math
from typing import Dict


ARM_HALF_RANGE_RAD = math.pi / 2.0


def arm_joint_limits_tuple() -> tuple[float, float]:
    h = ARM_HALF_RANGE_RAD
    return (-h, h)


_lo, _hi = arm_joint_limits_tuple()


def _limits_for_joint(joint_name: str) -> tuple[float, float]:
    if joint_name == "joint_7_left":
        return (0.0, 0.02)
    return (-ARM_HALF_RANGE_RAD, ARM_HALF_RANGE_RAD)


JOINT_ORDER: tuple[str, ...] = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "joint_7_left",
)

# URDF joint → index **1..7** envoyé en série vers bras.ino (PAS le canal PCA brut).
# Le firmware fait : servoIndex = premier_entier - 1 → pwm sur servoChannels[index].
# « 0 » est **invalide** (servoIndex -1). joint_6 → 2 = 2e servo firmware (PCA 1).
JOINT_TO_SERVO: Dict[str, int] = {
    "joint_1": 7,
    "joint_2": 6,
    "joint_3": 5,
    "joint_4": 4,
    "joint_5": 3,
    "joint_6": 2,
    "joint_7_left": 1,
}

JOINT_LIMITS: Dict[str, tuple[float, float]] = {
    "joint_1": (_lo, _hi),
    "joint_2": (_lo, _hi),
    "joint_3": (_lo, _hi),
    "joint_4": (_lo, _hi),
    "joint_5": (_lo, _hi),
    "joint_6": (_lo, _hi),
    "joint_7_left": (0.0, 0.02),
}

JOINT_INVERT: Dict[str, bool] = {
    "joint_1": False,
    # Keep real-arm direction aligned with simulation:
    # positive joint command should move in the same sense on hardware.
    "joint_2": False,
    "joint_3": False,
    "joint_4": False,
    "joint_5": True,
    "joint_6": True,
    "joint_7_left": False,
}

# URDF joint_7 : 0 m = ouvert, 0.02 m = fermé (dexia.srdf).
# Servo physique (bras.ino, servo 1) : ~10° ouvert, ~170° fermé.
GRIPPER_OPEN_DEG = 10.0
GRIPPER_CLOSE_DEG = 170.0

DEFAULT_JOINT_DEG_OFFSET: Dict[str, float] = {j: 0.0 for j in JOINT_ORDER}

# Recul coude (joint_3 > 0 en sim) : servo miroir en plus du primaire (comme joint_2).
JOINT_3_RECEDE_RAD_THRESHOLD = 0.04


def deg_to_joint_rad(
    deg: float,
    joint_name: str,
    *,
    deg_offsets: Dict[str, float] | None = None,
    deg_scales: Dict[str, float] | None = None,
) -> float:
    """Inverse of joint_to_deg (servo degrees -> URDF radians / gripper meters)."""
    off = (deg_offsets or DEFAULT_JOINT_DEG_OFFSET).get(joint_name, 0.0)
    sc = 1.0
    if deg_scales is not None:
        sc = float(deg_scales.get(joint_name, 1.0))
        sc = max(0.2, min(3.0, sc))

    lo, hi = _limits_for_joint(joint_name)
    d = max(0.0, min(180.0, float(deg))) - off

    if joint_name == "joint_7_left":
        span = hi - lo
        grip_span = GRIPPER_CLOSE_DEG - GRIPPER_OPEN_DEG
        ratio = (d - GRIPPER_OPEN_DEG) / grip_span if grip_span > 0.0 else 0.0
        ratio = max(0.0, min(1.0, ratio))
        return lo + ratio * span

    if JOINT_INVERT.get(joint_name, False):
        d = 180.0 - d
    interface_deg = (d - 90.0) / sc if sc > 1e-9 else 0.0
    rad = math.radians(interface_deg)
    return max(lo, min(hi, rad))


def joint_to_deg(
    value: float,
    joint_name: str,
    *,
    deg_offsets: Dict[str, float] | None = None,
    deg_scales: Dict[str, float] | None = None,
) -> float:
    lo, hi = _limits_for_joint(joint_name)
    off = (deg_offsets or DEFAULT_JOINT_DEG_OFFSET).get(joint_name, 0.0)
    sc = 1.0
    if deg_scales is not None:
        sc = float(deg_scales.get(joint_name, 1.0))
        sc = max(0.2, min(3.0, sc))
    if hi <= lo:
        return max(0.0, min(180.0, 90.0 + off))

    clamped = max(lo, min(hi, float(value)))
    if joint_name == "joint_7_left":
        span = hi - lo
        ratio = (clamped - lo) / span if span > 0.0 else 0.0
        deg = GRIPPER_OPEN_DEG + ratio * (GRIPPER_CLOSE_DEG - GRIPPER_OPEN_DEG) + off
        return max(0.0, min(180.0, round(deg, 1)))

    deg = 90.0 + math.degrees(clamped) * sc + off
    if JOINT_INVERT.get(joint_name, False):
        deg = 180.0 - deg
    return max(0.0, min(180.0, round(deg, 1)))


def joint3_hardware_servo_targets(
    value_rad: float,
    *,
    mirror_servo_index: int = -1,
    mirror_invert: bool = False,
    mirror_deg_offset: float = 0.0,
    deg_offsets: Dict[str, float] | None = None,
    deg_scales: Dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    """Map joint_3 radians to one or two serial servo commands (Dexia real arm).

    Simulation uses URDF angles directly. On hardware, elbow extension (joint_3 < 0)
    maps to the primary servo (command 5). Elbow recede (joint_3 > 0) needs the
    paired mirror servo — same idea as joint_2.
    """
    primary_servo = JOINT_TO_SERVO["joint_3"]
    lo, hi = _limits_for_joint("joint_3")
    clamped = max(lo, min(hi, float(value_rad)))
    off = (deg_offsets or DEFAULT_JOINT_DEG_OFFSET).get("joint_3", 0.0)
    sc = 1.0
    if deg_scales is not None:
        sc = float(deg_scales.get("joint_3", 1.0))
        sc = max(0.2, min(3.0, sc))

    if clamped <= JOINT_3_RECEDE_RAD_THRESHOLD:
        deg = joint_to_deg(clamped, "joint_3", deg_offsets=deg_offsets, deg_scales=deg_scales)
        return [(primary_servo, deg)]

    iface_deg = math.degrees(clamped) * sc
    primary = max(0.0, min(180.0, 90.0 - iface_deg + off))
    cmds: list[tuple[int, float]] = [(primary_servo, round(primary, 1))]
    if mirror_servo_index > 0:
        mirror = 180.0 - primary
        if mirror_invert:
            mirror = 180.0 - mirror
        mirror = max(0.0, min(180.0, mirror + mirror_deg_offset))
        cmds.append((mirror_servo_index, round(mirror, 1)))
    return cmds


def arm_joints6_to_servo_commands(
    joints6: list[float],
    joint_names: tuple[str, ...] | None = None,
    *,
    deg_offsets: Dict[str, float] | None = None,
    deg_scales: Dict[str, float] | None = None,
    joint_2_mirror_servo: int = -1,
    joint_2_mirror_invert: bool = False,
    joint_2_mirror_deg_offset: float = 0.0,
    joint_3_mirror_servo: int = -1,
    joint_3_mirror_invert: bool = False,
    joint_3_mirror_deg_offset: float = 0.0,
) -> list[tuple[int, float]]:
    """Convertit 6 angles URDF (rad) en commandes série (servo_index, deg) avec miroirs j2/j3."""
    names = joint_names or tuple(f"joint_{i}" for i in range(1, 7))
    cmds: list[tuple[int, float]] = []
    used_servos: set[int] = set()
    for name, rad in zip(names, joints6):
        if name not in JOINT_TO_SERVO:
            continue
        if name == "joint_3":
            for servo_idx, deg in joint3_hardware_servo_targets(
                float(rad),
                mirror_servo_index=joint_3_mirror_servo,
                mirror_invert=joint_3_mirror_invert,
                mirror_deg_offset=joint_3_mirror_deg_offset,
                deg_offsets=deg_offsets,
                deg_scales=deg_scales,
            ):
                cmds.append((servo_idx, deg))
                used_servos.add(servo_idx)
            continue
        primary = JOINT_TO_SERVO[name]
        if primary in used_servos:
            continue
        deg = joint_to_deg(float(rad), name, deg_offsets=deg_offsets, deg_scales=deg_scales)
        cmds.append((primary, deg))
        used_servos.add(primary)
        if name == "joint_2" and joint_2_mirror_servo > 0:
            d2 = 180.0 - deg if joint_2_mirror_invert else deg
            d2 = max(0.0, min(180.0, d2 + joint_2_mirror_deg_offset))
            if joint_2_mirror_servo not in used_servos:
                cmds.append((joint_2_mirror_servo, round(d2, 1)))
                used_servos.add(joint_2_mirror_servo)
    return cmds
