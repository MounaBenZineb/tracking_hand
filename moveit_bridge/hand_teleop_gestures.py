"""Hand gesture detection and palm-to-angle mapping (MediaPipe landmarks)."""

from __future__ import annotations

import math
from pathlib import Path
import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections

# URDF joint names (see dexia_servo_mapping.JOINT_TO_SERVO for servo indices)
JOINT_BASE = "joint_1"
JOINT_FOREARM = "joint_2"
JOINT_LOWER_ARM = "joint_3"
JOINT_UPPER_ARM = "joint_4"

HOME_ANGLE = 90
MOVE_SPEED = 85

FINGERS = (
    (8, 6, 5),
    (12, 10, 9),
    (16, 14, 13),
    (20, 18, 17),
    (4, 3, 2),
)
CURL_RATIO = 0.92
EXTEND_RATIO = 1.05
PEACE_GAP_MIN = 0.10
PEACE_FRAMES = 2
GRIP_OPEN_FRAMES = 1
GRIP_CLOSE_FRAMES = 2
GRIP_RESEND_EVERY = 15
THUMB_TOGGLE_FRAMES = 3
PAUSE_COOLDOWN_SEC = 3.0
FINGER_TIPS = (8, 12, 16, 20, 4)
PALM_ID = 9

DEADZONE = 0.12
ANGLE_MIN = 10
ANGLE_MAX = 170
ANGLE_STEP = 2
ROLL_DEADZONE = math.pi / 6
TILT_STEP_DEG = 7
TILT_STEP_INTERVAL = 5

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
SCRIPT_DIR = Path(__file__).resolve().parent.parent.parent.parent
MODEL_PATH = SCRIPT_DIR / "hand_landmarker.task"
WINDOW_NAME = "Dexia — Hand Teleop (q)"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
SIDEBAR_WIDTH = 260

# Thème bleu marine Dexia (BGR)
_COLOR_BG = (58, 34, 12)
_COLOR_SIDEBAR_TOP = (88, 52, 22)
_COLOR_SIDEBAR_BOT = (72, 42, 16)
_COLOR_VIDEO_PAD = (42, 26, 10)
_COLOR_ACCENT = (235, 195, 110)
_COLOR_ACCENT_DIM = (160, 120, 65)
_COLOR_TITLE = (255, 252, 248)
_COLOR_CARD = (78, 48, 22)
_COLOR_CARD_BORDER = (130, 95, 50)
_COLOR_LABEL = (185, 175, 160)
_COLOR_VALUE = (255, 255, 255)
_COLOR_ACTIVE = (120, 220, 90)
_COLOR_ACTIVE_BG = (70, 130, 45)
_COLOR_INACTIVE = (130, 130, 210)
_COLOR_INACTIVE_BG = (85, 55, 95)
_COLOR_DEAD_FILL = (200, 150, 80)
_COLOR_DEAD_RING = (255, 220, 150)
_COLOR_DEAD_RING_OUT = (120, 85, 45)
_COLOR_HAND_GLOW = (180, 130, 70)
_COLOR_HAND_LINE = (255, 225, 160)
_COLOR_HAND_JOINT = (255, 255, 255)
_COLOR_HAND_DOT = (255, 240, 180)


def setup_teleop_window() -> None:
    """Create a large resizable preview window for hand teleop."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)


def _blend(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(c1[i] * (1.0 - t) + c2[i] * t) for i in range(3))


def _fill_rounded_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    radius: int,
) -> None:
    r = max(4, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, lineType=cv2.LINE_AA)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, lineType=cv2.LINE_AA)


def _stroke_rounded_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    radius: int = 14,
) -> None:
    r = max(4, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def _apply_soft_vignette(img: np.ndarray, strength: float = 0.35) -> np.ndarray:
    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return img
    yg = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    xg = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    dist = np.sqrt(((xg - 127.5) / 127.5) ** 2 + ((yg - 127.5) / 127.5) ** 2)
    mask = np.clip(1.0 - strength * (dist - 0.35) / 0.85, 0.55, 1.0)
    out = img.astype(np.float32) * mask[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _fit_letterbox(image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Scale image into target size preserving aspect ratio (dark letterbox)."""
    h, w = image.shape[:2]
    if w < 1 or h < 1:
        out = np.full((target_h, target_w, 3), _COLOR_VIDEO_PAD, dtype=np.uint8)
        return out
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((target_h, target_w, 3), _COLOR_VIDEO_PAD, dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    patch = _apply_soft_vignette(resized, strength=0.28)
    out[y0 : y0 + nh, x0 : x0 + nw] = patch
    _stroke_rounded_rect(out, x0 + 2, y0 + 2, x0 + nw - 2, y0 + nh - 2, _COLOR_ACCENT_DIM, 1, 10)
    return out


def draw_hand(frame, landmarks) -> None:
    """Squelette main lumineux (sans texte)."""
    h, w = frame.shape[:2]
    pts: list[tuple[int, int]] = []
    for lm in landmarks:
        pts.append((int(lm.x * w), int(lm.y * h)))
    for conn in HandLandmarksConnections.HAND_CONNECTIONS:
        if conn.start < len(pts) and conn.end < len(pts):
            a, b = pts[conn.start], pts[conn.end]
            cv2.line(frame, a, b, _COLOR_HAND_GLOW, 4, cv2.LINE_AA)
            cv2.line(frame, a, b, _COLOR_HAND_LINE, 2, cv2.LINE_AA)
    for px, py in pts:
        cv2.circle(frame, (px, py), 6, _COLOR_HAND_GLOW, 1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (px, py), 3, _COLOR_HAND_JOINT, -1, lineType=cv2.LINE_AA)


def draw_palm_marker(frame, px: float, py: float) -> None:
    """Cible paume — double anneau."""
    h, w = frame.shape[:2]
    cx, cy = int(px * w), int(py * h)
    cv2.circle(frame, (cx, cy), 14, _COLOR_DEAD_RING_OUT, 1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 10, _COLOR_HAND_DOT, 2, lineType=cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 4, _COLOR_HAND_JOINT, -1, lineType=cv2.LINE_AA)


def _fmt_coord(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.3f}"


def compose_teleop_display(
    camera_bgr: np.ndarray,
    *,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    system_active: bool = True,
) -> np.ndarray:
    """Caméra à gauche ; panneau bleu marine : Dexia, statut, x/y/z."""
    video_w = WINDOW_WIDTH - SIDEBAR_WIDTH
    canvas = np.full((WINDOW_HEIGHT, WINDOW_WIDTH, 3), _COLOR_BG, dtype=np.uint8)
    canvas[0:WINDOW_HEIGHT, 0:video_w] = _fit_letterbox(camera_bgr, video_w, WINDOW_HEIGHT)

    # Panneau latéral — dégradé bleu marine
    for y in range(WINDOW_HEIGHT):
        t = y / max(1, WINDOW_HEIGHT - 1)
        canvas[y, video_w:] = _blend(_COLOR_SIDEBAR_TOP, _COLOR_SIDEBAR_BOT, t)
    cv2.line(canvas, (video_w, 0), (video_w, WINDOW_HEIGHT), _COLOR_ACCENT, 2, cv2.LINE_AA)

    sx = video_w + 24

    # En-tête Dexia
    _fill_rounded_rect(canvas, sx, 28, WINDOW_WIDTH - 16, 100, _COLOR_CARD, 12)
    _stroke_rounded_rect(canvas, sx, 28, WINDOW_WIDTH - 16, 100, _COLOR_CARD_BORDER, 1, 12)
    cv2.putText(
        canvas, "DEXIA", (sx + 16, 68),
        cv2.FONT_HERSHEY_DUPLEX, 1.05, _COLOR_TITLE, 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "Bras robotique", (sx + 18, 92),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, _COLOR_ACCENT, 1, cv2.LINE_AA,
    )

    # Carte statut système
    st_bg = _COLOR_ACTIVE_BG if system_active else _COLOR_INACTIVE_BG
    st_fg = _COLOR_ACTIVE if system_active else _COLOR_INACTIVE
    state_word = "active" if system_active else "inactif"
    _fill_rounded_rect(canvas, sx, 112, WINDOW_WIDTH - 16, 168, st_bg, 14)
    _stroke_rounded_rect(canvas, sx, 112, WINDOW_WIDTH - 16, 168, st_fg, 2, 14)
    cv2.circle(canvas, (sx + 22, 140), 8, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (sx + 22, 140), 8, st_fg, 2, lineType=cv2.LINE_AA)
    cv2.putText(
        canvas, "Systeme", (sx + 40, 132),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 245), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, state_word, (sx + 40, 156),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA,
    )

    # Cartes x, y, z
    y0 = 188
    for i, (label, val) in enumerate(
        (("x", _fmt_coord(x)), ("y", _fmt_coord(y)), ("z", _fmt_coord(z)))
    ):
        card_y1 = y0 + i * 72
        card_y2 = card_y1 + 58
        _fill_rounded_rect(canvas, sx, card_y1, WINDOW_WIDTH - 16, card_y2, _COLOR_CARD, 10)
        _stroke_rounded_rect(canvas, sx, card_y1, WINDOW_WIDTH - 16, card_y2, _COLOR_CARD_BORDER, 1, 10)
        cv2.putText(
            canvas, label, (sx + 14, card_y1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, _COLOR_ACCENT, 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, val, (sx + 14, card_y1 + 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, _COLOR_VALUE, 1, cv2.LINE_AA,
        )

    cv2.putText(
        canvas, "q  quitter", (sx, WINDOW_HEIGHT - 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _COLOR_LABEL, 1, cv2.LINE_AA,
    )
    return canvas


def show_teleop_frame(
    camera_bgr: np.ndarray,
    *,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    system_active: bool = True,
) -> None:
    """Affiche caméra + panneau Dexia (bleu marine)."""
    cv2.imshow(
        WINDOW_NAME,
        compose_teleop_display(
            camera_bgr, x=x, y=y, z=z, system_active=system_active
        ),
    )


def _lm_dist(landmarks, a: int, b: int) -> float:
    dx = landmarks[a].x - landmarks[b].x
    dy = landmarks[a].y - landmarks[b].y
    dz = landmarks[a].z - landmarks[b].z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _finger_curl_ratio(landmarks, tip: int, pip: int, mcp: int) -> float:
    tip_pip = _lm_dist(landmarks, tip, pip)
    pip_mcp = _lm_dist(landmarks, pip, mcp)
    if pip_mcp < 1e-5:
        return 1.0
    return tip_pip / pip_mcp


def count_fingers(landmarks) -> tuple[int, int]:
    curled = extended = 0
    for tip, pip, mcp in FINGERS:
        ratio = _finger_curl_ratio(landmarks, tip, pip, mcp)
        if ratio < CURL_RATIO:
            curled += 1
        elif ratio > EXTEND_RATIO:
            extended += 1
    return curled, extended


def _palm_scale(landmarks) -> float:
    return max(_lm_dist(landmarks, 0, PALM_ID), 0.05)


def _tip_palm_dist(landmarks, tip: int) -> float:
    return _lm_dist(landmarks, tip, PALM_ID)


def _finger_ratio(landmarks, finger_index: int) -> float:
    tip, pip, mcp = FINGERS[finger_index]
    return _finger_curl_ratio(landmarks, tip, pip, mcp)


def detect_peace_sign(landmarks) -> tuple[bool, str]:
    ratios = [_finger_ratio(landmarks, i) for i in range(4)]
    r_idx, r_mid, r_ring, r_pinky = ratios
    ranked = sorted(range(4), key=lambda i: ratios[i])
    lowest_two = set(ranked[:2])
    sorted_r = sorted(ratios)
    gap = sorted_r[2] - sorted_r[1]
    ok = (
        lowest_two == {0, 1}
        and gap >= PEACE_GAP_MIN
        and r_idx >= 0.75
        and r_mid >= 0.75
        and (r_ring + r_pinky) > (r_idx + r_mid)
    )
    debug = f"idx={r_idx:.2f} mid={r_mid:.2f} ring={r_ring:.2f} pinky={r_pinky:.2f} gap={gap:.2f}"
    return ok, debug


def is_open_hand_pose(landmarks) -> bool:
    if detect_peace_sign(landmarks)[0]:
        return False
    ratios = [_finger_ratio(landmarks, i) for i in range(4)]
    if max(ratios) - min(ratios) < 0.22:
        return min(ratios) > 0.85
    _, extended = count_fingers(landmarks)
    return extended >= 4


def is_thumbs_up(landmarks) -> bool:
    if detect_peace_sign(landmarks)[0]:
        return False
    if is_five_fingers_up(landmarks) or is_punch_fist(landmarks):
        return False
    ratios4 = [_finger_ratio(landmarks, i) for i in range(4)]
    r_thumb = _finger_ratio(landmarks, 4)
    thumb_leads = r_thumb > max(ratios4) * 1.03
    others_folded = sum(1 for r in ratios4 if r < r_thumb * 0.92) >= 3
    scale = _palm_scale(landmarks)
    d_thumb = _tip_palm_dist(landmarks, 4)
    d_index = _tip_palm_dist(landmarks, 8)
    thumb_out = d_thumb > d_index * 1.03 or d_thumb > scale * 0.50
    return thumb_leads and others_folded and thumb_out


def is_five_fingers_up(landmarks) -> bool:
    if detect_peace_sign(landmarks)[0]:
        return False
    ratios4 = [_finger_ratio(landmarks, i) for i in range(4)]
    r_thumb = _finger_ratio(landmarks, 4)
    spread = max(ratios4) - min(ratios4)
    if spread < 0.30 and min(ratios4) > 0.78 and r_thumb > 0.65:
        return True
    scale = _palm_scale(landmarks)
    avg_tip_palm = sum(_tip_palm_dist(landmarks, t) for t in FINGER_TIPS) / 5
    if avg_tip_palm > scale * 0.45 and sum(1 for r in ratios4 if r > 0.90) >= 3:
        return spread < 0.35 and r_thumb > 0.60
    return False


def is_punch_fist(landmarks) -> bool:
    if detect_peace_sign(landmarks)[0]:
        return False
    scale = _palm_scale(landmarks)
    dists = [_tip_palm_dist(landmarks, tip) for tip in FINGER_TIPS]
    if not all(d < scale * 0.62 for d in dists):
        return False
    if max(dists[0], dists[1]) > min(dists[2], dists[3]) * 1.15:
        return False
    return sum(dists) / len(dists) < scale * 0.52


def update_grip_state(
    landmarks,
    is_open: bool,
    open_streak: int,
    close_streak: int,
) -> tuple[bool, int, int, str]:
    five_up = is_five_fingers_up(landmarks)
    punch = is_punch_fist(landmarks)
    if five_up:
        open_streak += 1
        close_streak = 0
    elif punch:
        close_streak += 1
        open_streak = 0
    else:
        open_streak = max(0, open_streak - 1)
        close_streak = max(0, close_streak - 1)
    label = "hold"
    if open_streak >= GRIP_OPEN_FRAMES:
        is_open = True
        label = "5 fingers"
    elif close_streak >= GRIP_CLOSE_FRAMES:
        is_open = False
        label = "PUNCH"
    elif five_up:
        label = f"opening {open_streak}/{GRIP_OPEN_FRAMES}"
    return is_open, open_streak, close_streak, label


def update_arm_mode(
    landmarks,
    mode: str,
    peace_streak: int,
    open_streak: int,
) -> tuple[str, int, int, str]:
    peace, peace_dbg = detect_peace_sign(landmarks)
    open_hand = is_open_hand_pose(landmarks)
    if peace:
        peace_streak += 1
        open_streak = 0
    elif open_hand:
        open_streak += 1
        peace_streak = 0
    else:
        peace_streak = max(0, peace_streak - 1)
        open_streak = max(0, open_streak - 1)
    if peace_streak >= PEACE_FRAMES:
        return "forearm", peace_streak, open_streak, peace_dbg
    if open_streak >= 1:
        return "lower_arm", peace_streak, open_streak, peace_dbg
    return mode, peace_streak, open_streak, peace_dbg


def hand_roll_radians(landmarks) -> float:
    return math.atan2(
        landmarks[17].y - landmarks[5].y,
        landmarks[17].x - landmarks[5].x,
    )


def tilt_direction(roll_rad: float, neutral: float = 0.0, invert: bool = True) -> int:
    dev = roll_rad - neutral
    if invert:
        dev = -dev
    if abs(dev) <= ROLL_DEADZONE:
        return 0
    return 1 if dev > 0 else -1


def update_upper_arm_tilt(
    current: int,
    roll_rad: float,
    frame_idx: int,
    last_step_at: int,
) -> tuple[int, int]:
    direction = tilt_direction(roll_rad)
    if direction == 0:
        return current, -1
    if last_step_at >= 0 and frame_idx - last_step_at < TILT_STEP_INTERVAL:
        return current, last_step_at
    new_angle = current + direction * TILT_STEP_DEG
    new_angle = max(ANGLE_MIN, min(ANGLE_MAX, int(new_angle)))
    return new_angle, frame_idx


def palm_center(landmarks) -> tuple[float, float]:
    ids = (0, 5, 9, 13, 17)
    x = sum(landmarks[i].x for i in ids) / len(ids)
    y = sum(landmarks[i].y for i in ids) / len(ids)
    return x, y


def palm_xyz(landmarks) -> tuple[float, float, float]:
    """Position paume normalisée MediaPipe (x, y, z)."""
    x, y = palm_center(landmarks)
    z = float(landmarks[PALM_ID].z)
    return x, y, z


def map_frame_to_angle(value: float, invert: bool = False, center: float = 0.5) -> int:
    v = max(0.0, min(1.0, value))
    if invert:
        v = 1.0 - v
    if abs(v - center) <= DEADZONE:
        return HOME_ANGLE
    if v < center - DEADZONE:
        span = center - DEADZONE
        t = v / span if span > 0 else 0.0
        return int(round(ANGLE_MIN + t * (HOME_ANGLE - ANGLE_MIN)))
    span = 1.0 - (center + DEADZONE)
    t = (v - (center + DEADZONE)) / span if span > 0 else 0.0
    return int(round(HOME_ANGLE + t * (ANGLE_MAX - HOME_ANGLE)))


def draw_control_zones(frame) -> None:
    """Zone morte : rectangle arrondi, double contour, croix centrale."""
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    zx = max(8, int(DEADZONE * w))
    zy = max(8, int(DEADZONE * h))
    x1, y1 = cx - zx, cy - zy
    x2, y2 = cx + zx, cy + zy
    radius = min(18, zx // 2, zy // 2)

    overlay = frame.copy()
    _fill_rounded_rect(overlay, x1, y1, x2, y2, _COLOR_DEAD_FILL, radius)
    cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)

    _stroke_rounded_rect(frame, x1 - 1, y1 - 1, x2 + 1, y2 + 1, _COLOR_DEAD_RING_OUT, 1, radius + 2)
    _stroke_rounded_rect(frame, x1, y1, x2, y2, _COLOR_DEAD_RING, 2, radius)

    cross = min(zx, zy) // 4
    cv2.line(frame, (cx - cross, cy), (cx + cross, cy), _COLOR_ACCENT_DIM, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - cross), (cx, cy + cross), _COLOR_ACCENT_DIM, 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 3, _COLOR_DEAD_RING, -1, lineType=cv2.LINE_AA)
