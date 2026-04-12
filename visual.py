"""Visual overlay đẹp như reference: vòng tròn, sparkles, label pill, dots."""

import cv2
import numpy as np
import math
import random

from config import (
    DOT_RADIUS,
    DOT_EXTENDED_COLOR,
    DOT_CURLED_COLOR,
    DOT_BORDER_COLOR,
    CIRCLE_COLOR,
    CIRCLE_THICKNESS,
    CIRCLE_ALPHA,
    SPARKLE_COLOR,
    NUM_SPARKLES,
    LABEL_BG,
    LABEL_TEXT,
)

# Seed sparkle positions để không random mỗi frame
_SPARKLE_ANGLES = [random.uniform(0, 2 * math.pi) for _ in range(NUM_SPARKLES)]
_SPARKLE_RADII_RATIO = [random.uniform(0.55, 1.05) for _ in range(NUM_SPARKLES)]
_SPARKLE_SIZES = [random.randint(2, 5) for _ in range(NUM_SPARKLES)]


def draw_circle_overlay(
    frame: np.ndarray,
    corners: list[tuple[int, int]],
) -> None:
    """Vẽ vòng tròn lớn bao quanh khung tay, giống reference."""
    pts = np.array(corners, dtype=np.float32)
    cx = int(np.mean(pts[:, 0]))
    cy = int(np.mean(pts[:, 1]))

    # Bán kính = khoảng cách từ tâm đến góc xa nhất * 1.15
    dists = [math.hypot(p[0] - cx, p[1] - cy) for p in corners]
    radius = int(max(dists) * 1.15)

    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), radius, CIRCLE_COLOR, CIRCLE_THICKNESS, cv2.LINE_AA)
    cv2.addWeighted(overlay, CIRCLE_ALPHA, frame, 1 - CIRCLE_ALPHA, 0, frame)


def draw_sparkles(
    frame: np.ndarray,
    corners: list[tuple[int, int]],
    tick: int,
) -> None:
    """Vẽ các chấm sparkle quanh vòng tròn, chớp nhẹ theo thời gian."""
    pts = np.array(corners, dtype=np.float32)
    cx = int(np.mean(pts[:, 0]))
    cy = int(np.mean(pts[:, 1]))

    dists = [math.hypot(p[0] - cx, p[1] - cy) for p in corners]
    base_radius = max(dists) * 1.15

    for i in range(NUM_SPARKLES):
        angle = _SPARKLE_ANGLES[i] + tick * 0.012  # xoay chậm
        r = base_radius * _SPARKLE_RADII_RATIO[i]
        sx = int(cx + r * math.cos(angle))
        sy = int(cy + r * math.sin(angle))

        # Chớp: alpha theo sin
        alpha = 0.4 + 0.6 * abs(math.sin(tick * 0.05 + i))
        size = _SPARKLE_SIZES[i]

        # Vẽ hình thoi nhỏ (sparkle)
        pts_star = np.array([
            [sx, sy - size],
            [sx + size // 2, sy],
            [sx, sy + size],
            [sx - size // 2, sy],
        ], dtype=np.int32)

        overlay = frame.copy()
        cv2.fillConvexPoly(overlay, pts_star, SPARKLE_COLOR, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha * 0.8, frame, 1 - alpha * 0.8, 0, frame)


def draw_label_pill(
    frame: np.ndarray,
    corners: list[tuple[int, int]],
    text: str = "TỨ GIÁC 3D",
) -> None:
    """Vẽ label pill (nhãn hình viên thuốc) phía trên khung."""
    pts = np.array(corners, dtype=np.float32)
    cx = int(np.mean(pts[:, 0]))
    top_y = int(min(pts[:, 1]))

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    pad_x, pad_y = 14, 7
    pill_w = tw + pad_x * 2
    pill_h = th + pad_y * 2 + baseline

    x1 = cx - pill_w // 2
    y1 = top_y - pill_h - 12
    x2 = x1 + pill_w
    y2 = y1 + pill_h

    # Vẽ pill background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), LABEL_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Border pill
    cv2.rectangle(frame, (x1, y1), (x2, y2), (150, 130, 255), 1, cv2.LINE_AA)

    # Icon nhỏ (emoji thay bằng ★)
    icon = "\u2605"  # ★ — dùng putText không hiện được unicode, dùng ký tự ASCII
    label_full = "* " + text
    (tw2, _), _ = cv2.getTextSize(label_full, font, scale, thickness)
    tx = cx - tw2 // 2
    ty = y1 + th + pad_y

    cv2.putText(frame, label_full, (tx + 1, ty + 1), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, label_full, (tx, ty), font, scale, LABEL_TEXT, thickness, cv2.LINE_AA)


def draw_fingertip_dots(
    frame: np.ndarray,
    extended_tips: list[tuple[int, int]],
    curled_tips: list[tuple[int, int]],
) -> None:
    """
    Mô tả:
    Vẽ chấm cam tại đầu ngón duỗi (có viền và vòng ngoài nhẹ), chấm xanh tại đầu ngón cụp, không nối nhóm cụp.
    Input:
    - frame: ảnh BGR; extended_tips, curled_tips: danh sách (x, y) pixel.
    Output:
    - None: vẽ trực tiếp lên frame.
    """
    for pt in curled_tips:
        r = DOT_RADIUS
        cv2.circle(frame, pt, r + 2, DOT_BORDER_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, r, DOT_CURLED_COLOR, -1, cv2.LINE_AA)

    for pt in extended_tips:
        r = DOT_RADIUS + 2
        cv2.circle(frame, pt, r + 2, DOT_BORDER_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, r, DOT_EXTENDED_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, r + 8, DOT_EXTENDED_COLOR, 1, cv2.LINE_AA)


def draw_connection_lines(
    frame: np.ndarray,
    corners: list[tuple[int, int]],
) -> None:
    """Vẽ đường nối các góc (mờ nhẹ)."""
    overlay = frame.copy()
    for i in range(len(corners)):
        j = (i + 1) % len(corners)
        cv2.line(overlay, corners[i], corners[j], (180, 180, 180), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)


def draw_hand_label(
    frame: np.ndarray,
    labels: list[str],
    has_frame: bool,
) -> None:
    """Trạng thái detect ở góc trên phải."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    hand_count = len(labels)
    text = f"Hands: {hand_count}/2"
    color = (80, 255, 80) if hand_count == 2 else (0, 200, 255)
    cv2.putText(frame, text, (w - 160, 30), font, 0.55, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (w - 160, 30), font, 0.55, color, 1, cv2.LINE_AA)

    if has_frame:
        cv2.putText(frame, "FRAME LOCK", (w - 160, 55), font, 0.5, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(frame, "FRAME LOCK", (w - 160, 55), font, 0.5, (80, 255, 80), 1, cv2.LINE_AA)


def draw_guide_text(frame: np.ndarray) -> None:
    """Hướng dẫn khi chưa detect đủ tay."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    lines = [
        "Made by Hanh La"
    ]
    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line, font, 0.65, 2)
        x = (w - tw) // 2
        y = h - 60 + i * 32
        cv2.putText(frame, line, (x+1, y+1), font, 0.65, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y), font, 0.65, (255,255,255), 2, cv2.LINE_AA)
