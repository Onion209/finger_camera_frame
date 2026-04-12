"""Warp nội dung vào khung đa giác (polygon) tùy ý."""

import cv2
import numpy as np

from config import (
    BORDER_COLOR,
    BORDER_THICKNESS,
    GLOW_COLOR,
    GLOW_THICKNESS,
    GLOW_ALPHA,
)

def get_polygon_mask(
    shape: tuple[int, ...], 
    corners: list[tuple[int, int]]
) -> np.ndarray:
    """Tạo mask theo hình đa giác của các góc, nếu 2 điểm => hình chữ nhật."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(corners) == 2:
        x1, y1 = corners[0]
        x2, y2 = corners[1]
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    elif len(corners) >= 3:
        pts = np.array(corners, dtype=np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillPoly(mask, [hull], 255)
    return mask

def blend_polygon(
    frame_bg: np.ndarray,
    frame_live: np.ndarray,
    corners: list[tuple[int, int]],
) -> np.ndarray:
    """Seamless window: Dùng mask khoét đúng hình đa giác từ camera live đắp lên nền."""
    if len(corners) < 2:
        return frame_bg

    mask = get_polygon_mask(frame_bg.shape, corners)
    
    result = frame_bg.copy()
    cv2.copyTo(src=frame_live, mask=mask, dst=result)
    return result

def draw_polygon_border(
    frame: np.ndarray,
    corners: list[tuple[int, int]],
) -> None:
    """Vẽ border + glow quanh đa giác (hoặc chữ nhật)."""
    if len(corners) < 2:
        return

    overlay = frame.copy()
    
    if len(corners) == 2:
        x1, y1 = corners[0]
        x2, y2 = corners[1]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), GLOW_COLOR, GLOW_THICKNESS, cv2.LINE_AA)
        cv2.addWeighted(overlay, GLOW_ALPHA, frame, 1 - GLOW_ALPHA, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), BORDER_COLOR, BORDER_THICKNESS, cv2.LINE_AA)
    else:
        pts = np.array(corners, dtype=np.int32)
        hull = cv2.convexHull(pts)
        cv2.polylines(overlay, [hull], True, GLOW_COLOR, GLOW_THICKNESS, cv2.LINE_AA)
        cv2.addWeighted(overlay, GLOW_ALPHA, frame, 1 - GLOW_ALPHA, 0, frame)
        cv2.polylines(frame, [hull], True, BORDER_COLOR, BORDER_THICKNESS, cv2.LINE_AA)
