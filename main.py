"""Finger Frame Camera - Main entry point."""

import sys
import time
import cv2
import numpy as np

from config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT,
    WINDOW_NAME,
    UNFREEZE_AFTER_FRAMES,
    STABILIZE_SECONDS,
    STABILIZE_THRESHOLD,
    PROGRESS_COLOR,
    PROGRESS_BG,
    PROGRESS_HEIGHT,
)
from hand_detector import HandDetector
from smoother import PointSmoother
from warper import blend_polygon, draw_polygon_border
from visual import (
    draw_fingertip_dots,
    draw_connection_lines,
    draw_hand_label,
    draw_circle_overlay,
    draw_sparkles,
    draw_label_pill,
    draw_guide_text,
)
from face_detector import FaceDetector


def create_fps_overlay(frame: np.ndarray, fps: float) -> None:
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)


def draw_progress_bar(frame: np.ndarray, progress: float, rect: tuple[int, int, int, int]) -> None:
    """Vẽ progress bar stabilization phía trên khung."""
    x1, y1, x2, y2 = rect
    bar_w = x2 - x1
    bar_y = y1 - 14
    if bar_y < 0:
        bar_y = y2 + 4

    cv2.rectangle(frame, (x1, bar_y), (x2, bar_y + PROGRESS_HEIGHT), PROGRESS_BG, -1)

    fill_w = int(bar_w * min(progress, 1.0))
    if fill_w > 0:
        cv2.rectangle(frame, (x1, bar_y), (x1 + fill_w, bar_y + PROGRESS_HEIGHT), PROGRESS_COLOR, -1)

    pct = int(progress * 100)
    cv2.putText(frame, f"{pct}%", (x1, bar_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def compute_corners_shift(c1: list[tuple[int, int]], c2: list[tuple[int, int]]) -> float:
    """Tính trung bình pixel shift giữa 2 bộ corners."""
    if len(c1) != len(c2):
        return 9999.0
    total = 0.0
    for (x1, y1), (x2, y2) in zip(c1, c2):
        total += ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    return total / len(c1)


# Trạng thái stabilization
STATE_WAITING = 0       # chờ detect 2 tay
STATE_STABILIZING = 1   # đang đếm ổn định
STATE_LOCKED = 2        # đã freeze, hiển thị frame


def main() -> None:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Loi: Khong the mo webcam (index {CAMERA_INDEX})!")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    detector = HandDetector()
    smoother = PointSmoother()
    face_det = FaceDetector()

    state = STATE_WAITING
    frozen_bg: np.ndarray | None = None
    locked_corners: list[tuple[int, int]] | None = None
    locked_vertex_count: int | None = None
    stabilize_start: float = 0.0
    last_stable_corners: list[tuple[int, int]] | None = None
    no_detect_count = 0
    tick = 0

    prev_time = cv2.getTickCount()
    fps = 0.0

    print("=" * 50)
    print("  FINGER FRAME CAMERA")
    print("=" * 50)
    print(f"Cam index: {CAMERA_INDEX}")
    print(f"On dinh {STABILIZE_SECONDS}s truoc khi tao frame")
    print("Nhan 'q' thoat | 'r' reset")
    print("=" * 50)

    # Dùng WINDOW_NORMAL để cho phép resize/maximize, KEEPRATIO để form không bị bóp méo
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            tick += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(rgb)
            has_hands = result.frame_corners is not None

            # === STATE MACHINE ===

            if state == STATE_WAITING:
                if has_hands:
                    corners = smoother.smooth(result.frame_corners)
                    last_stable_corners = corners
                    stabilize_start = time.time()
                    state = STATE_STABILIZING

                display = frame.copy()
                if result.extended_tips or result.curled_tips:
                    draw_fingertip_dots(display, result.extended_tips, result.curled_tips)
                draw_guide_text(display)

            elif state == STATE_STABILIZING:
                if not has_hands:
                    no_detect_count += 1
                    if no_detect_count > 10:
                        state = STATE_WAITING
                        smoother.reset()
                        last_stable_corners = None
                        no_detect_count = 0

                    display = frame.copy()
                    if result.extended_tips or result.curled_tips:
                        draw_fingertip_dots(display, result.extended_tips, result.curled_tips)
                    draw_guide_text(display)
                else:
                    no_detect_count = 0
                    if (
                        last_stable_corners is not None
                        and result.frame_corners is not None
                        and len(last_stable_corners) != len(result.frame_corners)
                    ):
                        smoother.reset()
                        stabilize_start = time.time()
                    corners = smoother.smooth(result.frame_corners)

                    shift = compute_corners_shift(last_stable_corners, corners)
                    if shift > STABILIZE_THRESHOLD:
                        stabilize_start = time.time()
                    last_stable_corners = corners

                    elapsed = time.time() - stabilize_start
                    progress = elapsed / STABILIZE_SECONDS

                    if progress >= 1.0:
                        frozen_bg = frame.copy()
                        locked_corners = corners
                        locked_vertex_count = len(corners)
                        state = STATE_LOCKED

                        display = frame.copy()
                    else:
                        display = frame.copy()

                        # Khi đang stabilize, có thể báo tiến trình nhưng vẽ đa giác thay vì rect ngang
                        # Lấy bounds tạm
                        xs = [p[0] for p in corners]
                        ys = [p[1] for p in corners]
                        rect = (min(xs), min(ys), max(xs), max(ys))
                        draw_progress_bar(display, progress, rect)

                        pts_array = np.int32(corners).reshape((-1, 1, 2))
                        closed = len(corners) >= 3
                        cv2.polylines(display, [pts_array], closed, (0, 200, 255), 2, cv2.LINE_AA)

                    draw_fingertip_dots(display, result.extended_tips, result.curled_tips)
                    draw_hand_label(display, result.hand_labels, False)

            elif state == STATE_LOCKED:
                # Dùng trực tiếp frame live làm content -> tạo hiệu ứng window trong suốt
                content = frame

                display = blend_polygon(frozen_bg, content, locked_corners)

                draw_polygon_border(display, locked_corners)

                xs = [p[0] for p in locked_corners]
                ys = [p[1] for p in locked_corners]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                rect_corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                
                draw_circle_overlay(display, rect_corners)
                draw_sparkles(display, rect_corners, tick)
                pill_text = (
                    f"DA GIAC {locked_vertex_count}D"
                    if locked_vertex_count is not None
                    else "DA GIAC"
                )
                draw_label_pill(display, rect_corners, pill_text)

                if has_hands:
                    draw_fingertip_dots(display, result.extended_tips, result.curled_tips)
                    no_detect_count = 0
                else:
                    no_detect_count += 1
                    if no_detect_count > UNFREEZE_AFTER_FRAMES:
                        state = STATE_WAITING
                        frozen_bg = None
                        locked_corners = None
                        locked_vertex_count = None
                        smoother.reset()
                        face_det.reset()
                        no_detect_count = 0

                draw_hand_label(display, result.hand_labels, True)

            # FPS
            curr_time = cv2.getTickCount()
            time_diff = (curr_time - prev_time) / cv2.getTickFrequency()
            if time_diff > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / time_diff)
            prev_time = curr_time
            create_fps_overlay(display, fps)

            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                state = STATE_WAITING
                smoother.reset()
                face_det.reset()
                frozen_bg = None
                locked_corners = None
                locked_vertex_count = None
                no_detect_count = 0
                print("Reset")

    except KeyboardInterrupt:
        print("\nDa dung.")
    finally:
        detector.release()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
