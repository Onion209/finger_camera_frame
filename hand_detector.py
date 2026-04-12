"""Hand detector — phân loại ngón duỗi / cụp, khung lấy theo đỉnh các ngón đang duỗi."""

import mediapipe as mp
import numpy as np

from config import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)

_FINGER_CHAINS: tuple[tuple[int, int, int], ...] = (
    (4, 3, 2),
    (8, 6, 5),
    (12, 10, 9),
    (16, 14, 13),
    (20, 18, 17),
)


class DetectionResult:
    """Kết quả detect tay."""

    def __init__(
        self,
        extended_tips: list[tuple[int, int]],
        curled_tips: list[tuple[int, int]],
        frame_corners: list[tuple[int, int]] | None,
        hand_labels: list[str],
    ) -> None:
        self.extended_tips = extended_tips
        self.curled_tips = curled_tips
        self.frame_corners = frame_corners
        self.hand_labels = hand_labels


class HandDetector:
    """Detect bàn tay; khung là đa giác nối các đầu ngón đang duỗi (>= 2 điểm)."""

    def __init__(self) -> None:
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

    def detect(self, rgb_frame: np.ndarray) -> DetectionResult:
        """
        Mô tả:
        Chạy MediaPipe Hands, với mỗi ngón xét duỗi hay cụp theo tỉ lệ khoảng cách đầu ngón–MCP
        so với PIP–MCP; thu thập pixel đầu ngón duỗi theo thứ tự cái→út để làm frame_corners,
        đầu ngón cụp vào curled_tips.
        Input:
        - rgb_frame: np.ndarray, ảnh RGB.
        Output:
        - DetectionResult: extended_tips, curled_tips, frame_corners (None nếu < 2 điểm duỗi), hand_labels.
        """
        h, w = rgb_frame.shape[:2]
        results = self._hands.process(rgb_frame)

        extended_tips: list[tuple[int, int]] = []
        curled_tips: list[tuple[int, int]] = []
        hand_labels: list[str] = []

        if not results.multi_hand_landmarks:
            return DetectionResult(extended_tips, curled_tips, None, hand_labels)

        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness or [],
        ):
            label = handedness.classification[0].label
            hand_labels.append(label)

            for tip_id, pip_id, mcp_id in _FINGER_CHAINS:
                lm = hand_landmarks.landmark[tip_id]
                px = max(0, min(w - 1, int(lm.x * w)))
                py = max(0, min(h - 1, int(lm.y * h)))
                tip_xy = (px, py)

                if self._is_finger_extended(hand_landmarks, tip_id, pip_id, mcp_id, w, h):
                    extended_tips.append(tip_xy)
                else:
                    curled_tips.append(tip_xy)

        frame_corners: list[tuple[int, int]] | None = None
        if len(extended_tips) >= 2:
            frame_corners = extended_tips

        return DetectionResult(extended_tips, curled_tips, frame_corners, hand_labels)

    @staticmethod
    def _is_finger_extended(
        hand_landmarks,
        tip_id: int,
        pip_id: int,
        mcp_id: int,
        w: int,
        h: int,
    ) -> bool:
        """
        Mô tả:
        Coi ngón là duỗi khi khoảng cách từ đầu ngón tới cổ tay XA HƠN khoảng cách từ khớp giữa tới cổ tay.
        Đây là thuật toán "rotation invariant" (chuẩn ở mọi góc xoay) được dùng chuẩn trong nhận diện ngón tay.
        Input:
        - hand_landmarks: landmark bàn tay MediaPipe; tip_id, pip_id, mcp_id; w, h kích thước ảnh.
        Output:
        - bool: True nếu ngón đang duỗi.
        """
        wrist_id = 0
        def _dist_sq(idx1: int, idx2: int) -> float:
            p1 = hand_landmarks.landmark[idx1]
            p2 = hand_landmarks.landmark[idx2]
            return ((p1.x - p2.x) * w)**2 + ((p1.y - p2.y) * h)**2

        d_tip_wrist = _dist_sq(tip_id, wrist_id)
        d_pip_wrist = _dist_sq(pip_id, wrist_id)
        
        return d_tip_wrist > d_pip_wrist

    def release(self) -> None:
        self._hands.close()
