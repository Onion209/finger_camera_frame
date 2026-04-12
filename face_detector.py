"""Face detector dùng OpenCV Haar Cascade - detect và crop vùng mặt."""

import cv2
import numpy as np
from config import FACE_PAD_X, FACE_PAD_Y


class FaceDetector:
    """Detect khuôn mặt và trả về vùng crop đã padding."""

    def __init__(self) -> None:
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._last_face_crop: np.ndarray | None = None
        self._last_bbox: tuple[int, int, int, int] | None = None

    def detect_and_crop(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Detect mặt trong frame, crop + padding, trả về ảnh mặt.
        Nếu không detect được, trả về lần detect cuối (giữ ổn định).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if len(faces) == 0:
            # Trả về face crop cũ nếu có (tránh nhấp nháy)
            return self._last_face_crop

        # Lấy mặt lớn nhất
        faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, w, h = faces_sorted[0]

        # Smooth bbox với lần trước để tránh jitter
        if self._last_bbox is not None:
            lx, ly, lw, lh = self._last_bbox
            alpha = 0.3
            x = int(alpha * x + (1 - alpha) * lx)
            y = int(alpha * y + (1 - alpha) * ly)
            w = int(alpha * w + (1 - alpha) * lw)
            h = int(alpha * h + (1 - alpha) * lh)

        self._last_bbox = (x, y, w, h)

        fh, fw = frame.shape[:2]

        # Thêm padding xung quanh mặt
        pad_x = int(w * FACE_PAD_X)
        pad_y = int(h * FACE_PAD_Y)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(fw, x + w + pad_x)
        y2 = min(fh, y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            return self._last_face_crop

        face_crop = frame[y1:y2, x1:x2].copy()
        self._last_face_crop = face_crop
        return face_crop

    def reset(self) -> None:
        self._last_face_crop = None
        self._last_bbox = None
