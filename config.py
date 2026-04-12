"""Cấu hình cho Finger Camera Frame."""

# Webcam
CAMERA_INDEX = 1
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Kích thước cửa sổ hiển thị
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 540

# MediaPipe Hands
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.6

# Landmark IDs
THUMB_TIP_ID = 4
INDEX_TIP_ID = 8
ALL_FINGERTIP_IDS = [4, 8, 12, 16, 20]

# Smoothing
SMOOTHING_WINDOW = 7

# Stabilization - đợi ổn định trước khi freeze
STABILIZE_SECONDS = 2.0        # đợi 2 giây ổn định
STABILIZE_THRESHOLD = 35       # ngưỡng pixel - khung thay đổi ít hơn = ổn định

# Visual - Dots (BGR: ngón duỗi cam, ngón cụp xanh)
DOT_RADIUS = 7
DOT_EXTENDED_COLOR = (0, 140, 255)
DOT_CURLED_COLOR = (255, 120, 40)
DOT_BORDER_COLOR = (255, 255, 255)

# Visual - Frame border
BORDER_COLOR = (255, 120, 80)
BORDER_THICKNESS = 2
GLOW_COLOR = (255, 160, 60)
GLOW_THICKNESS = 10
GLOW_ALPHA = 0.45

# Visual - Circle overlay
CIRCLE_COLOR = (200, 100, 255)
CIRCLE_THICKNESS = 2
CIRCLE_ALPHA = 0.55

# Visual - Sparkles
SPARKLE_COLOR = (255, 255, 200)
NUM_SPARKLES = 18

# Visual - Label pill
LABEL_BG = (60, 60, 200)
LABEL_TEXT = (255, 255, 255)

# Visual - Progress bar (stabilization)
PROGRESS_COLOR = (80, 255, 80)
PROGRESS_BG = (60, 60, 60)
PROGRESS_HEIGHT = 6

# Face detection padding
FACE_PAD_X = 0.35
FACE_PAD_Y = 0.45

# Minimum area khung tay
MIN_QUAD_AREA = 3000

# Unfreeze sau bao nhiêu frame không detect
UNFREEZE_AFTER_FRAMES = 20

# Window
WINDOW_NAME = "Finger Frame Camera"
