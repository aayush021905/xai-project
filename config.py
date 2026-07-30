# ==============================================================================
# MASTER CONFIGURATION FILE (config.py)
# ==============================================================================

import os

# Project root — the directory this file lives in.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# --- Camera Settings ---
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# --- MediaPipe Pose Model Settings ---
MODEL_PATH = os.path.join(_PROJECT_ROOT, "pose_landmarker.task")
DETECTION_SCALE = 0.5
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
VISIBILITY_THRESH = 0.5

# --- Landmark Smoothing Settings (smoother.py) ---
EMA_ALPHA = 0.5  # Exponential Moving Average factor (0.0 to 1.0)

# --- Squat & Movement Thresholds ---
SQUAT_UP_THRESH = 160.0
SQUAT_DOWN_THRESH = 100.0
KNEE_CAVE_RATIO_THRESH = 0.65

# --- Machine Learning & XAI Engine Paths ---
MODEL_FILE = os.path.join(_PROJECT_ROOT, "squat_model.joblib")
SCALER_FILE = os.path.join(_PROJECT_ROOT, "scaler.joblib")
XAI_MODEL_PATH = os.path.join(_PROJECT_ROOT, "squat_model.joblib")
DATASET_PATH = os.path.join(_PROJECT_ROOT, "squat_dataset.csv")

# --- Visual / UI Settings ---
FONT_SCALE = 0.7
TEXT_THICKNESS = 2
COLOR_GOOD   = (0, 255, 0)       # Green (BGR)
COLOR_FAULT  = (0, 0, 255)       # Red (BGR)
COLOR_TEXT   = (255, 255, 255)   # White (BGR)
COLOR_HUD_BG = (20, 20, 20)      # Dark Gray Background (BGR)

# --- Depth Threshold ---
DEPTH_INSUFFICIENT_ANGLE = 105.0

# --- Posture Check Thresholds (used by posture_checks.py) ---
BACK_LEAN_MAX          = 55.0   # degrees — max forward torso lean before alert
KNEE_CAVE_RATIO        = 0.80   # knee width / ankle width — below this = cave alert
KNEE_TOE_X_RATIO       = 0.08   # normalised horizontal knee-toe overshoot in side view
HEEL_LIFT_NORM_THRESH  = 0.03   # normalised Y rise before heel-lift alert fires
BUTT_WINK_HIP_ANGLE_MIN = 55.0  # degrees — hip angle below this = butt-wink alert
BUTT_WINK_KNEE_ANGLE_MAX = 115.0 # degrees — only check butt-wink when knee is this bent
NECK_ANGLE_MIN         = 140.0  # degrees — ear-shoulder-hip angle below this = neck alert

# --- Voice / TTS Settings (used by voice.py) ---
TTS_COOLDOWN = 4.0              # seconds between repeated audio alerts for the same error
