"""
Enhanced configuration for complete football tracking system.
Includes all parameters for detection, tracking, homography, events, and analytics.
"""

import numpy as np

# ==================== PITCH GEOMETRY (FIFA STANDARD) ====================

PITCH_LENGTH = 105.0  # meters
PITCH_WIDTH = 68.0    # meters
PITCH_HALF_LENGTH = PITCH_LENGTH / 2  # 52.5m
PITCH_HALF_WIDTH = PITCH_WIDTH / 2    # 34m

GOAL_WIDTH = 7.32  # meters
GOAL_Y_MIN = -GOAL_WIDTH / 2  # -3.66m
GOAL_Y_MAX = GOAL_WIDTH / 2   # 3.66m

# Grid configuration (FIXED 16×16)
GRID_COLS = 16
GRID_ROWS = 16
CELL_WIDTH = PITCH_LENGTH / GRID_COLS  # 6.5625m
CELL_HEIGHT = PITCH_WIDTH / GRID_ROWS  # 4.25m

# Standard pitch keypoints (world coordinates)
PITCH_TEMPLATE = {
    "corners": [
        (-52.5, -34.0),  # Top-left
        (52.5, -34.0),   # Top-right
        (52.5, 34.0),    # Bottom-right
        (-52.5, 34.0)    # Bottom-left
    ],
    "penalty_box_left": [
        (-52.5, -20.16),
        (-36.5, -20.16),
        (-36.5, 20.16),
        (-52.5, 20.16)
    ],
    "penalty_box_right": [
        (36.5, -20.16),
        (52.5, -20.16),
        (52.5, 20.16),
        (36.5, 20.16)
    ],
    "center_circle": (0, 0)
}


# ==================== DETECTION CONFIG ====================

# YOLOv9/v8 settings
YOLO_MODEL_PATH = 'models/yolov8x.pt'  # Update to yolov9c.pt when available
YOLO_INPUT_SIZE = 1280
YOLO_CONFIDENCE_THRESHOLD = 0.35
YOLO_NMS_IOU_THRESHOLD = 0.45
YOLO_MAX_DETECTIONS = 30

# Ball detection
BALL_CONFIDENCE_THRESHOLD = 0.20
BALL_MIN_SIZE = 10  # pixels
BALL_MAX_SIZE = 80  # pixels
BALL_ASPECT_RATIO_MIN = 0.7
BALL_ASPECT_RATIO_MAX = 1.3

# Person detection filtering
MIN_PERSON_AREA = 400  # pixels²
MAX_PERSON_AREA = 120000
MIN_PERSON_HEIGHT = 30
MIN_PERSON_ASPECT_RATIO = 1.2
MAX_PERSON_ASPECT_RATIO = 4.0


# ==================== HOMOGRAPHY CONFIG ====================

HOMOGRAPHY_RANSAC_THRESHOLD = 5.0  # pixels
HOMOGRAPHY_MAX_ITERATIONS = 2000
HOMOGRAPHY_MAX_REPROJ_ERROR = 10.0  # pixels
HOMOGRAPHY_MIN_INLIERS = 4
HOMOGRAPHY_TEMPORAL_SMOOTHING_WINDOW = 3  # frames


# ==================== TRACKING CONFIG (BYTETRACK) ====================

# Detection confidence thresholds
TRACK_HIGH_CONF_THRESHOLD = 0.50
TRACK_LOW_CONF_THRESHOLD = 0.30

# IoU matching thresholds
TRACK_IOU_THRESHOLD_HIGH = 0.30
TRACK_IOU_THRESHOLD_LOW = 0.20

# Track lifecycle
TRACK_MAX_AGE = 30  # frames (~7.5s at 4 FPS)
TRACK_N_INIT = 3    # frames to confirm track

# Kalman filter (constant velocity model for players)
KALMAN_STATE_DIM = 7  # [x, y, scale, ratio, vx, vy, vs]
KALMAN_MEASUREMENT_DIM = 4  # [x, y, scale, ratio]
KALMAN_PROCESS_NOISE = 0.01
KALMAN_MEASUREMENT_NOISE_POS = 1.0
KALMAN_MEASUREMENT_NOISE_SCALE = 10.0


# ==================== RE-IDENTIFICATION CONFIG ====================

REID_MODEL_PATH = 'models/osnet_x1_0.pth'
REID_INPUT_SIZE = (256, 128)  # Height x Width
REID_EMBEDDING_DIM = 512
REID_MATCH_THRESHOLD = 0.50  # Cosine similarity
REID_MAX_EMBEDDINGS_PER_PLAYER = 10
REID_GALLERY_TIMEOUT = 300  # frames (~75 seconds)

# ID switch detection
ID_SWITCH_DISTANCE_THRESHOLD = 15.0  # meters
ID_SWITCH_COLOR_THRESHOLD = 30  # HSV color distance


# ==================== BALL TRACKING CONFIG ====================

# Ball Kalman filter (constant acceleration model)
BALL_KALMAN_STATE_DIM = 6  # [x, y, vx, vy, ax, ay]
BALL_KALMAN_MEASUREMENT_DIM = 2  # [x, y]
BALL_KALMAN_PROCESS_NOISE = 1.5
BALL_KALMAN_MEASUREMENT_NOISE = 2.0

BALL_MAX_LOST_FRAMES = 10  # ~2.5 seconds
BALL_GATING_THRESHOLD = 5.0  # meters
BALL_MAX_SPEED = 35.0  # m/s


# ==================== POSSESSION CONFIG ====================

POSSESSION_THRESHOLD = 2.5  # meters (player to ball distance)
POSSESSION_STABILITY_WINDOW = 3  # frames


# ==================== EVENT DETECTION CONFIG ====================

# Pass detection
PASS_MIN_DISTANCE = 3.0  # meters
PASS_MIN_VELOCITY = 3.0  # m/s
PASS_MAX_DURATION_FRAMES = 12  # ~3 seconds at 4 FPS
PASS_MIN_TRAJECTORY_ALIGNMENT = 0.5  # cosine similarity

# Pass type thresholds (meters)
PASS_SHORT_DISTANCE = 15.0
PASS_MEDIUM_DISTANCE = 30.0

# Shot detection
SHOT_MIN_VELOCITY = 8.0  # m/s
SHOT_MAX_DISTANCE = 35.0  # meters from goal
SHOT_MAX_ANGLE = 45.0  # degrees from goal direction
SHOT_OUTCOME_TRACKING_FRAMES = 10

# Goal detection
GOAL_LINE_TOLERANCE = 0.5  # meters
GOAL_SCORER_LOOKBACK_FRAMES = 20  # ~5 seconds
GOAL_DUPLICATE_PREVENTION_FRAMES = 10

# Assist detection
ASSIST_LOOKBACK_FRAMES = 40  # ~10 seconds
ASSIST_MAX_INTERVENING_POSSESSIONS = 3


# ==================== TEAM CLASSIFICATION CONFIG ====================

TEAM_NUM_CLUSTERS = 2  # Two teams (or 3 with goalkeeper)
TEAM_CLUSTERING_FEATURES = 'HS'  # Use Hue and Saturation
TEAM_TORSO_REGION_PCT = 0.4  # Top 40% of bbox

# Referee detection
REFEREE_MIN_ISOLATION_DISTANCE = 8.0  # meters from nearest neighbors
REFEREE_BLACK_SAT_THRESHOLD = 50  # HSV saturation for black
REFEREE_YELLOW_HUE_RANGE = (25, 35)  # HSV hue for yellow
REFEREE_YELLOW_SAT_MIN = 100

# Goalkeeper detection
GOALKEEPER_POSITION_THRESHOLD = 40.0  # meters from center (near goal line)


# ==================== TACTICAL ANALYTICS CONFIG ====================

# Voronoi/Pitch Control
PITCH_CONTROL_GRID_RESOLUTION = 50  # 50×50 grid
PITCH_CONTROL_MAX_PLAYER_SPEED = 7.0  # m/s

# Formation detection
FORMATION_MIN_PLAYERS = 8  # Minimum players for formation analysis
FORMATION_NUM_LINES = 3  # Cluster into 3 lines (def/mid/fwd)

# Expected Threat (xT)
XT_GRID_ROWS = 12
XT_GRID_COLS = 8

# Pre-computed xT grid (example values - should be trained on real data)
XT_GRID = np.array([
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
    [0.02, 0.02, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02],
    [0.03, 0.04, 0.05, 0.05, 0.05, 0.05, 0.04, 0.03],
    [0.05, 0.06, 0.08, 0.08, 0.08, 0.08, 0.06, 0.05],
    [0.06, 0.08, 0.10, 0.12, 0.12, 0.10, 0.08, 0.06],
    [0.08, 0.12, 0.15, 0.18, 0.18, 0.15, 0.12, 0.08],
    [0.10, 0.15, 0.20, 0.25, 0.25, 0.20, 0.15, 0.10],
    [0.15, 0.22, 0.30, 0.40, 0.40, 0.30, 0.22, 0.15],
    [0.20, 0.35, 0.45, 0.55, 0.55, 0.45, 0.35, 0.20],
    [0.30, 0.50, 0.65, 0.75, 0.75, 0.65, 0.50, 0.30],
    [0.50, 0.70, 0.80, 0.90, 0.90, 0.80, 0.70, 0.50]
])


# ==================== FRAME PROCESSING CONFIG ====================

FRAME_RATE = 4.0  # FPS (0.25 seconds per frame)
FRAME_INTERVAL = 1.0 / FRAME_RATE  # 0.25 seconds

# Image preprocessing
TARGET_RESOLUTION = (1920, 1080)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = (8, 8)
DENOISE_STRENGTH = 10


# ==================== OUTPUT CONFIG ====================

OUTPUT_DIR = 'results'
FRAMES_DIR = 'frames'

# Output JSON filenames
FRAME_DATA_JSON = 'frame_data.json'
EVENT_DATA_JSON = 'event_data.json'
PLAYER_STATS_JSON = 'player_stats.json'
MATCH_SUMMARY_JSON = 'match_summary.json'
PASS_NETWORK_JSON = 'pass_network.json'


# ==================== VISUALIZATION CONFIG ====================

VIS_ENABLED = True
VIS_OUTPUT_DIR = 'visualizations'
VIS_SAVE_INTERVAL = 10  # Save every N frames
VIS_ANNOTATE_TRACKS = True
VIS_ANNOTATE_GRID = True
VIS_ANNOTATE_EVENTS = True


# ==================== LOGGING CONFIG ====================

LOG_LEVEL = 'INFO'
LOG_FILE = 'pipeline.log'
LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'


# ==================== PERFORMANCE CONFIG ====================

BATCH_PROCESSING = False  # Process frames one at a time for MVP
NUM_WORKERS = 4  # For data loading
DEVICE = 'cuda'  # or 'cpu'


# ==================== GOOGLE DRIVE CONFIG ====================

DRIVE_CREDENTIALS_PATH = 'credentials.json'
DRIVE_TOKEN_PATH = 'token.json'
DRIVE_API_SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
DRIVE_MAX_RETRIES = 3
DRIVE_RETRY_DELAY = 2.0


# ==================== ERROR HANDLING CONFIG ====================

MAX_INVALID_FRAMES = 50  # Consecutive invalid frames before stopping
MAX_HOMOGRAPHY_FAILURES = 10  # Consecutive H failures before using default
ALLOW_DEGRADED_MODE = True  # Continue processing with reduced functionality


if __name__ == "__main__":
    print("✅ Enhanced configuration loaded")
    print(f"📐 Pitch: {PITCH_LENGTH}m × {PITCH_WIDTH}m")
    print(f"🔲 Grid: {GRID_COLS}×{GRID_ROWS} ({CELL_WIDTH:.2f}m × {CELL_HEIGHT:.2f}m cells)")
    print(f"🎯 Detection threshold: {YOLO_CONFIDENCE_THRESHOLD}")
    print(f"🏃 Tracking: ByteTrack with max age {TRACK_MAX_AGE} frames")
    print(f"⚽ Ball tracking: max lost {BALL_MAX_LOST_FRAMES} frames")
    print(f"📊 xT grid: {XT_GRID_ROWS}×{XT_GRID_COLS}")
