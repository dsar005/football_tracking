"""
Configuration constants and settings for the football tracking system.

This module contains all configurable parameters that can be easily modified
to adapt the system for different use cases or to improve performance.
"""

# ==================== FRAME PROCESSING CONFIG ====================

# Standard frame dimensions for processing
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Grid configuration for field division
GRID_COLS = 16
GRID_ROWS = 16

# Image preprocessing settings
SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
IMAGE_QUALITY = 95  # JPEG quality for saved images


# ==================== YOLO DETECTION CONFIG ====================

# Available YOLOv8 models (from fastest to most accurate)
YOLO_MODELS = {
    'nano': 'yolov8n.pt',       # Fastest, least accurate
    'small': 'yolov8s.pt',      # Good balance
    'medium': 'yolov8m.pt',     # Better accuracy
    'large': 'yolov8l.pt',      # High accuracy
    'extra_large': 'yolov8x.pt' # Best accuracy, slowest
}

# Default model for different use cases
DEFAULT_MODEL_FAST = YOLO_MODELS['nano']      # For real-time processing
DEFAULT_MODEL_BALANCED = YOLO_MODELS['small'] # For general use
DEFAULT_MODEL_ACCURATE = YOLO_MODELS['medium'] # For high accuracy needs

# Detection thresholds (optimized for football player detection)
DEFAULT_CONFIDENCE_THRESHOLD = 0.25  # Lower threshold to catch more players
MIN_CONFIDENCE_THRESHOLD = 0.05
MAX_CONFIDENCE_THRESHOLD = 0.95

# Non-Maximum Suppression settings (more permissive for crowded scenes)
DEFAULT_NMS_IOU_THRESHOLD = 0.4  # Lower IOU to allow closer players

# Person class ID in COCO dataset (YOLOv8 uses COCO classes)
PERSON_CLASS_ID = 0

# Bounding box filtering (optimized for football players at various distances)
MIN_BBOX_AREA = 50           # Smaller minimum area to catch distant players
MAX_BBOX_AREA = 80000        # Larger maximum area for close players
MIN_BBOX_WIDTH = 8           # Smaller minimum width for distant players
MIN_BBOX_HEIGHT = 15         # Smaller minimum height for distant players


# ==================== GOOGLE DRIVE CONFIG ====================

# Google Drive API settings
DRIVE_API_SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
DEFAULT_CREDENTIALS_FILE = 'credentials.json'
DEFAULT_TOKEN_FILE = 'token.json'

# Download settings
MAX_CONCURRENT_DOWNLOADS = 5
DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1MB chunks
DOWNLOAD_TIMEOUT = 300  # 5 minutes timeout per file


# ==================== OUTPUT CONFIG ====================

# Directory structure
DEFAULT_FRAMES_DIR = 'frames'
DEFAULT_RESULTS_DIR = 'results'
DEFAULT_VISUALIZATIONS_DIR = 'visualizations'

# File naming patterns
FRAME_NAME_PATTERN = 'frame_{:04d}'
VISUALIZATION_NAME_PATTERN = 'vis_frame_{:04d}'
RESULTS_CSV_NAME = 'detection_results.csv'
RESULTS_JSON_NAME = 'detection_results.json'
SUMMARY_REPORT_NAME = 'summary_report.txt'
HEATMAP_IMAGE_NAME = 'player_heatmap.png'

# Visualization settings
GRID_LINE_COLOR = (128, 128, 128)  # Gray
GRID_LINE_THICKNESS = 1
BBOX_COLOR_PERSON = (0, 255, 0)    # Green for detected persons
BBOX_COLOR_OTHER = (255, 0, 0)     # Blue for other detections
BBOX_THICKNESS = 2
CENTER_POINT_COLOR = (0, 0, 255)   # Red
CENTER_POINT_RADIUS = 5
TEXT_COLOR = (255, 255, 255)       # White
TEXT_FONT = 'cv2.FONT_HERSHEY_SIMPLEX'
TEXT_SCALE = 0.6
TEXT_THICKNESS = 1

# Heatmap visualization
HEATMAP_COLORMAP = 'hot'
HEATMAP_DPI = 300
HEATMAP_FIGURE_SIZE = (12, 8)


# ==================== PROCESSING CONFIG ====================

# Performance settings
DEFAULT_MAX_FRAMES = None  # Process all frames by default
BATCH_SIZE = 10           # For batch processing
PROGRESS_UPDATE_INTERVAL = 10  # Update progress every N frames

# Memory management
MAX_FRAMES_IN_MEMORY = 100  # Maximum frames to keep in memory simultaneously
CLEAR_CACHE_INTERVAL = 50   # Clear cache every N frames

# Processing modes
PROCESSING_MODES = {
    'streaming': 'Process directly from Google Drive without local storage',
    'download': 'Download frames locally then process',
    'local': 'Process existing local frames only'
}

DEFAULT_PROCESSING_MODE = 'streaming'


# ==================== LOGGING CONFIG ====================

# Logging levels
LOG_LEVEL = 'INFO'  # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# Log file settings
ENABLE_FILE_LOGGING = True
LOG_FILE_NAME = 'football_tracking.log'
MAX_LOG_FILE_SIZE = 10 * 1024 * 1024  # 10MB
LOG_BACKUP_COUNT = 5


# ==================== FIELD-SPECIFIC CONFIG ====================

# Football field characteristics (for future enhancements)
FIELD_LENGTH_METERS = 105      # FIFA standard field length
FIELD_WIDTH_METERS = 68        # FIFA standard field width
GOAL_WIDTH_METERS = 7.32       # FIFA standard goal width
GOAL_HEIGHT_METERS = 2.44      # FIFA standard goal height
PENALTY_AREA_LENGTH = 16.5     # Distance from goal line
PENALTY_AREA_WIDTH = 40.3      # Width of penalty area
CENTER_CIRCLE_RADIUS = 9.15    # Radius of center circle

# Camera perspective settings (for future calibration features)
CAMERA_HEIGHT_ESTIMATE = 20    # Estimated camera height in meters
CAMERA_ANGLE_ESTIMATE = 30     # Estimated camera angle in degrees


# ==================== PLAYER TRACKING CONFIG ====================

# Player identification (for future tracking features)
MAX_PLAYERS_PER_TEAM = 11
MAX_TOTAL_PLAYERS = 22
MIN_PLAYER_DISTANCE = 50       # Minimum distance between players (pixels)
PLAYER_TRACKING_THRESHOLD = 0.7  # Confidence for tracking consistency

# Movement detection (for future features)
MIN_MOVEMENT_THRESHOLD = 5     # Minimum pixel movement to consider as motion
MAX_MOVEMENT_THRESHOLD = 200   # Maximum reasonable movement between frames


# ==================== ERROR HANDLING CONFIG ====================

# Retry settings
MAX_RETRIES = 3
RETRY_DELAY = 1.0  # Seconds between retries
EXPONENTIAL_BACKOFF = True

# Error tolerance
MAX_CONSECUTIVE_FAILURES = 10  # Stop processing after N consecutive failures
FAILURE_PERCENTAGE_THRESHOLD = 50  # Stop if more than N% of frames fail


# ==================== VALIDATION CONFIG ====================

# Input validation
MIN_DRIVE_FOLDER_ID_LENGTH = 10
MAX_DRIVE_FOLDER_ID_LENGTH = 100
VALID_MODEL_EXTENSIONS = {'.pt', '.onnx'}

# Output validation
MIN_DETECTIONS_FOR_HEATMAP = 5
MAX_RESULTS_FILE_SIZE = 100 * 1024 * 1024  # 100MB


# ==================== HELPER FUNCTIONS ====================

def get_model_path(model_type: str = 'balanced') -> str:
    """
    Get the path for a YOLOv8 model based on type.
    
    Args:
        model_type: 'fast', 'balanced', or 'accurate'
        
    Returns:
        Model file path
    """
    model_map = {
        'fast': DEFAULT_MODEL_FAST,
        'balanced': DEFAULT_MODEL_BALANCED,
        'accurate': DEFAULT_MODEL_ACCURATE
    }
    return model_map.get(model_type, DEFAULT_MODEL_BALANCED)


def get_processing_config(mode: str = 'balanced') -> dict:
    """
    Get optimized configuration for different processing modes.
    
    Args:
        mode: 'fast', 'balanced', or 'accurate'
        
    Returns:
        Configuration dictionary
    """
    configs = {
        'fast': {
            'model': DEFAULT_MODEL_FAST,
            'confidence_threshold': 0.2,  # Lower threshold for more detections
            'nms_threshold': 0.5,
            'max_frames': 100,
            'save_visualizations': False
        },
        'balanced': {
            'model': DEFAULT_MODEL_BALANCED,
            'confidence_threshold': DEFAULT_CONFIDENCE_THRESHOLD,
            'nms_threshold': DEFAULT_NMS_IOU_THRESHOLD,
            'max_frames': None,
            'save_visualizations': True
        },
        'accurate': {
            'model': DEFAULT_MODEL_ACCURATE,
            'confidence_threshold': 0.15,  # Much lower for maximum detection
            'nms_threshold': 0.3,           # More permissive NMS
            'max_frames': None,
            'save_visualizations': True
        }
    }
    return configs.get(mode, configs['balanced'])


def validate_config() -> bool:
    """
    Validate configuration settings.
    
    Returns:
        True if configuration is valid
    """
    # Validate grid configuration
    if GRID_COLS <= 0 or GRID_ROWS <= 0:
        print("❌ Invalid grid configuration: rows and columns must be positive")
        return False
    
    # Validate frame dimensions
    if FRAME_WIDTH <= 0 or FRAME_HEIGHT <= 0:
        print("❌ Invalid frame dimensions: width and height must be positive")
        return False
    
    # Validate confidence thresholds
    if not (0 <= DEFAULT_CONFIDENCE_THRESHOLD <= 1):
        print("❌ Invalid confidence threshold: must be between 0 and 1")
        return False
    
    print("✅ Configuration validation passed")
    return True


if __name__ == "__main__":
    # Test configuration
    print("🔧 Testing configuration...")
    
    print(f"Grid configuration: {GRID_COLS}x{GRID_ROWS}")
    print(f"Frame dimensions: {FRAME_WIDTH}x{FRAME_HEIGHT}")
    print(f"Cell dimensions: {FRAME_WIDTH/GRID_COLS:.1f}x{FRAME_HEIGHT/GRID_ROWS:.1f}")
    print(f"Default model: {DEFAULT_MODEL_BALANCED}")
    print(f"Confidence threshold: {DEFAULT_CONFIDENCE_THRESHOLD}")
    
    # Test helper functions
    print(f"\nFast model: {get_model_path('fast')}")
    print(f"Balanced config: {get_processing_config('balanced')}")
    
    # Validate configuration
    validate_config()