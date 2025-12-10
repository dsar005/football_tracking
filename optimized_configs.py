# Optimized Football Player Detection Configuration
# Copy these settings or use them as command line arguments

# MAXIMUM DETECTION SETUP
MAX_DETECTION = {
    'model': 'yolov8m.pt',
    'confidence': 0.15,
    'description': 'Detects maximum number of players, including distant ones'
}

# BALANCED DETECTION SETUP  
BALANCED_DETECTION = {
    'model': 'yolov8s.pt',
    'confidence': 0.25,
    'description': 'Good balance of speed and accuracy for general use'
}

# FAST DETECTION SETUP
FAST_DETECTION = {
    'model': 'yolov8n.pt', 
    'confidence': 0.3,
    'description': 'Fastest processing, may miss some distant players'
}

# COMMAND LINE EXAMPLES:

# Test run (5 frames):
# python main.py --folder-id YOUR_ID --max-frames 5 --model yolov8s.pt --confidence 0.2

# Maximum detection:
# python main.py --folder-id YOUR_ID --model yolov8m.pt --confidence 0.15

# Balanced processing:
# python main.py --folder-id YOUR_ID --model yolov8s.pt --confidence 0.25

# Fast processing:
# python main.py --folder-id YOUR_ID --model yolov8n.pt --confidence 0.3 --no-visualizations
