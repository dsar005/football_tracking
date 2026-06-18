# ⚽ Football Tracking System - Complete MVP

> **Production-ready computer vision pipeline for football match analysis from sequential screenshots**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-brightgreen.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 Overview

A complete end-to-end system that processes **sequential football match screenshots** (no video required) to generate:

- ✅ **Player & ball tracking** with persistent IDs (ByteTrack + Kalman filters)
- ✅ **Event detection** - passes, shots, goals, assists with rule-based logic
- ✅ **Tactical analytics** - pitch control (Voronoi), formations, xT, pass networks
- ✅ **Fixed 16×16 grid mapping** + 105m×68m world coordinates
- ✅ **Structured JSON outputs** (5 schemas) for ML/dashboards

### Key Features

🎥 **Works with screenshots** - No need for video files  
🧠 **Deep learning detection** - YOLOv8 for players & ball  
🎯 **Multi-object tracking** - ByteTrack with Kalman filtering  
👤 **ReID support** - OSNet for persistent player IDs  
⚽ **Event detection** - Automatic pass, shot, goal, assist detection  
📊 **Tactical analytics** - Formations, pitch control, xT values  
📈 **JSON outputs** - Ready for ML pipelines and dashboards  

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended, 8GB+ VRAM)
- ~10GB disk space for dependencies

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/football-tracking.git
cd football-tracking

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download YOLO model
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt
# Or use: curl -L -o yolov8x.pt https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt
```

### Verify Installation

```bash
python test_mvp_setup.py
```

### Run Pipeline

```bash
# Process video file
python main_mvp.py --source path/to/video.mp4 --output results

# Process frame directory
python main_mvp.py --source frames/ --output results --max-frames 500

# With all features enabled
python main_mvp.py --source video.mp4 --output results --use-reid --save-vis
```

---

## 📁 Project Structure

```
football-tracking/
├── config_enhanced.py          # System configuration
├── detector.py                 # YOLOv8 detection + team classification
├── pitch_mapper.py             # Homography & coordinate mapping
├── tracker.py                  # ByteTrack + Kalman filtering
├── reid_extractor.py           # OSNet ReID for ID persistence
├── event_detector.py           # Pass/shot/goal/assist detection
├── tactical_analytics.py       # Voronoi, formations, xT, networks
├── schemas.py                  # JSON output formatters
├── main_mvp.py                 # Complete pipeline orchestration
├── requirements.txt            # Python dependencies
├── test_mvp_setup.py          # Installation verification
├── QUICKSTART.md              # Quick start guide
├── README_MVP.md              # Complete implementation guide
└── MVP_COMPLETE.md            # Deliverables summary
```

---

## 🎬 Pipeline Architecture

```
Input: Sequential Screenshots (4 FPS)
    ↓
[YOLOv8 Detector] → Players + Ball + Teams
    ↓
[Pitch Mapper] → Homography + World Coordinates
    ↓
[ByteTrack Tracker] → Multi-Object Tracking + Kalman Filter
    ↓
[ReID] → ID Persistence (optional)
    ↓
[Event Detector] → Passes/Shots/Goals/Assists
    ↓
[Tactical Analyzer] → Pitch Control/Formations/xT
    ↓
[Schema Exporter] → 5 JSON Files
    ↓
Output: Structured Match Data
```

---

## 📊 Output Formats

### 1. Frame Data (`frame_data.json`)
Per-frame tracking with positions, velocities, and grid coordinates:
```json
{
  "frame_id": 1,
  "timestamp": 0.0,
  "players": [
    {
      "track_id": 1,
      "team": 0,
      "position_world": {"x": 20.5, "y": 34.0},
      "position_grid": {"row": 5, "col": 3},
      "velocity": {"vx": 1.5, "vy": 0.2}
    }
  ],
  "ball": {...},
  "pitch_control": {...}
}
```

### 2. Event Data (`event_data.json`)
All detected events with metadata:
```json
{
  "event_type": "pass",
  "passer": {"player_id": 1, "team": 0},
  "receiver": {"player_id": 2, "team": 0},
  "distance_meters": 20.6,
  "successful": true,
  "xt_gain": 0.05
}
```

### 3. Player Stats (`player_stats.json`)
Aggregated player statistics:
```json
{
  "player_id": 1,
  "distance_covered_meters": 8450.3,
  "average_speed_ms": 2.1,
  "passes_made": 45,
  "shots": 3
}
```

### 4. Match Summary (`match_summary.json`)
High-level match metrics

### 5. Pass Networks (`pass_networks.json`)
Team pass graphs with nodes and edges

---

## ⚙️ Configuration

Edit `config_enhanced.py` to adjust system parameters:

```python
# Detection thresholds
YOLO_CONFIDENCE_THRESHOLD = 0.35
BALL_CONFIDENCE_THRESHOLD = 0.20

# Tracking parameters
TRACK_MAX_AGE = 30              # Keep lost tracks for 7.5s
TRACK_HIGH_THRESH = 0.50
TRACK_LOW_THRESH = 0.30

# Event detection
PASS_MIN_DISTANCE = 3.0         # meters
SHOT_MIN_VELOCITY = 8.0         # m/s
SHOT_MAX_ANGLE = 45.0           # degrees

# Pitch mapping
PITCH_LENGTH = 105.0            # meters
PITCH_WIDTH = 68.0              # meters
GRID_ROWS = 16                  # Fixed grid size
GRID_COLS = 16
```

---

## 📈 Performance

### Speed (RTX 3090)
- **YOLOv8x:** ~70ms per frame → 14 FPS processing
- **Full pipeline:** 70-100ms per frame
- **Match half (10,800 frames @ 4 FPS):** 12-15 minutes

### Quality Metrics (Target)
- Player detection recall: ≥70%
- Tracking ID consistency: ≥80%
- Pass detection precision: ≥60%
- Event detection recall: ≥75%
- Homography success rate: ≥95%

---

## 🧪 Testing

Run the verification script to check your installation:

```bash
python test_mvp_setup.py
```

This will test:
- ✅ Module imports (torch, ultralytics, filterpy, etc.)
- ✅ GPU availability (CUDA detection)
- ✅ YOLO model loading
- ✅ Module functionality

---

## 🛠️ Technical Details

### Detection
- **YOLOv8x** for player detection (COCO person class)
- **Sports ball detection** with lower confidence threshold
- **Team classification** using K-Means jersey color clustering
- **Referee filtering** based on position and appearance

### Tracking
- **ByteTrack** two-stage association (high-conf → low-conf)
- **Kalman filters:** 7-state for players, 6-state for ball
- **Track management:** Tentative → confirmed → lost lifecycle
- **Optional ReID:** OSNet embeddings for ID persistence

### Spatial Mapping
- **RANSAC-based homography** estimation
- **Temporal smoothing** (average last 3 frames)
- **Pixel → world transformation** (105m×68m pitch)
- **Fixed 16×16 grid** mapping (6.5625m × 4.25m cells)

### Event Detection
- **Possession:** 2.5m threshold, 3-frame stability
- **Passes:** Distance (3-25m), velocity (>3 m/s)
- **Shots:** Velocity (>8 m/s), angle (<45°), distance (<35m)
- **Goals:** Goal-line crossing with interpolation
- **Assists:** Last pass before goal within 10s

### Tactical Analytics
- **Voronoi pitch control:** Per-team control percentage
- **Formation detection:** Convex hull + K-Means clustering
- **Expected Threat (xT):** Pre-computed 12×8 grid
- **Pass networks:** Adjacency matrix + centrality metrics

---

## 📚 Documentation

- **[QUICKSTART.md](QUICKSTART.md)** - Quick start in 3 steps
- **[README_MVP.md](README_MVP.md)** - Complete implementation guide
- **[MVP_COMPLETE.md](MVP_COMPLETE.md)** - Full deliverables summary
- **Code docstrings** - Detailed API documentation in each module

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup

```bash
# Install dev dependencies
pip install -r requirements.txt

# Run tests
python test_mvp_setup.py

# Test individual modules
python tracker.py
python event_detector.py
python tactical_analytics.py
```

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **YOLOv8** by [Ultralytics](https://github.com/ultralytics/ultralytics)
- **ByteTrack** by [Yifu Zhang et al.](https://github.com/ifzhang/ByteTrack)
- **OSNet** by [Kaiyang Zhou et al.](https://github.com/KaiyangZhou/deep-person-reid)
- **FilterPy** for Kalman filter implementation

---

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

## 🗺️ Roadmap

- [ ] Fine-tune YOLOv9 on football dataset
- [ ] Add deep pitch segmentation
- [ ] Build visualization dashboard (Streamlit)
- [ ] Implement real-time streaming support
- [ ] Add cloud batch processing
- [ ] Train custom event detection models

---

**Built with ❤️ for football analytics**
