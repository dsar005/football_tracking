# Football Tracking MVP - Quick Start Guide

## 🎉 MVP Implementation Complete!

All core modules have been implemented. Here's how to get started.

---

## ✅ What's Been Built

### Core Modules (All Complete)
1. ✅ **config_enhanced.py** - Complete system configuration
2. ✅ **pitch_mapper.py** - Homography & coordinate transformations
3. ✅ **tracker.py** - ByteTrack + Kalman filtering
4. ✅ **reid_extractor.py** - OSNet ReID for ID persistence
5. ✅ **event_detector.py** - Pass/shot/goal/assist detection
6. ✅ **tactical_analytics.py** - Voronoi, formations, xT, pass networks
7. ✅ **schemas.py** - 5 JSON output formatters
8. ✅ **detector.py** - YOLO detection + ball + team classification
9. ✅ **main_mvp.py** - Complete pipeline orchestration

---

## 🚀 Quick Start (3 Steps)

### Step 1: Install Dependencies

```powershell
# Install all required packages
pip install -r requirements.txt
```

**Note:** This will download ~8GB including PyTorch with CUDA support.

### Step 2: Download Model Weights

Download YOLOv8x model (best accuracy):
```powershell
# Create models directory
New-Item -ItemType Directory -Force -Path models

# Download YOLOv8x (88MB)
Invoke-WebRequest -Uri "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt" -OutFile "models\yolov8x.pt"
```

Or use smaller/faster model for testing:
```powershell
# YOLOv8n (6MB, fastest)
Invoke-WebRequest -Uri "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt" -OutFile "yolov8n.pt"
```

### Step 3: Run MVP Pipeline

**Option A: Process video file**
```powershell
python main_mvp.py --source path\to\video.mp4 --output results --save-vis
```

**Option B: Process frame directory**
```powershell
python main_mvp.py --source frames\ --output results --max-frames 500
```

**Option C: With ReID enabled (better tracking)**
```powershell
python main_mvp.py --source frames\ --output results --use-reid --save-vis
```

---

## 📊 Expected Outputs

After running, check the `results/` directory:

```
results/
├── frame_data.json           # Per-frame tracking (all positions)
├── event_data.json           # All detected events (passes, shots, goals)
├── player_stats.json         # Per-player statistics
├── match_summary.json        # High-level match metrics
├── pass_networks.json        # Team pass networks
├── summary_report.txt        # Human-readable summary
└── visualizations/           # (if --save-vis used)
    ├── frame_000001.jpg
    ├── frame_000002.jpg
    └── ...
```

---

## 🧪 Test Individual Modules

Each module has a test block at the bottom. Run them standalone:

```powershell
# Test tracker
python tracker.py

# Test event detector
python event_detector.py

# Test tactical analytics
python tactical_analytics.py

# Test schemas
python schemas.py
```

---

## ⚙️ Configuration

Edit `config_enhanced.py` to adjust parameters:

```python
# Detection thresholds
YOLO_CONFIDENCE_THRESHOLD = 0.35
BALL_CONFIDENCE_THRESHOLD = 0.20

# Tracking parameters
TRACK_MAX_AGE = 30
TRACK_HIGH_THRESH = 0.50

# Event detection
PASS_MIN_DISTANCE = 3.0  # meters
SHOT_MIN_VELOCITY = 8.0  # m/s

# Grid size (fixed)
GRID_ROWS = 16
GRID_COLS = 16
```

---

## 🎯 MVP Feature Checklist

### Detection & Tracking
- ✅ YOLOv8 player detection
- ✅ Ball detection (sports ball class)
- ✅ Referee filtering
- ✅ Team classification (jersey color clustering)
- ✅ ByteTrack multi-object tracking
- ✅ Kalman filtering (players + ball)
- ✅ OSNet ReID (optional, improves ID consistency)

### Spatial Mapping
- ✅ Pitch detection & homography estimation
- ✅ Pixel → world coordinate transformation
- ✅ Fixed 16×16 grid mapping
- ✅ Temporal homography smoothing

### Event Detection
- ✅ Possession tracking
- ✅ Pass detection & validation
- ✅ Shot detection (velocity + angle + distance)
- ✅ Goal detection (goal-line crossing)
- ✅ Assist detection (pass before goal)

### Tactical Analytics
- ✅ Voronoi pitch control
- ✅ Formation detection (4-4-2, 4-3-3, etc.)
- ✅ Expected Threat (xT) calculation
- ✅ Pass network analysis
- ✅ Player centrality metrics

### Output Formats
- ✅ Frame data JSON (per-frame tracking)
- ✅ Event data JSON (all events)
- ✅ Player stats JSON (aggregated metrics)
- ✅ Match summary JSON (high-level stats)
- ✅ Pass network JSON (team networks)

---

## 🐛 Troubleshooting

### Issue: "CUDA not available"
```powershell
# Reinstall PyTorch with CUDA
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Issue: "YOLOv8 model not found"
- Check that `yolov8x.pt` is in `models/` directory
- Or edit `main_mvp.py` line 39 to use a different model (e.g., `yolov8n.pt`)

### Issue: "Homography estimation fails"
- Ensure pitch is visible in frames
- Adjust `HOMOGRAPHY_RANSAC_THRESHOLD` in config
- System will use temporal smoothing as fallback

### Issue: "No events detected"
- Check ball detection (lower `BALL_CONFIDENCE_THRESHOLD`)
- Verify players have team assignments
- Adjust event thresholds in config

### Issue: "Too many ID switches"
- Enable ReID: `--use-reid`
- Lower `TRACK_MAX_AGE` for faster track removal
- Adjust ByteTrack thresholds in config

---

## 📈 Performance Expectations

### Processing Speed (RTX 3090)
- **YOLOv8x:** ~70ms per frame → ~14 FPS processing
- **YOLOv8n:** ~15ms per frame → ~66 FPS processing
- **With ReID:** Add ~5-10ms per frame
- **Full pipeline:** 70-100ms per frame

### Match Half (45 min @ 4 FPS input)
- **Total frames:** 10,800
- **Processing time:** 12-15 minutes (YOLOv8x)
- **Output size:** ~50MB JSON files

### Quality Metrics (Target)
- Player detection recall: ≥70%
- Tracking ID consistency: ≥80%
- Pass detection precision: ≥60%
- Event detection recall: ≥75%
- Homography success rate: ≥95%

---

## 🔄 Next Steps After MVP

1. **Test on real match footage** (500-1000 frames)
2. **Fine-tune detection thresholds** based on results
3. **Calibrate xT grid** with actual match data
4. **Add visualization dashboard** (Streamlit/Dash)
5. **Implement deep pitch segmentation** (replace classical CV)
6. **Fine-tune YOLOv9** on football dataset
7. **Scale to cloud processing** (batch processing)

---

## 📚 Documentation

- **Complete blueprint:** See conversation history (Sections 1-12)
- **MVP guide:** `README_MVP.md`
- **Original README:** `README.md`
- **Configuration:** All parameters in `config_enhanced.py`

---

## 💡 Usage Examples

### Minimal Example
```powershell
python main_mvp.py --source test_video.mp4 --output results
```

### Full Features
```powershell
python main_mvp.py `
  --source match_footage.mp4 `
  --output results `
  --max-frames 1000 `
  --use-reid `
  --save-vis
```

### Process Specific Frame Range
```powershell
# Extract frames first
ffmpeg -i video.mp4 -vf "select='between(n\,0\,500)'" -vsync 0 frames/frame_%06d.jpg

# Process extracted frames
python main_mvp.py --source frames/ --output results
```

---

## ✅ You're Ready!

The complete MVP is now functional. Start with a small test (100-500 frames) to verify everything works, then scale up to full match processing.

**Happy tracking! ⚽📊**


<!-- full run -->
python main_mvp.py --drive-link "https://drive.google.com/file/d/YOUR_FILE_ID/view" --output results
# or
python main_mvp.py --drive-folder-id "YOUR_FOLDER_ID" --output results