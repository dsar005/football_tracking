# Football Tracking System - MVP Implementation Guide

**Complete computer vision pipeline for football match analysis from sequential screenshots**

---

## 🎯 System Overview

This system processes sequential football match screenshots (no video required) to generate:
- ✅ Player & ball tracking with persistent IDs
- ✅ Event detection (passes, shots, goals, assists)
- ✅ Tactical analytics (pitch control, formations, xT, pass networks)
- ✅ Fixed 16×16 grid mapping + 105m×68m world coordinates
- ✅ Structured JSON outputs for ML/dashboards

---

## 📋 MVP Checklist Progress

### Phase 1: Setup (Complete These First)

- [ ] **1. Install Python 3.10+** and verify GPU availability
- [ ] **2. Install dependencies:**
  ```powershell
  pip install -r requirements.txt
  ```
- [ ] **3. Download model weights:**
  - YOLOv8x: https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt
  - Place in `models/yolov8x.pt`
  - (OSNet ReID will be added later for tracking improvements)

- [ ] **4. Configure Google Drive API:**
  - Get `credentials.json` from Google Cloud Console
  - Place in project root
  - First run will create `token.json`

- [ ] **5. Test GPU:**
  ```powershell
  python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
  ```

### Phase 2: Core Modules (Implementation Order)

**Already Created:**
- ✅ `requirements.txt` - All dependencies
- ✅ `config_enhanced.py` - Complete configuration
- ✅ `pitch_mapper.py` - Homography & coordinate mapping

**To Create Next:**

- [ ] **6. `tracker.py`** - ByteTrack + Kalman filtering
  - Player tracking with persistent IDs
  - Ball tracking with acceleration model
  
- [ ] **7. `reid_extractor.py`** - OSNet ReID for ID persistence
  - Embedding extraction
  - Player gallery management
  
- [ ] **8. `event_detector.py`** - Event detection logic
  - Pass detection (Section 4 logic)
  - Shot, goal, assist detection
  
- [ ] **9. `tactical_analytics.py`** - Advanced metrics
  - Voronoi pitch control
  - Formation detection
  - xT calculator
  - Pass network builder
  
- [ ] **10. `schemas.py`** - JSON output formatters
  - All 5 schema types (Section 5)
  - Validation functions

- [ ] **11. Update `detector.py`** - Team classification
  - Add ball detection
  - Referee filtering
  - Jersey color clustering

- [ ] **12. Update `main.py`** - Complete pipeline orchestration
  - Drive fetch → Detect → Track → Events → Analytics → Output

### Phase 3: MVP Test Run

- [ ] **13. Prepare test data:**
  - Upload 100-500 screenshots to Google Drive folder
  - Note folder ID from URL

- [ ] **14. Run MVP pipeline:**
  ```powershell
  python main.py --folder-id YOUR_FOLDER_ID --max-frames 500
  ```

- [ ] **15. Verify outputs:**
  - Check `results/frame_data.json`
  - Check `results/event_data.json`
  - Check `results/match_summary.json`

---

## 🚀 Quick Start (After Setup)

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Run on Google Drive folder
python main.py --folder-id 1abc... --credentials credentials.json

# Process local frames
python main.py --local --frames-dir frames/

# Run with visualization
python main.py --folder-id 1abc... --save-vis
```

---

## 📁 Project Structure

```
football_tracking/
├── config_enhanced.py          # ✅ Complete configuration
├── pitch_mapper.py             # ✅ Homography & grid mapping
├── tracker.py                  # ⏳ ByteTrack implementation
├── reid_extractor.py           # ⏳ OSNet ReID
├── event_detector.py           # ⏳ Pass/shot/goal detection
├── tactical_analytics.py       # ⏳ Pitch control, formations
├── schemas.py                  # ⏳ JSON formatters
├── detector.py                 # 🔄 Update with team classification
├── main.py                     # 🔄 Refactor for complete pipeline
├── drive_loader.py             # ✅ (Already exists)
├── grid_mapper.py              # ✅ (Superseded by pitch_mapper.py)
├── models/
│   └── yolov8x.pt             # Download this
├── requirements.txt            # ✅ Updated
└── README_MVP.md              # This file
```

---

## 🔧 Implementation Notes

### Critical Design Decisions

1. **Fixed 16×16 Grid:** Never changes across frames (consistent spatial reference)
2. **4 FPS Processing:** Assumes ~0.25s between frames (adjust if different)
3. **ByteTrack:** Handles sparse frames better than DeepSORT for sequential images
4. **Homography Smoothing:** Temporal averaging over 3 frames for stability
5. **Event Detection:** Rule-based logic (Section 4) with precise thresholds

### Key Thresholds (config_enhanced.py)

```python
YOLO_CONFIDENCE_THRESHOLD = 0.35       # Player detection
BALL_CONFIDENCE_THRESHOLD = 0.20       # Ball detection (lower)
TRACK_MAX_AGE = 30                     # Keep lost tracks ~7.5s
POSSESSION_THRESHOLD = 2.5             # meters to ball
PASS_MIN_DISTANCE = 3.0                # meters
SHOT_MIN_VELOCITY = 8.0                # m/s
```

### Performance Targets (RTX 3090)

- **Processing speed:** ~70ms per frame → 14 FPS processing (3.5× real-time for 4 FPS input)
- **Match half (45min):** 10,800 frames → 12-15 minutes processing
- **Memory:** ~8-10GB GPU VRAM, ~12GB system RAM

---

## 🐛 Troubleshooting

### Common Issues

**1. GPU not detected:**
```powershell
# Reinstall PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**2. Google Drive quota exceeded:**
- Cache all frames locally first
- Use `--local` mode after initial download

**3. Homography fails frequently:**
- Check pitch visibility in screenshots
- Adjust `HOMOGRAPHY_RANSAC_THRESHOLD` in config
- System falls back to temporal smoothing automatically

**4. Too many ID switches:**
- Fine-tune ByteTrack parameters
- Add OSNet ReID (improves by ~40%)

**5. Ball detection poor:**
- Lower `BALL_CONFIDENCE_THRESHOLD` to 0.15
- Check ball is visible (not occluded)
- Consider fine-tuning YOLO on football-specific dataset

---

## 📊 Expected MVP Results

After processing 1 match half (10,800 frames):

**Outputs Generated:**
- `frame_data.json` (~50MB) - Per-frame tracking data
- `event_data.json` (~5MB) - All detected events
- `player_stats.json` (~2MB) - Per-player aggregates
- `match_summary.json` (~100KB) - High-level metrics
- `pass_network.json` (~500KB) - Team pass networks

**Quality Metrics (Target):**
- Player detection recall: ≥70%
- Tracking ID consistency: ≥80%
- Pass detection precision: ≥60%
- Event detection recall: ≥75%
- Homography success rate: ≥95%

---

## 🎓 Next Steps After MVP

1. **Fine-tune YOLOv9** on football dataset (+10% accuracy)
2. **Add OSNet ReID** for better ID persistence
3. **Implement deep pitch segmentation** (replace classical CV)
4. **Train custom xT model** on real match data
5. **Add visualization dashboard** (Streamlit/Dash)
6. **Scale to cloud** (AWS/GCP batch processing)

---

## 📚 Reference Documentation

- **Complete Blueprint:** See conversation history for Sections 1-12
- **Event Detection Logic:** Section 4 (pseudocode-level rules)
- **JSON Schemas:** Section 5 (all output formats)
- **Model Justification:** Section 6 (why YOLOv9/ByteTrack/OSNet)
- **Training Strategy:** Section 7 (fine-tuning guides)
- **Error Handling:** Section 8 (failure modes & recovery)

---

## 📞 Support & Contribution

For issues or improvements:
1. Check troubleshooting section above
2. Review configuration in `config_enhanced.py`
3. Enable debug logging: `LOG_LEVEL = 'DEBUG'` in config
4. Test individual modules (each has `if __name__ == "__main__"` test)

---

**🎉 You're ready to build the MVP! Start with Phase 1 setup, then implement Phase 2 modules in order.**

**Current Status:** Core infrastructure complete (config + pitch mapping). Next: Implement tracking, events, analytics, and pipeline orchestration.
