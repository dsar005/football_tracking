# ⚽ Football Player Tracking System

A computer vision project for football match player localization using YOLOv8 and Google Drive API. This system automatically detects players in football match screenshots and maps them to a 16×16 grid for analysis.

## 🎯 Project Overview

This system processes football match screenshots (taken every 1 second) stored in Google Drive, detects players using YOLOv8, and maps each detected player to corresponding grid cells for spatial analysis.

### Key Features

- **🔗 Google Drive Integration**: Automatically reads images from Google Drive folders
- **🤖 YOLOv8 Detection**: State-of-the-art player detection using Ultralytics YOLOv8
- **📊 Grid Mapping**: Maps players to a 16×16 grid system for field analysis
- **📈 Visualization**: Creates heatmaps and annotated frames
- **💾 Multiple Output Formats**: Saves results in CSV, JSON, and visual formats
- **⚡ Efficient Processing**: Supports both streaming and local processing modes

## 📁 Project Structure

```
football_tracking/
│
├── frames/                # Downloaded frames from Google Drive
├── results/               # Detection results and visualizations
│
├── main.py                # Main orchestration script
├── detector.py            # YOLOv8 model loading and detection logic
├── grid_mapper.py         # Grid creation and coordinate mapping
├── drive_loader.py        # Google Drive API integration
├── config.py              # Configuration constants and settings
├── requirements.txt       # Project dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd football_tracking

# Install dependencies
pip install -r requirements.txt
```

### 2. Google Drive Setup

#### Option A: OAuth2 (Recommended for personal use)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing one
3. Enable Google Drive API
4. Create credentials (OAuth 2.0 Client ID)
5. Download the `credentials.json` file
6. Place it in your project directory

#### Option B: Service Account (For production/server use)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a service account
3. Download the service account key (JSON)
4. Share your Google Drive folder with the service account email
5. Use `--service-account` flag when running

### 3. Get Your Drive Folder ID

1. Open Google Drive in browser
2. Navigate to your folder with football frames
3. Copy the folder ID from the URL (after `/folders/`)

Example URL: `https://drive.google.com/drive/folders/1ABC123DEF456GHI789JKL`
Folder ID: `1ABC123DEF456GHI789JKL`

### 4. Run the System

```bash
# Basic usage
python main.py --folder-id YOUR_DRIVE_FOLDER_ID --credentials credentials.json

# With custom settings
python main.py \
    --folder-id YOUR_DRIVE_FOLDER_ID \
    --credentials credentials.json \
    --model yolov8s.pt \
    --confidence 0.6 \
    --max-frames 50
```

## 📋 Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--folder-id` | Google Drive folder ID (required) | - |
| `--credentials` | Path to Google API credentials | `credentials.json` |
| `--service-account` | Use service account authentication | `False` |
| `--max-frames` | Maximum number of frames to process | All frames |
| `--model` | YOLOv8 model to use | `yolov8n.pt` |
| `--confidence` | Confidence threshold (0-1) | `0.5` |
| `--output-dir` | Output directory for results | `results` |
| `--frames-dir` | Directory for downloaded frames | `frames` |
| `--no-visualizations` | Skip saving visualization images | `False` |
| `--save-frames` | Save frames locally during processing | `False` |
| `--local-only` | Process only local frames (skip Drive) | `False` |
| `--setup-credentials` | Show credentials setup instructions | `False` |

## 🎛️ Configuration

### YOLOv8 Models

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| `yolov8n.pt` | ⚡⚡⚡ | ⭐⭐ | Real-time processing |
| `yolov8s.pt` | ⚡⚡ | ⭐⭐⭐ | Balanced performance |
| `yolov8m.pt` | ⚡ | ⭐⭐⭐⭐ | High accuracy |
| `yolov8l.pt` | 🐌 | ⭐⭐⭐⭐⭐ | Best accuracy |

### Grid System

- **Frame Resolution**: 1280×720 pixels
- **Grid Size**: 16×16 cells
- **Cell Size**: 80×45 pixels each
- **Coordinate System**: (0,0) at top-left, (15,15) at bottom-right

## 📊 Output Files

### Results Directory Structure

```
results/
├── detection_results.csv      # Detailed detection data
├── detection_results.json     # Complete results with metadata
├── summary_report.txt         # Human-readable summary
├── player_heatmap.png         # Visual heatmap of player positions
└── vis_frame_XXXX.jpg         # Annotated frame visualizations
```

### CSV Output Format

| Column | Description |
|--------|-------------|
| `frame` | Frame number |
| `frame_name` | Frame filename |
| `player_id` | Player ID within frame |
| `grid_x` | Grid column (0-15) |
| `grid_y` | Grid row (0-15) |
| `x_center` | Pixel X coordinate of player center |
| `y_center` | Pixel Y coordinate of player center |
| `width` | Bounding box width |
| `height` | Bounding box height |
| `confidence` | Detection confidence (0-1) |
| `class_name` | Detected class (usually "person") |
| `area` | Bounding box area in pixels |

## 🔧 Advanced Usage

### Processing Modes

```bash
# Stream processing (memory efficient)
python main.py --folder-id YOUR_ID --credentials creds.json

# Download then process (better for multiple runs)
python main.py --folder-id YOUR_ID --credentials creds.json --save-frames

# Process existing local frames only
python main.py --folder-id YOUR_ID --credentials creds.json --local-only
```

### Batch Processing Script

```python
from main import FootballTracker

# Initialize tracker
tracker = FootballTracker(
    drive_folder_id="your_folder_id",
    credentials_path="credentials.json",
    model_name="yolov8s.pt",
    confidence_threshold=0.6
)

# Process frames
stats = tracker.process_from_drive_streaming(max_frames=100)

# Save results
tracker.save_results_csv()
tracker.save_results_json()
tracker.create_heatmap_visualization()
```

### Custom Configuration

Modify `config.py` to customize:

- Grid dimensions
- Detection thresholds
- Output formats
- Visualization settings
- Processing parameters

## 📈 Performance Tips

### For Speed
- Use `yolov8n.pt` model
- Set higher confidence threshold (0.7+)
- Use `--no-visualizations`
- Process fewer frames with `--max-frames`

### For Accuracy
- Use `yolov8m.pt` or `yolov8l.pt` model
- Set lower confidence threshold (0.3-0.5)
- Enable all visualizations
- Use service account for stable API access

### Memory Management
- Use streaming mode (default)
- Don't save frames unless needed
- Process in smaller batches for large datasets

## 🔧 Troubleshooting

### Common Issues

#### 1. "Credentials file not found"
```bash
# Show setup instructions
python main.py --setup-credentials
```

#### 2. "No images found in Drive folder"
- Check folder ID is correct
- Ensure folder contains image files (.jpg, .png, etc.)
- Verify Google Drive permissions

#### 3. "YOLOv8 model download failing"
- Check internet connection
- The model will download automatically on first run
- Models are cached in `~/.ultralytics/`

#### 4. "Out of memory errors"
- Use streaming mode (default)
- Reduce `--max-frames`
- Use smaller model (`yolov8n.pt`)

#### 5. "API quota exceeded"
- Implement delays between requests
- Use service account for higher quotas
- Process in smaller batches

### Performance Issues

```bash
# Test with small batch first
python main.py --folder-id YOUR_ID --max-frames 10

# Use fastest settings
python main.py --folder-id YOUR_ID --model yolov8n.pt --confidence 0.7 --no-visualizations
```

## 🏗️ System Architecture

### Component Overview

```
Google Drive → DriveLoader → PlayerDetector → GridMapper → Results
      ↓             ↓              ↓            ↓          ↓
   Images      Downloaded      Detected    Grid Mapped   CSV/JSON
              or Streamed      Players     Coordinates   Heatmaps
```

### Key Classes

- **`DriveLoader`**: Google Drive API integration
- **`PlayerDetector`**: YOLOv8 inference wrapper
- **`GridMapper`**: Coordinate transformation and visualization
- **`FootballTracker`**: Main orchestration class

## 🚀 Future Enhancements

### Planned Features (Steps 5+)

1. **Player Tracking**: Track individual players across frames
2. **Team Classification**: Distinguish between team players
3. **Movement Analysis**: Calculate player velocities and trajectories
4. **Formation Detection**: Identify team formations
5. **Event Detection**: Detect goals, fouls, and other events
6. **Real-time Processing**: Live match analysis
7. **3D Field Mapping**: Camera calibration and 3D position estimation

### Contributing

This is the foundation system (Steps 1-4). The modular design makes it easy to extend with additional features. Key extension points:

- Add new detection classes in `detector.py`
- Modify grid systems in `grid_mapper.py` 
- Add new output formats in `main.py`
- Enhance visualizations throughout

## 📄 Dependencies

### Core Dependencies
- `ultralytics>=8.0.0` - YOLOv8 models
- `opencv-python>=4.8.0` - Computer vision
- `numpy>=1.24.0` - Numerical computations
- `google-auth>=2.17.0` - Google API authentication
- `google-api-python-client>=2.88.0` - Google Drive API

### Optional Dependencies
- `tqdm>=4.65.0` - Progress bars
- `pandas>=2.0.0` - Data manipulation
- `matplotlib>=3.5.0` - Plotting and visualization

## 📝 License

This project is open source. Feel free to modify and extend for your needs.

## 🆘 Support

For issues and questions:

1. Check the troubleshooting section above
2. Review the configuration in `config.py`
3. Test with small batches first
4. Enable detailed logging for debugging

## 🎯 Example Results

After processing, you'll get:

- **Detection Results**: Precise player coordinates and grid positions
- **Heatmaps**: Visual representation of player density across the field
- **Annotated Frames**: Original frames with detection overlays
- **Statistics**: Processing summaries and performance metrics

The system is designed to be production-ready and easily extensible for advanced football analytics applications.