# Tennis Analysis Project with Shot Detection

A comprehensive tennis analysis system using deep learning and machine learning, now with integrated shot detection capabilities.

## Overview

This project combines multiple computer vision techniques for comprehensive tennis match analysis:
- **Ball Detection**: TrackNet for detecting tennis ball position in each frame
- **Court Detection**: Neural network for detecting 14 key points of the tennis court
- **Bounce Detection**: CatBoostRegressor for predicting ball bounces based on trajectory
- **Person Detection**: Player tracking and positioning
- **Shot Detection**: Kinematic analysis to detect the exact moments when players hit the ball

## Key Features

### Full Pipeline
- **Multi-scene Processing**: Automatically detects and processes different scenes in the video
- **Court Minimap**: Real-time visualization of ball, player, and shot positions on court diagram
- **Integrated Analysis**: Combines ball tracking, court detection, player tracking, bounce detection, and shot detection

### Shot Detection Module
- **Noise Reduction**: Implements both Savitzky-Golay and 1-euro filters for trajectory smoothing
- **Kinematic Analysis**: Calculates velocity, acceleration, and jerk from ball positions
- **Shot Detection**: Identifies shots based on jerk spikes and direction changes
- **Bounce Disambiguation**: Distinguishes between shots and bounces
- **Video Visualization**: Draws shot events on output video with customizable markers
- **Flexible Data Input**: Supports CSV and JSON formats for ball position data

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Main Pipeline Usage

```bash
# Basic usage without shot detection
python main.py --path_input_video input.mp4 \
               --path_output_video output.mp4 \
               --path_ball_track_model path/to/tracknet_model.pth \
               --path_court_model path/to/court_model.pth \
               --path_bounce_model path/to/bounce_model.pkl

# With shot detection enabled
python main.py --path_input_video input.mp4 \
               --path_output_video output.mp4 \
               --path_ball_track_model path/to/tracknet_model.pth \
               --path_court_model path/to/court_model.pth \
               --path_bounce_model path/to/bounce_model.pkl \
               --enable_shot_detection \
               --shot_detection_sensitivity 3.0
```

### Standalone Shot Detection

```bash
# Process a video with existing ball position data
python example_usage.py --video input.mp4 --positions ball_positions.csv --output output_with_shots.mp4

# Run demo with synthetic data
python example_usage.py --demo

# Use 1-euro filter and save shot events
python example_usage.py --video input.mp4 --positions positions.json --use-1euro --save-events shots.json
```

### Python API

```python
from shot_detector import ShotDetector
from utils import load_ball_positions_csv

# Load ball positions
positions = load_ball_positions_csv('ball_positions.csv')

# Initialize detector
detector = ShotDetector(fps=30.0, jerk_threshold_sigma=3.0)

# Detect shots
shot_events = detector.detect_shots(positions)

# Access shot information
for event in shot_events:
    print(f"Shot at frame {event.frame_index}, time {event.timestamp}s")
    print(f"Position: {event.position}, Player: {event.player_side}")
```

## Input Data Format

### CSV Format
```csv
frame,x,y
0,640,360
1,642,358
2,645,355
...
```

### JSON Format
```json
{
  "frames": [
    {"frame": 0, "x": 640, "y": 360},
    {"frame": 1, "x": 642, "y": 358},
    {"frame": 2, "x": 645, "y": 355}
  ]
}
```

## Shot Detection Algorithm

The integrated shot detection module follows these steps:

1. **Data Preparation**
   - Timestamp alignment based on video FPS
   - Noise reduction using Savitzky-Golay or 1-euro filter
   - Interpolation of missing positions

2. **Derivative Calculation**
   - Velocity: First derivative of position
   - Acceleration: Second derivative of position
   - Jerk: Third derivative of position

3. **Candidate Detection**
   - Identifies frames with jerk magnitude exceeding adaptive threshold (μ + 3σ)
   - Checks for velocity direction change within ±3 frames

4. **Bounce Disambiguation**
   - Detects bounces using y-velocity sign changes
   - Excludes candidates within 80ms after a bounce

5. **Post-processing**
   - Removes double-hits within 100ms window
   - Consolidates multiple detections of the same shot

## Output

The main pipeline generates:
- **Annotated Video** with:
  - Ball trajectory tracking (green circle and trace)
  - Court keypoints (red dots)
  - Player bounding boxes (blue rectangles)
  - Bounce indicators (yellow circles on minimap)
  - Shot event markers (star-shaped indicators in red/blue)
  - Court minimap showing real-time positions
- **Console Output** with detection statistics and shot event details

For standalone shot detection:
- Video with shot event markers (star-shaped indicators)
- JSON/CSV file with detailed shot event data
- Console output with shot timestamps and player side

## Customization

### Command Line Parameters
- `--enable_shot_detection`: Enable shot detection in the main pipeline
- `--shot_detection_sensitivity`: Adjust detection sensitivity (default: 3.0)

### Shot Detector Parameters
Key parameters can be adjusted in `ShotDetector`:
- `jerk_threshold_sigma`: Sensitivity of shot detection (default: 3.0)
- `min_hit_interval_ms`: Minimum time between shots (default: 100.0)
- `savgol_window`: Window size for Savitzky-Golay filter (default: 7)
- `bounce_exclusion_ms`: Time window after bounce to exclude (default: 80.0)

## Limitations

- Requires accurate ball position data for each frame
- Performance depends on ball tracking quality
- May miss very soft shots with minimal acceleration
- Side detection is simplified (based on x-position)

## Dependencies

- PyTorch for neural network models
- OpenCV for video processing
- NumPy, SciPy, Pandas for data processing
- CatBoost for bounce detection

## Model Weights

To run the full pipeline, you'll need:
- TrackNet weights for ball detection: [Available here](https://github.com/yastrebksv/TrackNet)
- Court detection model weights: [Available here](https://github.com/yastrebksv/TennisCourtDetector)
- Bounce detection model: [Available here](https://drive.google.com/file/d/1Eo5HDnAQE8y_FbOftKZ8pjiojwuy2BmJ/view?usp=drive_link)

## Future Improvements

- Integration with real-time ball tracking systems
- Machine learning refinement of detection thresholds
- Player-specific shot detection models
- 3D trajectory analysis for better accuracy
- Shot type classification (forehand, backhand, serve, volley)

   

