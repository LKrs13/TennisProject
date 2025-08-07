# Tennis Shot Detection System

A computer vision system for detecting shot events in tennis videos based on ball trajectory analysis.

## Overview

This system implements a sophisticated shot detection algorithm that analyzes ball position data from tennis match videos to identify the exact moments when players hit the ball. The detection is based on kinematic analysis of the ball's motion, specifically looking for characteristic patterns in jerk (rate of change of acceleration) and velocity direction changes.

## Key Features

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

### Basic Usage

```bash
# Process a video with ball position data
python example_usage.py --video input.mp4 --positions ball_positions.csv --output output_with_shots.mp4

# Run demo with synthetic data
python example_usage.py --demo
```

### Advanced Options

```bash
# Use 1-euro filter instead of Savitzky-Golay
python example_usage.py --video input.mp4 --positions positions.json --use-1euro

# Save detected shot events
python example_usage.py --video input.mp4 --positions positions.csv --save-events shots.json

# Specify custom frame rate
python example_usage.py --video input.mp4 --positions positions.csv --fps 60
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

## Algorithm Details

The shot detection algorithm follows these steps:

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

The system generates:
- Video with shot event markers (star-shaped indicators)
- JSON/CSV file with detailed shot event data
- Console output with shot timestamps and player side

## Customization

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

## Future Improvements

- Integration with real-time ball tracking systems
- Machine learning refinement of detection thresholds
- Player-specific shot detection models
- 3D trajectory analysis for better accuracy

   

