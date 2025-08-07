import numpy as np
import pandas as pd
import json
from typing import List, Tuple, Optional, Union
import math


class OneEuroFilter:
    """
    1-euro filter for reducing noise while preserving responsiveness.
    
    Based on: https://cristal.univ-lille.fr/~casiez/1euro/
    """
    
    def __init__(self, te: float, mincutoff: float = 1.0, beta: float = 0.0, 
                 dcutoff: float = 1.0):
        """
        Initialize 1-euro filter.
        
        Args:
            te: Sampling period (1/fps)
            mincutoff: Minimum cutoff frequency
            beta: Speed coefficient
            dcutoff: Cutoff frequency for derivative
        """
        self.te = te
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        
        self.x_filter = None
        self.dx_filter = None
        self.last_x = None
        
    def _alpha(self, cutoff: float) -> float:
        """Calculate smoothing factor alpha from cutoff frequency."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / self.te)
    
    def filter(self, x: float) -> float:
        """Apply 1-euro filter to a single value."""
        if self.last_x is None:
            # First time, initialize filters
            self.last_x = x
            self.x_filter = x
            self.dx_filter = 0.0
            return x
        
        # Calculate derivative
        dx = (x - self.last_x) / self.te
        
        # Filter derivative
        self.dx_filter = self._alpha(self.dcutoff) * dx + (1 - self._alpha(self.dcutoff)) * self.dx_filter
        
        # Calculate adaptive cutoff
        cutoff = self.mincutoff + self.beta * abs(self.dx_filter)
        
        # Filter position
        self.x_filter = self._alpha(cutoff) * x + (1 - self._alpha(cutoff)) * self.x_filter
        
        self.last_x = x
        return self.x_filter


class OneEuroFilter2D:
    """2D version of 1-euro filter for (x, y) coordinates."""
    
    def __init__(self, te: float, mincutoff: float = 1.0, beta: float = 0.0, 
                 dcutoff: float = 1.0):
        self.x_filter = OneEuroFilter(te, mincutoff, beta, dcutoff)
        self.y_filter = OneEuroFilter(te, mincutoff, beta, dcutoff)
        
    def filter(self, point: Tuple[float, float]) -> Tuple[float, float]:
        """Apply filter to 2D point."""
        x_filtered = self.x_filter.filter(point[0])
        y_filtered = self.y_filter.filter(point[1])
        return (x_filtered, y_filtered)


def apply_one_euro_filter(positions: np.ndarray, fps: float, 
                         mincutoff: float = 1.0, beta: float = 0.007) -> np.ndarray:
    """
    Apply 1-euro filter to array of positions.
    
    Args:
        positions: Array of shape (n_frames, 2) with x, y coordinates
        fps: Frame rate
        mincutoff: Minimum cutoff frequency
        beta: Speed coefficient (higher = less lag but more jitter)
        
    Returns:
        Filtered positions
    """
    te = 1.0 / fps
    filter_2d = OneEuroFilter2D(te, mincutoff, beta)
    
    filtered = np.zeros_like(positions)
    for i in range(len(positions)):
        filtered[i] = filter_2d.filter(positions[i])
    
    return filtered


def load_ball_positions_csv(filepath: str, x_col: str = 'x', y_col: str = 'y',
                           frame_col: Optional[str] = 'frame') -> np.ndarray:
    """
    Load ball positions from CSV file.
    
    Args:
        filepath: Path to CSV file
        x_col: Column name for x coordinates
        y_col: Column name for y coordinates
        frame_col: Column name for frame index (optional)
        
    Returns:
        Array of shape (n_frames, 2) with x, y coordinates
    """
    df = pd.read_csv(filepath)
    
    # Sort by frame if frame column exists
    if frame_col and frame_col in df.columns:
        df = df.sort_values(frame_col)
    
    # Extract x, y coordinates
    positions = df[[x_col, y_col]].values
    
    return positions


def load_ball_positions_json(filepath: str) -> np.ndarray:
    """
    Load ball positions from JSON file.
    
    Expected format:
    {
        "frames": [
            {"frame": 0, "x": 100, "y": 200},
            {"frame": 1, "x": 105, "y": 205},
            ...
        ]
    }
    
    or simply:
    [
        [100, 200],
        [105, 205],
        ...
    ]
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, dict) and 'frames' in data:
        # Format 1: dict with frames key
        frames = data['frames']
        positions = [[f['x'], f['y']] for f in frames]
    elif isinstance(data, list) and len(data) > 0:
        if isinstance(data[0], dict):
            # Format 2: list of dicts
            positions = [[f['x'], f['y']] for f in data]
        else:
            # Format 3: list of lists
            positions = data
    else:
        raise ValueError("Unsupported JSON format")
    
    return np.array(positions)


def interpolate_missing_positions(positions: np.ndarray, 
                                 max_gap: int = 10) -> np.ndarray:
    """
    Interpolate missing positions (NaN values) in the trajectory.
    
    Args:
        positions: Array of shape (n_frames, 2) with x, y coordinates
        max_gap: Maximum gap size to interpolate (larger gaps remain NaN)
        
    Returns:
        Interpolated positions
    """
    # Create a copy
    filled = positions.copy()
    
    # Find NaN indices
    nan_mask = np.isnan(positions).any(axis=1)
    
    if not nan_mask.any():
        return filled
    
    # Get indices of valid and invalid points
    valid_indices = np.where(~nan_mask)[0]
    
    # Interpolate x and y separately
    for dim in range(2):
        # Create interpolation function from valid points
        if len(valid_indices) > 1:
            filled[:, dim] = np.interp(
                np.arange(len(positions)),
                valid_indices,
                positions[valid_indices, dim]
            )
    
    # Restore NaN for gaps larger than max_gap
    gap_start = None
    for i in range(len(nan_mask)):
        if nan_mask[i]:
            if gap_start is None:
                gap_start = i
        else:
            if gap_start is not None:
                gap_size = i - gap_start
                if gap_size > max_gap:
                    filled[gap_start:i] = np.nan
                gap_start = None
    
    return filled


def calculate_court_transform(court_corners_image: np.ndarray,
                            court_dimensions: Tuple[float, float] = (23.77, 10.97)) -> np.ndarray:
    """
    Calculate homography matrix to transform from image to court coordinates.
    
    Args:
        court_corners_image: 4x2 array of court corners in image space (pixels)
                           Order: [top-left, top-right, bottom-right, bottom-left]
        court_dimensions: (width, height) of court in meters
        
    Returns:
        3x3 homography matrix for transforming image to court coordinates
    """
    # Define court corners in real-world coordinates (meters)
    width, height = court_dimensions
    court_corners_world = np.array([
        [0, 0],           # top-left
        [width, 0],       # top-right
        [width, height],  # bottom-right
        [0, height]       # bottom-left
    ], dtype=np.float32)
    
    # Calculate homography
    import cv2
    H, _ = cv2.findHomography(court_corners_image, court_corners_world)
    
    return H


def transform_to_court_coordinates(positions_image: np.ndarray, 
                                 homography: np.ndarray) -> np.ndarray:
    """
    Transform positions from image to court coordinates.
    
    Args:
        positions_image: Array of shape (n_frames, 2) with x, y in pixels
        homography: 3x3 homography matrix
        
    Returns:
        Array of shape (n_frames, 2) with x, y in meters
    """
    # Add homogeneous coordinate
    n_points = len(positions_image)
    positions_homogeneous = np.hstack([
        positions_image,
        np.ones((n_points, 1))
    ])
    
    # Apply transformation
    positions_court_homogeneous = (homography @ positions_homogeneous.T).T
    
    # Convert back to 2D
    positions_court = positions_court_homogeneous[:, :2] / positions_court_homogeneous[:, 2:3]
    
    return positions_court


def save_shot_events(shot_events: List, output_path: str, format: str = 'json'):
    """
    Save detected shot events to file.
    
    Args:
        shot_events: List of ShotEvent objects
        output_path: Path to save file
        format: 'json' or 'csv'
    """
    # Convert to list of dicts
    events_data = []
    for event in shot_events:
        events_data.append({
            'frame_index': event.frame_index,
            'timestamp': event.timestamp,
            'position_x': event.position[0],
            'position_y': event.position[1],
            'velocity_x': event.velocity[0],
            'velocity_y': event.velocity[1],
            'jerk_magnitude': event.jerk_magnitude,
            'confidence': event.confidence,
            'player_side': event.player_side
        })
    
    if format == 'json':
        with open(output_path, 'w') as f:
            json.dump(events_data, f, indent=2)
    elif format == 'csv':
        df = pd.DataFrame(events_data)
        df.to_csv(output_path, index=False)
    else:
        raise ValueError(f"Unsupported format: {format}")


