import numpy as np
import cv2
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
from typing import List, Tuple, Dict, Optional
import pandas as pd
from dataclasses import dataclass
from collections import deque


@dataclass
class ShotEvent:
    """Represents a detected shot event"""
    frame_index: int
    timestamp: float
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    jerk_magnitude: float
    confidence: float
    player_side: str  # 'left' or 'right' based on x position


class ShotDetector:
    """
    Detects shot events from ball trajectory data.
    
    Implements:
    - Noise reduction with Savitzky-Golay filtering
    - Derivative feature calculation (velocity, acceleration, jerk)
    - Shot detection based on jerk spikes and direction changes
    - Bounce vs hit disambiguation
    - Post-processing to remove double-hits
    """
    
    def __init__(self, fps: float = 30.0, 
                 jerk_threshold_sigma: float = 3.0,
                 min_hit_interval_ms: float = 100.0,
                 savgol_window: int = 7,
                 savgol_polyorder: int = 3):
        """
        Initialize the shot detector.
        
        Args:
            fps: Video frame rate
            jerk_threshold_sigma: Number of standard deviations for jerk threshold
            min_hit_interval_ms: Minimum time between hits in milliseconds
            savgol_window: Window length for Savitzky-Golay filter
            savgol_polyorder: Polynomial order for Savitzky-Golay filter
        """
        self.fps = fps
        self.dt = 1.0 / fps  # Time between frames in seconds
        self.jerk_threshold_sigma = jerk_threshold_sigma
        self.min_hit_interval_frames = int((min_hit_interval_ms / 1000.0) * fps)
        self.savgol_window = savgol_window
        self.savgol_polyorder = savgol_polyorder
        
        # Window for statistics (0.2 seconds as specified)
        self.stats_window_frames = int(0.2 * fps)
        
        # Bounce detection parameters
        self.bounce_exclusion_ms = 80.0  # Exclude hits within this time after bounce
        self.bounce_exclusion_frames = int((self.bounce_exclusion_ms / 1000.0) * fps)
        
    def detect_shots(self, ball_positions: np.ndarray) -> List[ShotEvent]:
        """
        Detect shot events from ball position data.
        
        Args:
            ball_positions: Array of shape (n_frames, 2) with x, y coordinates
            
        Returns:
            List of detected shot events
        """
        if len(ball_positions) < self.savgol_window * 2:
            return []
            
        # Step 1: Noise reduction
        smooth_positions = self._apply_noise_reduction(ball_positions)
        
        # Step 2: Calculate derivatives
        velocities, accelerations, jerks = self._calculate_derivatives(smooth_positions)
        
        # Step 3: Detect candidate hits
        candidate_frames = self._detect_candidate_hits(smooth_positions, velocities, 
                                                      accelerations, jerks)
        
        # Step 4: Detect bounces for disambiguation
        bounce_frames = self._detect_bounces(smooth_positions, velocities)
        
        # Step 5: Filter candidates (bounce disambiguation)
        filtered_candidates = self._filter_candidates(candidate_frames, bounce_frames)
        
        # Step 6: Post-processing
        final_shot_frames = self._post_process_shots(filtered_candidates)
        
        # Step 7: Create ShotEvent objects
        shot_events = self._create_shot_events(final_shot_frames, smooth_positions, 
                                              velocities, jerks)
        
        return shot_events
    
    def _apply_noise_reduction(self, positions: np.ndarray) -> np.ndarray:
        """Apply Savitzky-Golay filter for noise reduction."""
        smooth_x = savgol_filter(positions[:, 0], self.savgol_window, 
                                self.savgol_polyorder)
        smooth_y = savgol_filter(positions[:, 1], self.savgol_window, 
                                self.savgol_polyorder)
        return np.column_stack([smooth_x, smooth_y])
    
    def _calculate_derivatives(self, positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculate velocity, acceleration, and jerk from positions."""
        # Velocity: first derivative
        velocities = np.gradient(positions, self.dt, axis=0)
        
        # Acceleration: second derivative
        accelerations = np.gradient(velocities, self.dt, axis=0)
        
        # Jerk: third derivative
        jerks = np.gradient(accelerations, self.dt, axis=0)
        
        return velocities, accelerations, jerks
    
    def _detect_candidate_hits(self, positions: np.ndarray, velocities: np.ndarray,
                              accelerations: np.ndarray, jerks: np.ndarray) -> List[int]:
        """Detect candidate hit frames based on jerk spikes and direction changes."""
        candidates = []
        
        # Calculate jerk magnitude
        jerk_magnitude = np.sqrt(jerks[:, 0]**2 + jerks[:, 1]**2)
        
        # Calculate rolling statistics for adaptive thresholding
        for i in range(self.stats_window_frames, len(jerk_magnitude)):
            # Get window of jerk values
            window_start = max(0, i - self.stats_window_frames)
            window_jerk = jerk_magnitude[window_start:i]
            
            # Calculate threshold
            mean_jerk = np.mean(window_jerk)
            std_jerk = np.std(window_jerk)
            threshold = mean_jerk + self.jerk_threshold_sigma * std_jerk
            
            # Check for jerk spike
            if jerk_magnitude[i] > threshold:
                # Check for direction change within ±3 frames
                if self._check_direction_change(velocities, i, window=3):
                    candidates.append(i)
        
        return candidates
    
    def _check_direction_change(self, velocities: np.ndarray, frame: int, 
                               window: int = 3) -> bool:
        """Check if there's a direction change in x-velocity around the given frame."""
        start = max(0, frame - window)
        end = min(len(velocities), frame + window + 1)
        
        if end - start < 2:
            return False
            
        # Get x-velocities in the window
        vx_window = velocities[start:end, 0]
        
        # Check for sign change
        signs = np.sign(vx_window)
        sign_changes = np.diff(signs)
        
        return np.any(sign_changes != 0)
    
    def _detect_bounces(self, positions: np.ndarray, velocities: np.ndarray) -> List[int]:
        """Detect bounce events based on y-velocity sign changes and height minima."""
        bounces = []
        
        # Look for y-velocity sign changes (negative to positive)
        vy = velocities[:, 1]
        vy_sign = np.sign(vy)
        
        for i in range(1, len(vy_sign) - 1):
            # Check for sign change from negative to positive
            if vy_sign[i-1] < 0 and vy_sign[i+1] > 0:
                # Verify this is a local minimum in y-position
                if i > 0 and i < len(positions) - 1:
                    if (positions[i, 1] <= positions[i-1, 1] and 
                        positions[i, 1] <= positions[i+1, 1]):
                        bounces.append(i)
        
        return bounces
    
    def _filter_candidates(self, candidates: List[int], bounces: List[int]) -> List[int]:
        """Filter candidate hits to remove those too close to bounces."""
        filtered = []
        
        for candidate in candidates:
            # Check if candidate is too close to any bounce
            too_close_to_bounce = False
            
            for bounce in bounces:
                time_diff = abs(candidate - bounce)
                if time_diff <= self.bounce_exclusion_frames and candidate > bounce:
                    too_close_to_bounce = True
                    break
            
            if not too_close_to_bounce:
                filtered.append(candidate)
        
        return filtered
    
    def _post_process_shots(self, candidates: List[int]) -> List[int]:
        """Remove double-hits within minimum interval."""
        if not candidates:
            return []
        
        candidates = sorted(candidates)
        final_shots = [candidates[0]]
        
        for candidate in candidates[1:]:
            # Check if enough time has passed since last shot
            if candidate - final_shots[-1] >= self.min_hit_interval_frames:
                final_shots.append(candidate)
        
        return final_shots
    
    def _create_shot_events(self, shot_frames: List[int], positions: np.ndarray,
                           velocities: np.ndarray, jerks: np.ndarray) -> List[ShotEvent]:
        """Create ShotEvent objects from detected shot frames."""
        events = []
        
        jerk_magnitude = np.sqrt(jerks[:, 0]**2 + jerks[:, 1]**2)
        
        for frame in shot_frames:
            # Determine player side based on x position
            # Assuming x coordinates span the width of the frame/court
            center_x = np.mean([np.min(positions[:, 0]), np.max(positions[:, 0])])
            player_side = 'left' if positions[frame, 0] < center_x else 'right'
            
            event = ShotEvent(
                frame_index=frame,
                timestamp=frame / self.fps,
                position=(positions[frame, 0], positions[frame, 1]),
                velocity=(velocities[frame, 0], velocities[frame, 1]),
                jerk_magnitude=jerk_magnitude[frame],
                confidence=1.0,  # Could be refined based on various factors
                player_side=player_side
            )
            events.append(event)
        
        return events


def visualize_shots_on_video(video_path: str, output_path: str, 
                            ball_positions: np.ndarray, shot_events: List[ShotEvent],
                            marker_size: int = 20, marker_duration_frames: int = 30):
    """
    Draw shot events on the output video.
    
    Args:
        video_path: Path to input video
        output_path: Path to output video
        ball_positions: Array of ball positions
        shot_events: List of detected shot events
        marker_size: Size of the shot marker
        marker_duration_frames: How long to show each marker
    """
    # Open video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Create a dictionary of shot frames for quick lookup
    shot_frames = {event.frame_index: event for event in shot_events}
    
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Draw ball trajectory
        if frame_idx < len(ball_positions):
            ball_x, ball_y = int(ball_positions[frame_idx, 0]), int(ball_positions[frame_idx, 1])
            cv2.circle(frame, (ball_x, ball_y), 5, (0, 255, 0), -1)
        
        # Check if we need to draw a shot marker
        for event in shot_events:
            if event.frame_index <= frame_idx < event.frame_index + marker_duration_frames:
                # Draw shot marker
                shot_x, shot_y = int(event.position[0]), int(event.position[1])
                
                # Draw a star-like marker for shot events
                color = (0, 0, 255) if event.player_side == 'left' else (255, 0, 0)
                thickness = 3
                
                # Draw cross
                cv2.line(frame, (shot_x - marker_size, shot_y), 
                        (shot_x + marker_size, shot_y), color, thickness)
                cv2.line(frame, (shot_x, shot_y - marker_size), 
                        (shot_x, shot_y + marker_size), color, thickness)
                
                # Draw diagonal lines
                cv2.line(frame, (shot_x - marker_size//2, shot_y - marker_size//2), 
                        (shot_x + marker_size//2, shot_y + marker_size//2), color, thickness)
                cv2.line(frame, (shot_x - marker_size//2, shot_y + marker_size//2), 
                        (shot_x + marker_size//2, shot_y - marker_size//2), color, thickness)
                
                # Add text annotation
                text = f"SHOT! {event.player_side.upper()}"
                cv2.putText(frame, text, (shot_x + 30, shot_y - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # Add timestamp
                timestamp_text = f"t={event.timestamp:.2f}s"
                cv2.putText(frame, timestamp_text, (shot_x + 30, shot_y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Write frame
        out.write(frame)
        frame_idx += 1
    
    # Release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()