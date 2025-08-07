#!/usr/bin/env python3
"""
Example usage of the tennis shot detection system.

This script demonstrates:
1. Loading ball position data from CSV/JSON
2. Detecting shot events
3. Visualizing results on video
4. Saving detection results
"""

import numpy as np
import cv2
from shot_detector import ShotDetector, visualize_shots_on_video
from utils import (
    load_ball_positions_csv, 
    load_ball_positions_json,
    apply_one_euro_filter,
    interpolate_missing_positions,
    save_shot_events
)
import argparse
import os


def generate_sample_data(num_frames=1000, fps=30.0):
    """Generate synthetic ball trajectory data for testing."""
    # Generate synthetic tennis ball trajectory with shots
    t = np.linspace(0, num_frames/fps, num_frames)
    
    # Base trajectory (sinusoidal pattern to simulate rallies)
    x_base = 640 + 300 * np.sin(0.5 * t)
    y_base = 360 + 100 * np.sin(1.0 * t)
    
    # Add shot events at specific times
    shot_times = [2.0, 4.5, 7.0, 9.5, 12.0, 14.5]  # seconds
    shot_frames = [int(st * fps) for st in shot_times]
    
    positions = np.column_stack([x_base, y_base])
    
    # Add sharp velocity changes at shot times
    for shot_frame in shot_frames:
        if shot_frame < num_frames - 10:
            # Create a sharp change in velocity
            positions[shot_frame:shot_frame+5, 0] += np.linspace(0, 50, 5)
            positions[shot_frame:shot_frame+5, 1] += np.linspace(0, -30, 5)
            
            # Reverse direction after shot
            positions[shot_frame+5:, 0] *= -0.8
    
    # Add some noise
    noise = np.random.normal(0, 2, positions.shape)
    positions += noise
    
    return positions, shot_frames


def process_video_with_detection(video_path, ball_positions, output_path, fps=None):
    """
    Process a video file with shot detection and visualization.
    
    Args:
        video_path: Path to input video
        ball_positions: Array of ball positions
        output_path: Path to save output video
        fps: Frame rate (if None, extracted from video)
    """
    # Get video info
    cap = cv2.VideoCapture(video_path)
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    print(f"Processing video: {video_path}")
    print(f"FPS: {fps}")
    print(f"Number of frames with ball positions: {len(ball_positions)}")
    
    # Initialize detector
    detector = ShotDetector(
        fps=fps,
        jerk_threshold_sigma=3.0,
        min_hit_interval_ms=100.0,
        savgol_window=7,
        savgol_polyorder=3
    )
    
    # Detect shots
    print("\nDetecting shot events...")
    shot_events = detector.detect_shots(ball_positions)
    
    print(f"\nDetected {len(shot_events)} shot events:")
    for i, event in enumerate(shot_events):
        print(f"  Shot {i+1}: Frame {event.frame_index}, "
              f"Time {event.timestamp:.2f}s, "
              f"Player: {event.player_side}, "
              f"Jerk: {event.jerk_magnitude:.2f}")
    
    # Visualize on video
    print(f"\nCreating output video: {output_path}")
    visualize_shots_on_video(
        video_path=video_path,
        output_path=output_path,
        ball_positions=ball_positions,
        shot_events=shot_events,
        marker_size=25,
        marker_duration_frames=int(fps * 1.0)  # Show marker for 1 second
    )
    
    return shot_events


def main():
    parser = argparse.ArgumentParser(description='Tennis shot detection from ball trajectory')
    parser.add_argument('--video', type=str, help='Path to input video file')
    parser.add_argument('--positions', type=str, help='Path to ball positions file (CSV or JSON)')
    parser.add_argument('--output', type=str, default='output_with_shots.mp4', 
                       help='Path to output video')
    parser.add_argument('--save-events', type=str, help='Path to save detected shot events')
    parser.add_argument('--fps', type=float, help='Video frame rate (auto-detected if not specified)')
    parser.add_argument('--use-1euro', action='store_true', 
                       help='Use 1-euro filter instead of Savitzky-Golay')
    parser.add_argument('--demo', action='store_true', 
                       help='Run demo with synthetic data')
    
    args = parser.parse_args()
    
    if args.demo:
        # Demo mode with synthetic data
        print("Running demo with synthetic data...")
        
        # Generate sample data
        positions, true_shot_frames = generate_sample_data(num_frames=1000, fps=30.0)
        
        # Create a simple demo video
        print("Creating demo video...")
        height, width = 720, 1280
        fps = 30.0
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        demo_video_path = 'demo_video.mp4'
        out = cv2.VideoWriter(demo_video_path, fourcc, fps, (width, height))
        
        for i in range(len(positions)):
            # Create black frame
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Draw court outline
            cv2.rectangle(frame, (100, 100), (1180, 620), (255, 255, 255), 2)
            cv2.line(frame, (640, 100), (640, 620), (255, 255, 255), 1)  # Net
            
            # Draw ball
            ball_x, ball_y = int(positions[i, 0]), int(positions[i, 1])
            cv2.circle(frame, (ball_x, ball_y), 8, (0, 255, 0), -1)
            
            # Add frame info
            cv2.putText(frame, f"Frame: {i}, Time: {i/fps:.2f}s", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            out.write(frame)
        
        out.release()
        
        # Process with shot detection
        shot_events = process_video_with_detection(
            demo_video_path, 
            positions, 
            'demo_output_with_shots.mp4', 
            fps=fps
        )
        
        # Compare with ground truth
        print(f"\nTrue shot frames: {true_shot_frames}")
        detected_frames = [e.frame_index for e in shot_events]
        print(f"Detected frames: {detected_frames}")
        
        # Clean up demo video
        os.remove(demo_video_path)
        
    else:
        # Process real video
        if not args.video or not args.positions:
            parser.error("--video and --positions are required when not in demo mode")
        
        # Load ball positions
        print(f"Loading ball positions from: {args.positions}")
        if args.positions.endswith('.csv'):
            positions = load_ball_positions_csv(args.positions)
        elif args.positions.endswith('.json'):
            positions = load_ball_positions_json(args.positions)
        else:
            raise ValueError("Positions file must be .csv or .json")
        
        # Interpolate missing positions if any
        positions = interpolate_missing_positions(positions, max_gap=10)
        
        # Apply noise reduction
        if args.use_1euro:
            print("Applying 1-euro filter for noise reduction...")
            positions = apply_one_euro_filter(
                positions, 
                fps=args.fps or 30.0,
                mincutoff=1.0,
                beta=0.007
            )
        
        # Process video with detection
        shot_events = process_video_with_detection(
            args.video,
            positions,
            args.output,
            fps=args.fps
        )
        
        # Save events if requested
        if args.save_events:
            format = 'csv' if args.save_events.endswith('.csv') else 'json'
            save_shot_events(shot_events, args.save_events, format=format)
            print(f"\nSaved shot events to: {args.save_events}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()