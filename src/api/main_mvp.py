"""
Complete Football Tracking MVP Pipeline
Orchestrates detection, tracking, events, analytics, and output generation
"""

import os
import sys
import argparse
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
import json

# Import all MVP modules
from src.config import config_enhanced as cfg
from src.ml.detector import PlayerDetector
from src.ml.pitch_mapper import PitchMapper
from src.ml.tracker import MultiObjectTracker
from src.ml.reid_extractor import ReIDAssociator, OSNetReIDExtractor
from src.ml.event_detector import EventDetector
from src.ml.tactical_analytics import TacticalAnalyzer
from src.types.schemas import (FrameDataSchema, EventDataSchema, PlayerStatsSchema, 
                     MatchSummarySchema, PassNetworkSchema, SchemaExporter)

# Optional: Drive loader (if exists)
try:
    from src.services.drive_loader import DriveLoader
    DRIVE_AVAILABLE = True
except ImportError:
    DRIVE_AVAILABLE = False
    print("⚠️ Drive loader not available. Use --local mode.")


class FootballTrackingPipeline:
    """
    Complete end-to-end pipeline for football match analysis
    """
    
    def __init__(self, output_dir='results', use_reid=False, save_visualizations=False):
        """
        Initialize all pipeline components
        
        Args:
            output_dir: Directory for output files
            use_reid: Whether to use ReID for ID persistence
            save_visualizations: Whether to save visualization frames
        """
        print("🚀 Initializing Football Tracking Pipeline...")
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create organized subdirectories
        self.visualizations_dir = self.output_dir / 'visualizations'
        self.heatmaps_dir = self.output_dir / 'heatmaps'
        self.data_dir = self.output_dir / 'data'
        self.reports_dir = self.output_dir / 'reports'
        
        self.visualizations_dir.mkdir(exist_ok=True)
        self.heatmaps_dir.mkdir(exist_ok=True)
        self.data_dir.mkdir(exist_ok=True)
        self.reports_dir.mkdir(exist_ok=True)
        
        self.save_visualizations = save_visualizations
        if save_visualizations:
            print(f"📁 Visualizations will be saved to: {self.visualizations_dir}")
        
        # Initialize detector
        print("📦 Loading detector...")
        self.detector = PlayerDetector(
            model_name='yolov8x.pt',  # Use best model for MVP
            confidence_threshold=cfg.YOLO_CONFIDENCE_THRESHOLD,
            ball_confidence_threshold=cfg.BALL_CONFIDENCE_THRESHOLD
        )
        
        # Initialize pitch mapper
        print("🗺️ Initializing pitch mapper...")
        self.pitch_mapper = PitchMapper()
        
        # Initialize tracker
        print("🎯 Initializing multi-object tracker...")
        self.tracker = MultiObjectTracker()
        
        # Initialize ReID (optional)
        self.use_reid = use_reid
        if use_reid:
            print("👤 Initializing ReID...")
            reid_extractor = OSNetReIDExtractor()
            self.reid_associator = ReIDAssociator(reid_extractor)
        else:
            self.reid_associator = None
        
        # Initialize event detector
        print("⚽ Initializing event detector...")
        self.event_detector = EventDetector()
        
        # Initialize tactical analyzer
        print("📊 Initializing tactical analyzer...")
        self.tactical_analyzer = TacticalAnalyzer()
        
        # Initialize schema exporter
        self.exporter = SchemaExporter(str(self.data_dir))
        
        # Storage for results
        self.frame_data_list = []
        self.all_player_ids = set()
        
        print("✅ Pipeline initialized!\n")
    
    def process_frame(self, frame, frame_id, timestamp):
        """
        Process a single frame through the complete pipeline
        
        Args:
            frame: Image array (BGR)
            frame_id: Frame number
            timestamp: Time in seconds
            
        Returns:
            Dict with frame processing results
        """
        h, w = frame.shape[:2]
        
        # Step 1: Detect pitch and estimate homography
        homography_success = self.pitch_mapper.estimate_homography(frame)
        if not homography_success:
            print(f"⚠️ Frame {frame_id}: Homography failed, using fallback")
        
        # Step 2: Detect players, ball, and classify teams
        detections = self.detector.detect_all(frame, classify_teams=True)
        players = detections['players']
        ball_det = detections['ball']
        
        # Step 3: Prepare tracking inputs
        player_track_inputs = []
        for p in players:
            player_track_inputs.append([
                p['x1'], p['y1'], p['x2'], p['y2'],
                p['confidence'], p.get('team', -1)
            ])
        
        ball_track_inputs = []
        if ball_det:
            ball_track_inputs.append([
                ball_det['x1'], ball_det['y1'],
                ball_det['x2'], ball_det['y2'],
                ball_det['confidence']
            ])
        
        # Step 4: Update tracking
        tracking_results = self.tracker.update(
            player_detections=player_track_inputs,
            ball_detections=ball_track_inputs if ball_track_inputs else None
        )
        
        player_tracks = tracking_results['players']
        ball_track = tracking_results['ball']
        
        # Step 5: Apply ReID if enabled
        if self.reid_associator and player_tracks:
            player_tracks = self.reid_associator.update(frame, player_tracks)
        
        # Store all player IDs
        for track in player_tracks:
            self.all_player_ids.add(track['track_id'])
        
        # Step 6: Map positions to world coordinates and grid
        player_positions_world = []
        player_data_formatted = []
        
        for track in player_tracks:
            bbox = track['bbox']
            center_pixel = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
            
            # Map to world coordinates
            world_pos = self.pitch_mapper.pixel_to_world(center_pixel)
            if world_pos is None:
                continue
            
            # Map to grid
            grid_pos = self.pitch_mapper.world_to_grid(world_pos)
            
            # Get team from original detection
            team = -1
            for p in players:
                if (abs(p['x1'] - bbox[0]) < 5 and abs(p['y1'] - bbox[1]) < 5):
                    team = p.get('team', -1)
                    break
            
            player_data = {
                'track_id': track['track_id'],
                'team': team,
                'bbox': bbox,
                'position': world_pos,
                'grid': grid_pos,
                'velocity': track.get('velocity'),
                'confidence': track.get('confidence', 0.0)
            }
            
            player_data_formatted.append(player_data)
            player_positions_world.append({
                'track_id': track['track_id'],
                'position': world_pos,
                'team': team
            })
        
        # Step 7: Process ball
        ball_position_world = None
        ball_velocity_world = None
        ball_data_formatted = None
        
        if ball_track and ball_track['position'] is not None:
            ball_pixel = ball_track['position']
            ball_position_world = self.pitch_mapper.pixel_to_world(ball_pixel)
            
            if ball_position_world:
                ball_grid = self.pitch_mapper.world_to_grid(ball_position_world)
                
                # Convert velocity from pixels to meters/s
                if ball_track['velocity'] is not None:
                    velocity_pixel = ball_track['velocity']
                    # Rough conversion: assume ~10 pixels/meter (adjust based on pitch view)
                    ball_velocity_world = [v / 10 * cfg.FPS for v in velocity_pixel]
                
                ball_data_formatted = {
                    'position': ball_position_world,
                    'grid': ball_grid,
                    'velocity': ball_velocity_world,
                    'tracked': ball_track['tracked']
                }
        
        # Step 8: Detect events
        events = self.event_detector.update(
            ball_position=ball_position_world,
            ball_velocity=ball_velocity_world,
            player_positions=player_positions_world,
            frame_id=frame_id
        )
        
        # Process passes for xT calculation
        for event in events:
            if event.get('type') == 'pass':
                self.tactical_analyzer.process_pass(event)
        
        # Step 9: Tactical analysis
        tactical_results = self.tactical_analyzer.analyze_frame(
            player_data=player_positions_world,
            ball_position=ball_position_world
        )
        
        # Step 10: Format frame data for output
        frame_data = FrameDataSchema.format(
            frame_id=frame_id,
            timestamp=timestamp,
            players=player_data_formatted,
            ball=ball_data_formatted,
            pitch_control=tactical_results.get('pitch_control'),
            formations=tactical_results.get('formations')
        )
        
        self.frame_data_list.append(frame_data)
        
        # Step 11: Create visualization if enabled
        if self.save_visualizations:
            vis_frame = self._create_visualization(
                frame, player_tracks, ball_track, 
                tactical_results, events, frame_id
            )
            cv2.imwrite(str(self.visualizations_dir / f'frame_{frame_id:06d}.jpg'), vis_frame)
        
        return {
            'frame_id': frame_id,
            'players': len(player_tracks),
            'ball_detected': ball_position_world is not None,
            'events': len(events),
            'frame_data': frame_data
        }
    
    def _create_visualization(self, frame, player_tracks, ball_track, 
                             tactical_results, events, frame_id):
        """Create visualization frame"""
        vis = frame.copy()
        
        # Draw player bounding boxes with team colors
        for track in player_tracks:
            bbox = track['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Color by team
            team = track.get('team', -1)
            if team == 0:
                color = (0, 0, 255)  # Red
            elif team == 1:
                color = (255, 0, 0)  # Blue
            else:
                color = (0, 255, 0)  # Green (referee/unknown)
            
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"ID:{track['track_id']}", (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw ball
        if ball_track and ball_track['position'] is not None:
            bx, by = map(int, ball_track['position'])
            cv2.circle(vis, (bx, by), 10, (0, 255, 255), -1)
        
        # Draw event annotations
        for event in events:
            event_text = f"{event['type'].upper()}"
            cv2.putText(vis, event_text, (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Draw frame info
        info_text = f"Frame: {frame_id} | Players: {len(player_tracks)}"
        cv2.putText(vis, info_text, (10, vis.shape[0]-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return vis
    
    def process_video_or_frames(self, source_path, max_frames=None):
        """
        Process video file or directory of frames
        
        Args:
            source_path: Path to video file or directory with frames
            max_frames: Maximum number of frames to process (None for all)
        """
        source = Path(source_path)
        
        if source.is_file():
            # Process video file
            print(f"📹 Processing video: {source}")
            frames = self._load_video(source, max_frames)
        elif source.is_dir():
            # Process frame directory
            print(f"📁 Processing frames from: {source}")
            frames = self._load_frames_from_dir(source, max_frames)
        else:
            raise ValueError(f"Invalid source: {source}")
        
        print(f"🎬 Processing {len(frames)} frames...\n")
        
        # Process each frame
        for idx, (frame, frame_id, timestamp) in enumerate(tqdm(frames, desc="Processing")):
            result = self.process_frame(frame, frame_id, timestamp)
            
            if (idx + 1) % 100 == 0:
                print(f"\n✅ Processed {idx + 1} frames | "
                      f"Players: {result['players']} | "
                      f"Events: {result['events']}")
    
    def _load_video(self, video_path, max_frames=None):
        """Load frames from video file"""
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        frames = []
        frame_id = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp = frame_id / fps
            frames.append((frame, frame_id, timestamp))
            frame_id += 1
            
            if max_frames and frame_id >= max_frames:
                break
        
        cap.release()
        return frames
    
    def _load_frames_from_dir(self, frames_dir, max_frames=None):
        """Load frames from directory"""
        frame_files = sorted(frames_dir.glob('*.jpg')) + sorted(frames_dir.glob('*.png'))
        
        if max_frames:
            frame_files = frame_files[:max_frames]
        
        frames = []
        for idx, frame_file in enumerate(frame_files):
            frame = cv2.imread(str(frame_file))
            if frame is not None:
                timestamp = idx / cfg.FPS  # Assume 4 FPS
                frames.append((frame, idx, timestamp))
        
        return frames
    
    def export_results(self):
        """Export all results to JSON files"""
        print("\n📤 Exporting results...")
        
        # Export frame data
        self.exporter.export_frame_data(self.frame_data_list)
        
        # Export event data
        all_events = self.event_detector.get_all_events()
        self.exporter.export_event_data(all_events)
        
        # Compute and export player stats
        player_stats_list = []
        for player_id in self.all_player_ids:
            stats = PlayerStatsSchema.compute_stats(
                player_id, self.frame_data_list, all_events
            )
            player_stats_list.append(stats)
        
        self.exporter.export_player_stats(player_stats_list)
        
        # Compute and export match summary
        metadata = {
            'total_frames': len(self.frame_data_list),
            'fps': cfg.FPS,
            'duration_seconds': len(self.frame_data_list) / cfg.FPS
        }
        match_summary = MatchSummarySchema.compute_summary(
            self.frame_data_list, all_events, metadata
        )
        self.exporter.export_match_summary(match_summary)
        
        # Export pass networks
        networks = []
        for team_id in [0, 1]:
            network_data = PassNetworkSchema.format_network(
                self.tactical_analyzer.pass_networks[team_id],
                team_id
            )
            networks.append(network_data)
        
        self.exporter.export_pass_networks(networks)
        
        print("✅ All results exported!\n")
    
    def generate_summary_report(self):
        """Generate text summary report"""
        print("📋 Generating summary report...")
        
        report_path = self.reports_dir / 'summary_report.txt'
        
        all_events = self.event_detector.get_all_events()
        
        with open(report_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("FOOTBALL TRACKING ANALYSIS SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Total Frames Processed: {len(self.frame_data_list)}\n")
            f.write(f"Unique Players Tracked: {len(self.all_player_ids)}\n")
            f.write(f"Total Events Detected: {len(all_events)}\n\n")
            
            f.write("Event Breakdown:\n")
            f.write(f"  - Passes: {len([e for e in all_events if e['type'] == 'pass'])}\n")
            f.write(f"  - Shots: {len([e for e in all_events if e['type'] == 'shot'])}\n")
            f.write(f"  - Goals: {len([e for e in all_events if e['type'] == 'goal'])}\n")
            f.write(f"  - Assists: {len([e for e in all_events if e['type'] == 'assist'])}\n\n")
            
            f.write("Pipeline Configuration:\n")
            f.write(f"  - FPS: {cfg.FPS}\n")
            f.write(f"  - Grid Size: {cfg.GRID_ROWS}x{cfg.GRID_COLS}\n")
            f.write(f"  - ReID Enabled: {self.use_reid}\n")
            f.write(f"  - Visualization Saved: {self.save_visualizations}\n")
        
        print(f"✅ Summary report saved to: {report_path}\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Football Tracking MVP Pipeline')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to video file or directory with frames')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='Maximum number of frames to process')
    parser.add_argument('--use-reid', action='store_true',
                       help='Enable ReID for better ID persistence')
    parser.add_argument('--save-vis', action='store_true',
                       help='Save visualization frames')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("FOOTBALL TRACKING MVP PIPELINE")
    print("=" * 60)
    print()
    
    # Initialize pipeline
    pipeline = FootballTrackingPipeline(
        output_dir=args.output,
        use_reid=args.use_reid,
        save_visualizations=args.save_vis
    )
    
    try:
        # Process frames
        pipeline.process_video_or_frames(args.source, args.max_frames)
        
        # Export results
        pipeline.export_results()
        
        # Generate summary
        pipeline.generate_summary_report()
        
        print("=" * 60)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n⚠️ Processing interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
