"""
Main orchestration script for football player tracking system.

This script coordinates all components:
1. Load frames from Google Drive
2. Detect players using YOLOv8
3. Map players to grid cells
4. Save results and visualizations

Usage:
    python main.py --folder-id YOUR_DRIVE_FOLDER_ID --credentials credentials.json
"""

import os
import json
import csv
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

import cv2
import numpy as np
from tqdm import tqdm

# Import our custom modules
from src.services.drive_loader import DriveLoader, setup_drive_credentials
from src.ml.detector import PlayerDetector
from src.utils.grid_mapper import GridMapper


class FootballTracker:
    """
    Main class that orchestrates the football player tracking pipeline.
    """
    
    def __init__(self, 
                 drive_folder_id: str,
                 credentials_path: str,
                 use_service_account: bool = False,
                 output_dir: str = "results",
                 frames_dir: str = "frames",
                 model_name: str = "yolov8n.pt",
                 confidence_threshold: float = 0.5):
        """
        Initialize the FootballTracker.
        
        Args:
            drive_folder_id: Google Drive folder ID containing frames
            credentials_path: Path to Google API credentials
            use_service_account: Whether to use service account authentication
            output_dir: Directory to save results
            frames_dir: Directory to save downloaded frames
            model_name: YOLOv8 model to use
            confidence_threshold: Minimum confidence for detections
        """
        self.drive_folder_id = drive_folder_id
        self.output_dir = output_dir
        self.frames_dir = frames_dir
        
        # Create organized output subdirectories
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.frames_dir, exist_ok=True)
        
        # Create subdirectories for organized outputs
        self.visualizations_dir = os.path.join(self.output_dir, 'visualizations')
        self.heatmaps_dir = os.path.join(self.output_dir, 'heatmaps')
        self.data_dir = os.path.join(self.output_dir, 'data')
        self.reports_dir = os.path.join(self.output_dir, 'reports')
        
        os.makedirs(self.visualizations_dir, exist_ok=True)
        os.makedirs(self.heatmaps_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        
        # Initialize components
        print("🔧 Initializing components...")
        
        # Google Drive loader
        self.drive_loader = DriveLoader(
            credentials_path=credentials_path,
            use_service_account=use_service_account
        )
        
        # Player detector
        self.detector = PlayerDetector(
            model_name=model_name,
            confidence_threshold=confidence_threshold
        )
        
        # Grid mapper
        self.grid_mapper = GridMapper()
        
        # Results storage
        self.all_detections = {}  # frame_number -> detections
        self.processing_stats = {
            'total_frames': 0,
            'frames_with_players': 0,
            'total_players_detected': 0,
            'processing_time': 0,
            'start_time': None,
            'end_time': None
        }
        
        print("✅ All components initialized successfully!")
    
    def process_from_drive_streaming(self, 
                                   max_frames: Optional[int] = None,
                                   save_visualizations: bool = True,
                                   save_frames: bool = False) -> Dict:
        """
        Process frames directly from Google Drive without saving locally.
        
        Args:
            max_frames: Maximum number of frames to process
            save_visualizations: Whether to save visualization images
            save_frames: Whether to save original frames locally
            
        Returns:
            Dictionary containing processing results
        """
        print(f"🚀 Starting streaming processing from Google Drive...")
        self.processing_stats['start_time'] = datetime.now()
        
        # Get list of images from Drive
        image_files = self.drive_loader.list_images_in_folder(self.drive_folder_id)
        
        if not image_files:
            print("❌ No images found in the specified Drive folder")
            return self.processing_stats
        
        # Limit frames if specified
        if max_frames:
            image_files = image_files[:max_frames]
        
        self.processing_stats['total_frames'] = len(image_files)
        
        print(f"📊 Processing {len(image_files)} frames...")
        
        # Process each frame
        for frame_idx, file_info in enumerate(tqdm(image_files, desc="Processing frames")):
            try:
                # Load image from Drive
                image = self.drive_loader.load_image_from_drive(file_info['id'])
                if image is None:
                    print(f"⚠️ Failed to load frame {frame_idx+1}")
                    continue
                
                # Resize frame to standard dimensions
                image = self.grid_mapper.resize_frame(image)
                
                # Save frame if requested
                if save_frames:
                    frame_path = os.path.join(self.frames_dir, f"frame_{frame_idx+1:04d}.jpg")
                    cv2.imwrite(frame_path, image)
                
                # Detect players with enhanced parameters
                detections = self.detector.detect_players(
                    image, 
                    use_multi_scale=True, 
                    augment=True
                )
                
                # Apply football-specific filtering
                detections = self.detector.filter_football_players(
                    detections, 
                    image_width=image.shape[1], 
                    image_height=image.shape[0]
                )
                
                # Apply NMS to remove overlapping detections
                detections = self.detector.non_max_suppression(detections, iou_threshold=0.3)
                
                # Map to grid
                mapped_detections = self.grid_mapper.map_detections_to_grid(detections)
                
                # Add frame information
                for detection in mapped_detections:
                    detection['frame'] = frame_idx + 1
                    detection['frame_name'] = f"frame_{frame_idx+1:04d}"
                
                # Store results
                self.all_detections[frame_idx + 1] = mapped_detections
                
                # Update stats
                if mapped_detections:
                    self.processing_stats['frames_with_players'] += 1
                    self.processing_stats['total_players_detected'] += len(mapped_detections)
                
                # Save visualization if requested
                if save_visualizations and mapped_detections:
                    self._save_frame_visualization(image, mapped_detections, frame_idx + 1)
                
            except Exception as e:
                print(f"❌ Error processing frame {frame_idx+1}: {e}")
                continue
        
        self.processing_stats['end_time'] = datetime.now()
        self.processing_stats['processing_time'] = (
            self.processing_stats['end_time'] - self.processing_stats['start_time']
        ).total_seconds()
        
        print(f"✅ Processing completed in {self.processing_stats['processing_time']:.1f} seconds")
        return self.processing_stats
    
    def process_from_local_frames(self,
                                 save_visualizations: bool = True) -> Dict:
        """
        Process frames from local frames directory.
        
        Args:
            save_visualizations: Whether to save visualization images
            
        Returns:
            Dictionary containing processing results
        """
        print(f"🚀 Starting processing from local frames...")
        self.processing_stats['start_time'] = datetime.now()
        
        # Get list of local frame files
        frame_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            frame_files.extend(Path(self.frames_dir).glob(ext))
        
        frame_files.sort()
        
        if not frame_files:
            print(f"❌ No frame files found in {self.frames_dir}")
            return self.processing_stats
        
        self.processing_stats['total_frames'] = len(frame_files)
        
        print(f"📊 Processing {len(frame_files)} local frames...")
        
        # Process each frame
        for frame_idx, frame_path in enumerate(tqdm(frame_files, desc="Processing frames")):
            try:
                # Load image
                image = cv2.imread(str(frame_path))
                if image is None:
                    print(f"⚠️ Failed to load {frame_path}")
                    continue
                
                # Resize frame to standard dimensions
                image = self.grid_mapper.resize_frame(image)
                
                # Detect players with enhanced parameters
                detections = self.detector.detect_players(
                    image, 
                    use_multi_scale=True, 
                    augment=True
                )
                
                # Apply football-specific filtering
                detections = self.detector.filter_football_players(
                    detections, 
                    image_width=image.shape[1], 
                    image_height=image.shape[0]
                )
                
                # Apply NMS to remove overlapping detections
                detections = self.detector.non_max_suppression(detections, iou_threshold=0.3)
                
                # Map to grid
                mapped_detections = self.grid_mapper.map_detections_to_grid(detections)
                
                # Add frame information
                for detection in mapped_detections:
                    detection['frame'] = frame_idx + 1
                    detection['frame_name'] = frame_path.stem
                
                # Store results
                self.all_detections[frame_idx + 1] = mapped_detections
                
                # Update stats
                if mapped_detections:
                    self.processing_stats['frames_with_players'] += 1
                    self.processing_stats['total_players_detected'] += len(mapped_detections)
                
                # Save visualization if requested
                if save_visualizations and mapped_detections:
                    self._save_frame_visualization(image, mapped_detections, frame_idx + 1)
                
            except Exception as e:
                print(f"❌ Error processing {frame_path}: {e}")
                continue
        
        self.processing_stats['end_time'] = datetime.now()
        self.processing_stats['processing_time'] = (
            self.processing_stats['end_time'] - self.processing_stats['start_time']
        ).total_seconds()
        
        print(f"✅ Processing completed in {self.processing_stats['processing_time']:.1f} seconds")
        return self.processing_stats
    
    def _save_frame_visualization(self, 
                                image: np.ndarray, 
                                detections: List[Dict], 
                                frame_number: int):
        """Save visualization of frame with detections and grid."""
        try:
            # Create visualization
            vis_image = self.grid_mapper.draw_grid_on_frame(image)
            vis_image = self.grid_mapper.draw_detections_on_frame(vis_image, detections)
            
            # Save visualization to visualizations subdirectory
            vis_path = os.path.join(self.visualizations_dir, f"vis_frame_{frame_number:04d}.jpg")
            cv2.imwrite(vis_path, vis_image)
            
        except Exception as e:
            print(f"⚠️ Failed to save visualization for frame {frame_number}: {e}")
    
    def save_results_csv(self, filename: str = "detection_results.csv"):
        """
        Save detection results to CSV file.
        
        Args:
            filename: CSV filename
        """
        csv_path = os.path.join(self.data_dir, filename)
        
        try:
            with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = [
                    'frame', 'frame_name', 'player_id', 'grid_x', 'grid_y',
                    'x_center', 'y_center', 'width', 'height', 'confidence',
                    'class_name', 'area'
                ]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                
                for frame_num, detections in self.all_detections.items():
                    for player_id, detection in enumerate(detections):
                        row = {
                            'frame': detection.get('frame', frame_num),
                            'frame_name': detection.get('frame_name', f'frame_{frame_num:04d}'),
                            'player_id': player_id + 1,
                            'grid_x': detection.get('grid_x', ''),
                            'grid_y': detection.get('grid_y', ''),
                            'x_center': detection.get('x_center', ''),
                            'y_center': detection.get('y_center', ''),
                            'width': detection.get('width', ''),
                            'height': detection.get('height', ''),
                            'confidence': detection.get('confidence', ''),
                            'class_name': detection.get('class_name', ''),
                            'area': detection.get('area', '')
                        }
                        writer.writerow(row)
            
            print(f"💾 Detection results saved to {csv_path}")
            
        except Exception as e:
            print(f"❌ Failed to save CSV results: {e}")
    
    def save_results_json(self, filename: str = "detection_results.json"):
        """
        Save detection results to JSON file.
        
        Args:
            filename: JSON filename
        """
        json_path = os.path.join(self.data_dir, filename)
        
        try:
            # Prepare data for JSON serialization
            results_data = {
                'processing_stats': {
                    'total_frames': self.processing_stats['total_frames'],
                    'frames_with_players': self.processing_stats['frames_with_players'],
                    'total_players_detected': self.processing_stats['total_players_detected'],
                    'processing_time_seconds': self.processing_stats['processing_time'],
                    'start_time': self.processing_stats['start_time'].isoformat() if self.processing_stats['start_time'] else None,
                    'end_time': self.processing_stats['end_time'].isoformat() if self.processing_stats['end_time'] else None
                },
                'grid_config': {
                    'frame_width': self.grid_mapper.frame_width,
                    'frame_height': self.grid_mapper.frame_height,
                    'grid_cols': self.grid_mapper.GRID_COLS,
                    'grid_rows': self.grid_mapper.GRID_ROWS,
                    'cell_width': self.grid_mapper.cell_width,
                    'cell_height': self.grid_mapper.cell_height
                },
                'detections_by_frame': self.all_detections
            }
            
            with open(json_path, 'w', encoding='utf-8') as jsonfile:
                json.dump(results_data, jsonfile, indent=2, default=str)
            
            print(f"💾 Detection results saved to {json_path}")
            
        except Exception as e:
            print(f"❌ Failed to save JSON results: {e}")
    
    def create_summary_report(self, filename: str = "summary_report.txt"):
        """
        Create a summary report of the processing results.
        
        Args:
            filename: Report filename
        """
        report_path = os.path.join(self.reports_dir, filename)
        
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("⚽ FOOTBALL PLAYER TRACKING SUMMARY REPORT\n")
                f.write("=" * 50 + "\n\n")
                
                f.write(f"Processing Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Google Drive Folder ID: {self.drive_folder_id}\n\n")
                
                # Processing statistics
                f.write("📊 PROCESSING STATISTICS\n")
                f.write("-" * 25 + "\n")
                f.write(f"Total Frames Processed: {self.processing_stats['total_frames']}\n")
                f.write(f"Frames with Players: {self.processing_stats['frames_with_players']}\n")
                f.write(f"Total Players Detected: {self.processing_stats['total_players_detected']}\n")
                f.write(f"Processing Time: {self.processing_stats['processing_time']:.1f} seconds\n")
                
                if self.processing_stats['total_frames'] > 0:
                    avg_players = self.processing_stats['total_players_detected'] / self.processing_stats['total_frames']
                    f.write(f"Average Players per Frame: {avg_players:.1f}\n")
                
                f.write("\n")
                
                # Grid configuration
                f.write("🔧 GRID CONFIGURATION\n")
                f.write("-" * 20 + "\n")
                f.write(f"Frame Dimensions: {self.grid_mapper.frame_width}x{self.grid_mapper.frame_height}\n")
                f.write(f"Grid Size: {self.grid_mapper.GRID_COLS}x{self.grid_mapper.GRID_ROWS}\n")
                f.write(f"Cell Dimensions: {self.grid_mapper.cell_width:.1f}x{self.grid_mapper.cell_height:.1f} px\n\n")
                
                # Per-frame breakdown (for first 10 frames)
                f.write("🎬 FRAME-BY-FRAME BREAKDOWN (First 10 frames)\n")
                f.write("-" * 40 + "\n")
                for frame_num in sorted(list(self.all_detections.keys())[:10]):
                    detections = self.all_detections[frame_num]
                    f.write(f"Frame {frame_num:04d}: {len(detections)} players detected\n")
                    
                    for i, detection in enumerate(detections):
                        grid_pos = f"({detection.get('grid_x', '?')}, {detection.get('grid_y', '?')})"
                        conf = detection.get('confidence', 0)
                        f.write(f"  Player {i+1}: Grid {grid_pos}, Confidence: {conf:.2f}\n")
                
                if len(self.all_detections) > 10:
                    f.write(f"... and {len(self.all_detections) - 10} more frames\n")
                
                f.write("\n")
                
                # Grid heatmap data
                if self.all_detections:
                    heatmap = self.grid_mapper.create_grid_heatmap(self.all_detections)
                    f.write("🔥 GRID HEATMAP (Player Count per Cell)\n")
                    f.write("-" * 35 + "\n")
                    for row in range(self.grid_mapper.GRID_ROWS):
                        row_str = ""
                        for col in range(self.grid_mapper.GRID_COLS):
                            count = int(heatmap[row, col])
                            row_str += f"{count:3d} "
                        f.write(f"Row {row:2d}: {row_str}\n")
            
            print(f"📋 Summary report saved to {report_path}")
            
        except Exception as e:
            print(f"❌ Failed to create summary report: {e}")
    
    def create_heatmap_visualization(self, filename: str = "player_heatmap.png"):
        """
        Create and save a heatmap visualization.
        
        Args:
            filename: Heatmap image filename
        """
        if not self.all_detections:
            print("⚠️ No detections available for heatmap")
            return
        
        try:
            heatmap = self.grid_mapper.create_grid_heatmap(self.all_detections)
            heatmap_path = os.path.join(self.heatmaps_dir, filename)
            self.grid_mapper.visualize_heatmap(heatmap, save_path=heatmap_path)
            
        except Exception as e:
            print(f"❌ Failed to create heatmap: {e}")
    
    def print_processing_summary(self):
        """Print a summary of processing results."""
        print("\n" + "=" * 60)
        print("⚽ PROCESSING SUMMARY")
        print("=" * 60)
        print(f"📊 Total Frames: {self.processing_stats['total_frames']}")
        print(f"🎯 Frames with Players: {self.processing_stats['frames_with_players']}")
        print(f"👥 Total Players Detected: {self.processing_stats['total_players_detected']}")
        print(f"⏱️  Processing Time: {self.processing_stats['processing_time']:.1f} seconds")
        
        if self.processing_stats['total_frames'] > 0:
            avg_players = self.processing_stats['total_players_detected'] / self.processing_stats['total_frames']
            print(f"📈 Average Players per Frame: {avg_players:.1f}")
        
        print("=" * 60)


def main():
    """Main function to run the football tracking system."""
    parser = argparse.ArgumentParser(description='Football Player Tracking System')
    parser.add_argument('--folder-id', required=True, help='Google Drive folder ID')
    parser.add_argument('--credentials', default='credentials.json', help='Path to Google API credentials')
    parser.add_argument('--service-account', action='store_true', help='Use service account authentication')
    parser.add_argument('--max-frames', type=int, help='Maximum number of frames to process')
    parser.add_argument('--model', default='yolov8n.pt', help='YOLOv8 model to use')
    parser.add_argument('--confidence', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--frames-dir', default='frames', help='Frames directory')
    parser.add_argument('--no-visualizations', action='store_true', help='Skip saving visualizations')
    parser.add_argument('--save-frames', action='store_true', help='Save frames locally')
    parser.add_argument('--local-only', action='store_true', help='Process only local frames (skip Drive)')
    parser.add_argument('--setup-credentials', action='store_true', help='Show credentials setup instructions')
    
    args = parser.parse_args()
    
    # Show setup instructions if requested
    if args.setup_credentials:
        setup_drive_credentials()
        return
    
    # Check if credentials file exists
    if not os.path.exists(args.credentials):
        print(f"❌ Credentials file not found: {args.credentials}")
        print("Use --setup-credentials to see setup instructions")
        return
    
    try:
        # Initialize tracker
        tracker = FootballTracker(
            drive_folder_id=args.folder_id,
            credentials_path=args.credentials,
            use_service_account=args.service_account,
            output_dir=args.output_dir,
            frames_dir=args.frames_dir,
            model_name=args.model,
            confidence_threshold=args.confidence
        )
        
        # Process frames
        if args.local_only:
            stats = tracker.process_from_local_frames(
                save_visualizations=not args.no_visualizations
            )
        else:
            stats = tracker.process_from_drive_streaming(
                max_frames=args.max_frames,
                save_visualizations=not args.no_visualizations,
                save_frames=args.save_frames
            )
        
        # Save results
        print("\n💾 Saving results...")
        tracker.save_results_csv()
        tracker.save_results_json()
        tracker.create_summary_report()
        tracker.create_heatmap_visualization()
        
        # Print summary
        tracker.print_processing_summary()
        
        print(f"\n✅ All results saved to: {args.output_dir}")
        
    except KeyboardInterrupt:
        print("\n⚠️ Processing interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()