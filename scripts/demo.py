"""
Example/Demo script for the Football Player Tracking System.

This script demonstrates how to use the system programmatically
and provides examples for different use cases.
"""

import numpy as np
import cv2
from pathlib import Path

# Import our modules
from src.services.drive_loader import DriveLoader
from src.ml.detector import PlayerDetector
from src.utils.grid_mapper import GridMapper
from src.config.config import get_processing_config


def demo_grid_mapping():
    """Demonstrate grid mapping functionality."""
    print("🎯 Demo: Grid Mapping System")
    print("-" * 40)
    
    # Initialize grid mapper
    mapper = GridMapper()
    
    # Create a demo frame
    demo_frame = np.ones((720, 1280, 3), dtype=np.uint8) * 100  # Gray background
    
    # Add some demo "players" (colored rectangles)
    demo_players = [
        (320, 180, "Team A Player 1"),
        (640, 360, "Team B Player 1"),
        (960, 540, "Team A Player 2"),
        (800, 200, "Team B Player 2"),
        (400, 500, "Referee")
    ]
    
    # Draw demo players and get their positions
    demo_detections = []
    colors = [(0, 255, 0), (0, 0, 255), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    
    for i, (x, y, name) in enumerate(demo_players):
        # Draw player rectangle
        color = colors[i % len(colors)]
        cv2.rectangle(demo_frame, (x-20, y-30), (x+20, y+30), color, -1)
        cv2.putText(demo_frame, name, (x-40, y-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Create detection dictionary
        detection = {
            'x_center': x,
            'y_center': y,
            'width': 40,
            'height': 60,
            'confidence': 0.85,
            'class_name': 'person'
        }
        demo_detections.append(detection)
    
    # Map to grid
    mapped_detections = mapper.map_detections_to_grid(demo_detections)
    
    # Print results
    for i, detection in enumerate(mapped_detections):
        print(f"   {demo_players[i][2]}: Grid ({detection['grid_x']}, {detection['grid_y']})")
    
    # Create visualization
    vis_frame = mapper.draw_grid_on_frame(demo_frame)
    vis_frame = mapper.draw_detections_on_frame(vis_frame, mapped_detections)
    
    # Save demo image
    output_path = "results/demo_grid_mapping.jpg"
    cv2.imwrite(output_path, vis_frame)
    print(f"   💾 Demo visualization saved to {output_path}")
    
    return mapped_detections


def demo_yolo_detection():
    """Demonstrate YOLOv8 detection (if available)."""
    print("\n🤖 Demo: YOLOv8 Detection")
    print("-" * 40)
    
    try:
        # Initialize detector
        detector = PlayerDetector(model_name='yolov8n.pt', confidence_threshold=0.3)
        
        # Create a more realistic test image
        test_image = np.random.randint(50, 200, (720, 1280, 3), dtype=np.uint8)
        
        # Add some simple shapes that might be detected as persons
        # (This is just for demo - real images work much better)
        for i in range(3):
            x = 200 + i * 300
            y = 300 + i * 50
            # Draw a simple person-like shape
            cv2.rectangle(test_image, (x, y), (x+40, y+80), (120, 120, 120), -1)  # Body
            cv2.circle(test_image, (x+20, y-10), 15, (150, 150, 150), -1)  # Head
        
        # Run detection
        detections = detector.detect_players(test_image)
        
        print(f"   Found {len(detections)} detections")
        for i, detection in enumerate(detections):
            print(f"   Detection {i+1}: Confidence {detection['confidence']:.2f}, Class: {detection['class_name']}")
        
        # Save test image with detections
        if detections:
            vis_image = detector.visualize_detections(test_image, detections)
            output_path = "results/demo_yolo_detection.jpg"
            cv2.imwrite(output_path, vis_image)
            print(f"   💾 Detection visualization saved to {output_path}")
        
        return detections
        
    except Exception as e:
        print(f"   ⚠️  Detection demo failed: {e}")
        print("   This is normal if YOLOv8 model hasn't been downloaded yet")
        return []


def demo_heatmap_creation():
    """Demonstrate heatmap creation."""
    print("\n🔥 Demo: Heatmap Generation")
    print("-" * 40)
    
    # Initialize grid mapper
    mapper = GridMapper()
    
    # Create sample detection data across multiple frames
    sample_data = {}
    
    # Simulate 10 frames with various player positions
    for frame in range(1, 11):
        detections = []
        
        # Add some random player positions
        for _ in range(np.random.randint(8, 15)):  # 8-14 players per frame
            x = np.random.randint(100, 1180)
            y = np.random.randint(100, 620)
            
            detection = {
                'x_center': x,
                'y_center': y,
                'width': 40,
                'height': 60,
                'confidence': np.random.uniform(0.5, 0.95)
            }
            detections.append(detection)
        
        # Map to grid
        mapped_detections = mapper.map_detections_to_grid(detections)
        sample_data[frame] = mapped_detections
    
    # Create heatmap
    heatmap = mapper.create_grid_heatmap(sample_data)
    
    # Print heatmap data
    print("   Grid heatmap (player counts per cell):")
    for row in range(min(8, mapper.GRID_ROWS)):  # Show first 8 rows
        row_str = "   "
        for col in range(min(16, mapper.GRID_COLS)):
            count = int(heatmap[row, col])
            row_str += f"{count:2d} "
        print(row_str)
    
    if mapper.GRID_ROWS > 8:
        print("   ... (showing first 8 rows)")
    
    # Save heatmap visualization
    try:
        output_path = "results/demo_heatmap.png"
        mapper.visualize_heatmap(heatmap, save_path=output_path)
        print(f"   💾 Heatmap visualization saved to {output_path}")
    except Exception as e:
        print(f"   ⚠️  Heatmap visualization failed: {e}")
    
    return heatmap


def demo_configuration():
    """Demonstrate configuration system."""
    print("\n⚙️ Demo: Configuration System")
    print("-" * 40)
    
    # Show different processing configurations
    configs = ['fast', 'balanced', 'accurate']
    
    for config_name in configs:
        config = get_processing_config(config_name)
        print(f"   {config_name.upper()} configuration:")
        for key, value in config.items():
            print(f"     {key}: {value}")
        print()


def demo_full_pipeline():
    """Demonstrate the complete pipeline with synthetic data."""
    print("\n🔄 Demo: Complete Pipeline")
    print("-" * 40)
    
    try:
        # Create synthetic frame
        frame = np.ones((720, 1280, 3), dtype=np.uint8) * 80
        
        # Add field lines (simple)
        cv2.line(frame, (640, 0), (640, 720), (255, 255, 255), 3)  # Center line
        cv2.rectangle(frame, (50, 50), (1230, 670), (255, 255, 255), 2)  # Field boundary
        
        # Add some players
        player_positions = [
            (320, 200), (400, 300), (500, 400),  # Team A
            (780, 250), (860, 350), (940, 450),  # Team B
            (640, 360)  # Referee
        ]
        
        detections = []
        for i, (x, y) in enumerate(player_positions):
            # Draw player
            color = (0, 255, 0) if i < 3 else (0, 0, 255) if i < 6 else (255, 255, 0)
            cv2.circle(frame, (x, y), 20, color, -1)
            
            # Create detection
            detection = {
                'x_center': x,
                'y_center': y,
                'width': 40,
                'height': 60,
                'confidence': 0.85 + np.random.uniform(-0.1, 0.1),
                'class_name': 'person'
            }
            detections.append(detection)
        
        # Process through pipeline
        mapper = GridMapper()
        
        # 1. Resize frame
        frame = mapper.resize_frame(frame)
        print(f"   ✅ Frame resized to {frame.shape[1]}x{frame.shape[0]}")
        
        # 2. Map detections to grid
        mapped_detections = mapper.map_detections_to_grid(detections)
        print(f"   ✅ Mapped {len(mapped_detections)} players to grid")
        
        # 3. Create visualization
        vis_frame = mapper.draw_grid_on_frame(frame)
        vis_frame = mapper.draw_detections_on_frame(vis_frame, mapped_detections)
        
        # 4. Save results
        output_path = "results/demo_full_pipeline.jpg"
        cv2.imwrite(output_path, vis_frame)
        print(f"   💾 Pipeline result saved to {output_path}")
        
        # 5. Print statistics
        stats = mapper.get_grid_statistics(mapped_detections)
        print(f"   📊 Statistics: {stats['total_players']} players in {stats['occupied_cells']} cells")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Pipeline demo failed: {e}")
        return False


def main():
    """Run all demos."""
    print("⚽ FOOTBALL TRACKING SYSTEM DEMOS")
    print("=" * 50)
    
    # Create results directory if it doesn't exist
    Path("results").mkdir(exist_ok=True)
    
    # Run demos
    try:
        demo_grid_mapping()
        demo_yolo_detection()
        demo_heatmap_creation()
        demo_configuration()
        demo_full_pipeline()
        
        print("\n✅ ALL DEMOS COMPLETED!")
        print("\n📁 Check the 'results/' folder for generated demo files")
        print("🚀 You're ready to process real football footage!")
        
    except Exception as e:
        print(f"\n❌ Demo error: {e}")
        print("   Some components may need additional setup")


if __name__ == "__main__":
    main()