"""
Enhanced demo script to test improved player detection efficiency.

This script demonstrates the enhanced detection capabilities with
optimized parameters for football player detection.
"""

import numpy as np
import cv2
from pathlib import Path

# Import our modules
from src.ml.detector import PlayerDetector
from src.utils.grid_mapper import GridMapper
from src.config.config import get_processing_config


def test_enhanced_detection():
    """Test the enhanced detection system with optimized parameters."""
    print("🚀 Testing Enhanced Player Detection")
    print("=" * 50)
    
    try:
        # Initialize detector with optimized settings
        print("🔧 Initializing enhanced detector...")
        detector = PlayerDetector(
            model_name='yolov8s.pt',  # Better model for accuracy
            confidence_threshold=0.2   # Lower threshold for more detections
        )
        
        # Create a more realistic test image with multiple "players"
        print("🖼️ Creating test football field image...")
        frame = create_football_field_image()
        
        # Test basic detection
        print("\n📊 Running basic detection...")
        basic_detections = detector.detect_players(frame, use_multi_scale=False, augment=False)
        print(f"   Basic detection found: {len(basic_detections)} objects")
        
        # Test enhanced detection
        print("\n🔍 Running enhanced detection (multi-scale + augmentation)...")
        enhanced_detections = detector.detect_players(frame, use_multi_scale=True, augment=True)
        print(f"   Enhanced detection found: {len(enhanced_detections)} objects")
        
        # Apply football-specific filtering
        print("\n⚽ Applying football-specific filtering...")
        filtered_detections = detector.filter_football_players(
            enhanced_detections,
            image_width=frame.shape[1],
            image_height=frame.shape[0]
        )
        print(f"   After filtering: {len(filtered_detections)} players")
        
        # Apply NMS
        print("\n🔄 Applying Non-Maximum Suppression...")
        final_detections = detector.non_max_suppression(filtered_detections, iou_threshold=0.3)
        print(f"   Final detections: {len(final_detections)} players")
        
        # Create visualization
        print("\n🎨 Creating visualization...")
        vis_frame = detector.visualize_detections(frame, final_detections, show_confidence=True)
        
        # Add grid overlay
        mapper = GridMapper()
        vis_frame = mapper.draw_grid_on_frame(vis_frame)
        mapped_detections = mapper.map_detections_to_grid(final_detections)
        vis_frame = mapper.draw_detections_on_frame(vis_frame, mapped_detections, draw_grid_highlights=True)
        
        # Save results
        output_path = "results/enhanced_detection_test.jpg"
        cv2.imwrite(output_path, vis_frame)
        print(f"   💾 Enhanced detection test saved to {output_path}")
        
        # Print detailed results
        print("\n📋 Detection Results:")
        for i, detection in enumerate(final_detections):
            grid_pos = mapped_detections[i] if i < len(mapped_detections) else {}
            print(f"   Player {i+1}: Confidence {detection['confidence']:.3f}, "
                  f"Grid ({grid_pos.get('grid_x', '?')}, {grid_pos.get('grid_y', '?')}), "
                  f"Size: {detection['width']:.0f}x{detection['height']:.0f}")
        
        return len(final_detections)
        
    except Exception as e:
        print(f"❌ Enhanced detection test failed: {e}")
        return 0


def create_football_field_image():
    """Create a synthetic football field image with multiple player-like objects."""
    # Create green field background
    frame = np.ones((720, 1280, 3), dtype=np.uint8) * 60  # Dark green
    frame[:, :, 1] = 120  # Make it more green
    
    # Add field markings
    # Center line
    cv2.line(frame, (640, 50), (640, 670), (255, 255, 255), 3)
    
    # Field boundaries
    cv2.rectangle(frame, (50, 50), (1230, 670), (255, 255, 255), 2)
    
    # Center circle
    cv2.circle(frame, (640, 360), 80, (255, 255, 255), 2)
    
    # Goal areas
    cv2.rectangle(frame, (50, 250), (150, 470), (255, 255, 255), 2)
    cv2.rectangle(frame, (1130, 250), (1230, 470), (255, 255, 255), 2)
    
    # Add various "players" at different sizes and positions
    player_positions = [
        # Close players (larger)
        (300, 500, 25, 45, (0, 0, 255)),     # Red team player
        (400, 450, 24, 44, (255, 0, 0)),     # Blue team player  
        (500, 480, 26, 47, (0, 0, 255)),     # Red team player
        (600, 420, 25, 46, (255, 0, 0)),     # Blue team player
        
        # Medium distance players
        (800, 350, 20, 38, (0, 0, 255)),     # Red team player
        (900, 380, 19, 37, (255, 0, 0)),     # Blue team player
        (750, 300, 21, 39, (0, 0, 255)),     # Red team player
        (850, 320, 20, 38, (255, 0, 0)),     # Blue team player
        
        # Distant players (smaller)
        (200, 200, 15, 28, (0, 0, 255)),     # Red team player
        (1000, 180, 14, 27, (255, 0, 0)),    # Blue team player
        (350, 250, 16, 29, (0, 0, 255)),     # Red team player
        (950, 240, 15, 28, (255, 0, 0)),     # Blue team player
        
        # Very distant players (very small)
        (180, 150, 10, 20, (0, 0, 255)),     # Red team player
        (1100, 140, 9, 19, (255, 0, 0)),     # Blue team player
        (280, 120, 11, 21, (0, 0, 255)),     # Red team player
        
        # Goalkeeper
        (100, 360, 22, 40, (255, 255, 0)),   # Yellow goalkeeper
        (1180, 360, 22, 40, (255, 255, 0)),  # Yellow goalkeeper
        
        # Referee
        (640, 300, 18, 35, (128, 128, 128)), # Gray referee
    ]
    
    # Draw players
    for x, y, w, h, color in player_positions:
        # Draw body (rectangle)
        cv2.rectangle(frame, (x - w//2, y - h//2), (x + w//2, y + h//2), color, -1)
        
        # Draw head (circle)
        head_radius = max(6, w//4)
        cv2.circle(frame, (x, y - h//2 - head_radius), head_radius, color, -1)
        
        # Add some noise/texture to make it more realistic
        noise = np.random.randint(-20, 20, (h + 2*head_radius, w, 3))
        y1, y2 = max(0, y - h//2 - 2*head_radius), min(720, y + h//2)
        x1, x2 = max(0, x - w//2), min(1280, x + w//2)
        
        if y2 > y1 and x2 > x1:
            region = frame[y1:y2, x1:x2]
            noise_region = noise[:y2-y1, :x2-x1]
            frame[y1:y2, x1:x2] = np.clip(region.astype(int) + noise_region, 0, 255).astype(np.uint8)
    
    # Add some crowd/background elements (should be filtered out)
    # Stands/crowd in upper part
    for i in range(20):
        x = np.random.randint(100, 1180)
        y = np.random.randint(20, 80)  # Upper edge
        cv2.circle(frame, (x, y), 3, (100, 100, 100), -1)
    
    # Add some field texture
    for _ in range(100):
        x = np.random.randint(0, 1280)
        y = np.random.randint(0, 720)
        frame[y, x] = np.clip(frame[y, x] + np.random.randint(-30, 30, 3), 0, 255)
    
    return frame


def test_different_configurations():
    """Test different detection configurations."""
    print("\n🔧 Testing Different Configurations")
    print("=" * 50)
    
    configs = ['fast', 'balanced', 'accurate']
    results = {}
    
    # Create test image
    test_image = create_football_field_image()
    
    for config_name in configs:
        try:
            print(f"\n📊 Testing {config_name.upper()} configuration...")
            
            # Get configuration
            config = get_processing_config(config_name)
            
            # Initialize detector with config
            detector = PlayerDetector(
                model_name=config['model'],
                confidence_threshold=config['confidence_threshold']
            )
            
            # Run detection
            detections = detector.detect_players(test_image, use_multi_scale=True, augment=True)
            filtered_detections = detector.filter_football_players(detections, 1280, 720)
            final_detections = detector.non_max_suppression(filtered_detections)
            
            results[config_name] = len(final_detections)
            print(f"   {config_name.capitalize()} config detected: {len(final_detections)} players")
            
        except Exception as e:
            print(f"   ❌ {config_name} configuration failed: {e}")
            results[config_name] = 0
    
    print(f"\n📈 Configuration Comparison:")
    for config, count in results.items():
        print(f"   {config.capitalize()}: {count} players detected")
    
    return results


def benchmark_detection_speed():
    """Benchmark the detection speed with different settings."""
    print("\n⏱️ Benchmarking Detection Speed")
    print("=" * 50)
    
    try:
        import time
        
        # Create test image
        test_image = create_football_field_image()
        
        # Initialize detector
        detector = PlayerDetector(model_name='yolov8n.pt', confidence_threshold=0.2)
        
        # Test basic detection speed
        print("🔍 Testing basic detection speed...")
        start_time = time.time()
        for _ in range(5):
            _ = detector.detect_players(test_image, use_multi_scale=False, augment=False)
        basic_time = (time.time() - start_time) / 5
        
        # Test enhanced detection speed
        print("🚀 Testing enhanced detection speed...")
        start_time = time.time()
        for _ in range(5):
            detections = detector.detect_players(test_image, use_multi_scale=True, augment=True)
            _ = detector.filter_football_players(detections, 1280, 720)
        enhanced_time = (time.time() - start_time) / 5
        
        print(f"\n📊 Speed Comparison:")
        print(f"   Basic detection: {basic_time:.3f} seconds per frame")
        print(f"   Enhanced detection: {enhanced_time:.3f} seconds per frame")
        print(f"   Speed overhead: {((enhanced_time - basic_time) / basic_time * 100):.1f}%")
        
        return basic_time, enhanced_time
        
    except Exception as e:
        print(f"   ❌ Speed benchmark failed: {e}")
        return 0, 0


def main():
    """Run all enhanced detection tests."""
    print("⚽ ENHANCED FOOTBALL PLAYER DETECTION TESTS")
    print("=" * 60)
    
    # Create results directory
    Path("results").mkdir(exist_ok=True)
    
    try:
        # Test enhanced detection
        player_count = test_enhanced_detection()
        
        # Test different configurations
        config_results = test_different_configurations()
        
        # Benchmark speed
        basic_speed, enhanced_speed = benchmark_detection_speed()
        
        print(f"\n" + "=" * 60)
        print("🎉 ENHANCED DETECTION TESTS COMPLETED!")
        print("=" * 60)
        print(f"✅ Enhanced detection found: {player_count} players")
        print(f"📊 Best configuration: {max(config_results, key=config_results.get) if config_results else 'Unknown'}")
        print(f"⏱️ Processing time: {enhanced_speed:.3f}s per frame")
        print("\n📁 Check 'results/enhanced_detection_test.jpg' for visualization")
        print("🚀 Your enhanced detection system is ready!")
        
    except Exception as e:
        print(f"\n❌ Enhanced detection tests failed: {e}")


if __name__ == "__main__":
    main()