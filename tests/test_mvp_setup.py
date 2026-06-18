"""
Test script to verify all MVP modules are working correctly
Run this after installing dependencies to check the setup
"""

import sys
import importlib

def test_imports():
    """Test if all required modules can be imported"""
    print("=" * 60)
    print("TESTING MVP MODULE IMPORTS")
    print("=" * 60)
    print()
    
    modules = {
        'Core Dependencies': [
            ('numpy', 'NumPy'),
            ('cv2', 'OpenCV'),
            ('torch', 'PyTorch'),
            ('ultralytics', 'Ultralytics YOLO'),
            ('filterpy', 'FilterPy'),
            ('scipy', 'SciPy'),
            ('sklearn', 'scikit-learn'),
        ],
        'MVP Modules': [
            ('config_enhanced', 'Enhanced Configuration'),
            ('detector', 'Player Detector'),
            ('pitch_mapper', 'Pitch Mapper'),
            ('tracker', 'Multi-Object Tracker'),
            ('reid_extractor', 'ReID Extractor'),
            ('event_detector', 'Event Detector'),
            ('tactical_analytics', 'Tactical Analytics'),
            ('schemas', 'JSON Schemas'),
            ('main_mvp', 'Main Pipeline'),
        ]
    }
    
    all_passed = True
    
    for category, module_list in modules.items():
        print(f"\n{category}:")
        print("-" * 60)
        
        for module_name, display_name in module_list:
            try:
                importlib.import_module(module_name)
                print(f"  ✅ {display_name:30s} OK")
            except ImportError as e:
                print(f"  ❌ {display_name:30s} FAILED - {e}")
                all_passed = False
            except Exception as e:
                print(f"  ⚠️  {display_name:30s} ERROR - {e}")
                all_passed = False
    
    print()
    print("=" * 60)
    if all_passed:
        print("✅ ALL TESTS PASSED!")
        print("=" * 60)
        return True
    else:
        print("❌ SOME TESTS FAILED - Check errors above")
        print("=" * 60)
        return False


def test_gpu():
    """Test GPU availability"""
    print("\n" + "=" * 60)
    print("TESTING GPU AVAILABILITY")
    print("=" * 60)
    print()
    
    try:
        import torch
        
        cuda_available = torch.cuda.is_available()
        print(f"CUDA Available: {cuda_available}")
        
        if cuda_available:
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"GPU Count: {torch.cuda.device_count()}")
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            print()
            print("✅ GPU is ready for processing!")
        else:
            print()
            print("⚠️  No GPU detected - will use CPU (slower)")
            print("   To enable GPU:")
            print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        
        print("=" * 60)
        return cuda_available
        
    except Exception as e:
        print(f"❌ Error checking GPU: {e}")
        print("=" * 60)
        return False


def test_yolo_model():
    """Test if YOLO model can be loaded"""
    print("\n" + "=" * 60)
    print("TESTING YOLO MODEL")
    print("=" * 60)
    print()
    
    try:
        from ultralytics import YOLO
        import os
        
        # Check for model files
        models = ['yolov8x.pt', 'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt']
        found_models = []
        
        for model_name in models:
            if os.path.exists(model_name):
                found_models.append(model_name)
            elif os.path.exists(f'models/{model_name}'):
                found_models.append(f'models/{model_name}')
        
        if found_models:
            print(f"✅ Found models: {', '.join(found_models)}")
            
            # Try to load the first found model
            print(f"\nTesting model load: {found_models[0]}...")
            model = YOLO(found_models[0])
            print(f"✅ Model loaded successfully!")
            print(f"   Device: {model.device}")
            
            # Test inference
            print("\nTesting inference on dummy image...")
            import numpy as np
            dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
            results = model(dummy_image, verbose=False)
            print("✅ Inference test passed!")
            
            print()
            print("=" * 60)
            print("✅ YOLO MODEL IS READY!")
            print("=" * 60)
            return True
        else:
            print("❌ No YOLO models found!")
            print("\nTo download YOLOv8x (recommended):")
            print("  Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt' -OutFile 'yolov8x.pt'")
            print("\nOr download YOLOv8n (faster, less accurate):")
            print("  Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt' -OutFile 'yolov8n.pt'")
            print()
            print("=" * 60)
            return False
            
    except Exception as e:
        print(f"❌ Error testing YOLO: {e}")
        print()
        print("=" * 60)
        return False


def test_module_functionality():
    """Test basic functionality of each module"""
    print("\n" + "=" * 60)
    print("TESTING MODULE FUNCTIONALITY")
    print("=" * 60)
    print()
    
    tests_passed = []
    tests_failed = []
    
    # Test 1: Detector
    try:
        print("Testing Detector...")
        from src.ml.detector import PlayerDetector
        import numpy as np
        
        detector = PlayerDetector(model_name='yolov8n.pt', confidence_threshold=0.3)
        test_image = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        detections = detector.detect_players(test_image)
        print(f"  ✅ Detector working (found {len(detections)} detections on random image)")
        tests_passed.append('Detector')
    except Exception as e:
        print(f"  ❌ Detector failed: {e}")
        tests_failed.append('Detector')
    
    # Test 2: PitchMapper
    try:
        print("Testing PitchMapper...")
        from src.ml.pitch_mapper import PitchMapper
        
        mapper = PitchMapper()
        world_pos = mapper.world_to_grid([52.5, 34.0])  # Center of pitch
        print(f"  ✅ PitchMapper working (center maps to grid {world_pos})")
        tests_passed.append('PitchMapper')
    except Exception as e:
        print(f"  ❌ PitchMapper failed: {e}")
        tests_failed.append('PitchMapper')
    
    # Test 3: Tracker
    try:
        print("Testing Tracker...")
        from src.ml.tracker import MultiObjectTracker
        
        tracker = MultiObjectTracker()
        result = tracker.update([[100, 100, 150, 200, 0.9, 0]], [[200, 180, 210, 190, 0.7]])
        print(f"  ✅ Tracker working ({len(result['players'])} players tracked)")
        tests_passed.append('Tracker')
    except Exception as e:
        print(f"  ❌ Tracker failed: {e}")
        tests_failed.append('Tracker')
    
    # Test 4: EventDetector
    try:
        print("Testing EventDetector...")
        from src.ml.event_detector import EventDetector
        
        detector = EventDetector()
        events = detector.update([20, 34], [0, 0], [{'track_id': 1, 'position': [20, 34], 'team': 0}], 1)
        print(f"  ✅ EventDetector working ({len(events)} events)")
        tests_passed.append('EventDetector')
    except Exception as e:
        print(f"  ❌ EventDetector failed: {e}")
        tests_failed.append('EventDetector')
    
    # Test 5: TacticalAnalyzer
    try:
        print("Testing TacticalAnalyzer...")
        from src.ml.tactical_analytics import TacticalAnalyzer
        
        analyzer = TacticalAnalyzer()
        result = analyzer.analyze_frame([
            {'track_id': 1, 'position': [20, 30], 'team': 0},
            {'track_id': 2, 'position': [80, 30], 'team': 1}
        ], [40, 34])
        print(f"  ✅ TacticalAnalyzer working")
        tests_passed.append('TacticalAnalyzer')
    except Exception as e:
        print(f"  ❌ TacticalAnalyzer failed: {e}")
        tests_failed.append('TacticalAnalyzer')
    
    # Test 6: Schemas
    try:
        print("Testing Schemas...")
        from src.types.schemas import FrameDataSchema
        
        frame = FrameDataSchema.format(1, 0.0, [], None)
        valid = FrameDataSchema.validate(frame)
        print(f"  ✅ Schemas working (validation: {valid})")
        tests_passed.append('Schemas')
    except Exception as e:
        print(f"  ❌ Schemas failed: {e}")
        tests_failed.append('Schemas')
    
    print()
    print("=" * 60)
    print(f"✅ Passed: {len(tests_passed)}/{len(tests_passed) + len(tests_failed)}")
    if tests_failed:
        print(f"❌ Failed: {', '.join(tests_failed)}")
    print("=" * 60)
    
    return len(tests_failed) == 0


def main():
    """Run all tests"""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 12 + "MVP SYSTEM VERIFICATION TEST" + " " * 18 + "║")
    print("╚" + "=" * 58 + "╝")
    
    results = {}
    
    # Test imports
    results['imports'] = test_imports()
    
    # Test GPU
    results['gpu'] = test_gpu()
    
    # Test YOLO
    results['yolo'] = test_yolo_model()
    
    # Test modules (only if imports passed)
    if results['imports']:
        results['modules'] = test_module_functionality()
    else:
        print("\n⚠️  Skipping module tests due to import failures")
        results['modules'] = False
    
    # Final summary
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 18 + "FINAL SUMMARY" + " " * 27 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    status_symbol = lambda x: "✅" if x else "❌"
    
    print(f"{status_symbol(results['imports'])} Module Imports")
    print(f"{status_symbol(results['gpu'])} GPU Availability")
    print(f"{status_symbol(results['yolo'])} YOLO Model")
    print(f"{status_symbol(results['modules'])} Module Functionality")
    
    print()
    
    all_passed = all(results.values())
    
    if all_passed:
        print("=" * 60)
        print("🎉 ALL SYSTEMS GO! MVP IS READY TO USE!")
        print("=" * 60)
        print()
        print("Next steps:")
        print("  1. python main_mvp.py --source test_video.mp4 --output results")
        print("  2. Check results/ directory for outputs")
        print("  3. See QUICKSTART.md for more usage examples")
        print()
    else:
        print("=" * 60)
        print("⚠️  SOME ISSUES DETECTED - See errors above")
        print("=" * 60)
        print()
        print("Fix issues and run this test again:")
        print("  python test_mvp_setup.py")
        print()
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
