"""
Setup and installation script for the Football Player Tracking System.

This script helps users set up the environment and get started quickly.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def print_header():
    """Print welcome header."""
    print("⚽" + "="*58 + "⚽")
    print("    FOOTBALL PLAYER TRACKING SYSTEM SETUP")
    print("⚽" + "="*58 + "⚽")
    print()


def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python {version.major}.{version.minor} detected.")
        print("   Python 3.8 or higher is required.")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True


def install_dependencies():
    """Install required Python packages."""
    print("\n📦 Installing Python dependencies...")
    
    try:
        # Upgrade pip first
        print("   Upgrading pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        
        # Install requirements
        print("   Installing project dependencies...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        
        print("✅ All dependencies installed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False


def check_gpu_support():
    """Check for GPU support and recommend PyTorch installation."""
    print("\n🖥️ Checking GPU support...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ CUDA GPU detected: {gpu_name} ({gpu_count} GPU(s))")
            print("   YOLOv8 will use GPU acceleration automatically")
        else:
            print("ℹ️  No CUDA GPU detected - using CPU")
            print("   Consider GPU for faster processing on large datasets")
    except ImportError:
        print("⚠️  PyTorch not installed yet - will be installed with ultralytics")


def create_directories():
    """Create necessary directories."""
    print("\n📁 Creating project directories...")
    
    dirs = ['frames', 'results']
    for dir_name in dirs:
        os.makedirs(dir_name, exist_ok=True)
        print(f"   ✅ Created {dir_name}/ directory")


def download_test_model():
    """Download and test YOLOv8 model."""
    print("\n🤖 Testing YOLOv8 model download...")
    
    try:
        from ultralytics import YOLO
        
        print("   Downloading YOLOv8 nano model (this may take a moment)...")
        model = YOLO('yolov8n.pt')
        print("✅ YOLOv8 model downloaded and ready!")
        
        # Test inference
        import numpy as np
        test_image = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model(test_image, verbose=False)
        print("✅ Model inference test passed!")
        
        return True
        
    except Exception as e:
        print(f"⚠️  Model test failed: {e}")
        print("   The model will download automatically on first use")
        return False


def check_credentials_setup():
    """Check for Google Drive credentials."""
    print("\n🔑 Checking Google Drive credentials...")
    
    cred_files = ['credentials.json', 'service_account.json']
    found_creds = False
    
    for cred_file in cred_files:
        if os.path.exists(cred_file):
            print(f"✅ Found {cred_file}")
            found_creds = True
            break
    
    if not found_creds:
        print("⚠️  No credentials file found")
        print("   You'll need to set up Google Drive API access")
        print("   Run: python main.py --setup-credentials")


def run_quick_test():
    """Run a quick system test."""
    print("\n🧪 Running quick system test...")
    
    try:
        # Test imports
        from src.services.drive_loader import DriveLoader
        from src.ml.detector import PlayerDetector
        from src.utils.grid_mapper import GridMapper
        from src.config.config import validate_config
        
        print("   ✅ All modules imported successfully")
        
        # Test configuration
        if validate_config():
            print("   ✅ Configuration validation passed")
        
        print("✅ System test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ System test failed: {e}")
        return False


def print_next_steps():
    """Print instructions for next steps."""
    print("\n" + "="*60)
    print("🎉 SETUP COMPLETED!")
    print("="*60)
    print()
    print("📋 NEXT STEPS:")
    print()
    print("1. 🔑 Set up Google Drive API credentials:")
    print("   python main.py --setup-credentials")
    print()
    print("2. 📁 Get your Google Drive folder ID:")
    print("   - Open your folder in Google Drive")
    print("   - Copy the ID from the URL")
    print()
    print("3. 🚀 Run the system:")
    print("   python main.py --folder-id YOUR_FOLDER_ID --credentials credentials.json")
    print()
    print("4. 📖 Read the documentation:")
    print("   - Check README.md for detailed usage instructions")
    print("   - Review config.py for customization options")
    print()
    print("🆘 TROUBLESHOOTING:")
    print("   - Run with --max-frames 5 to test with small batch")
    print("   - Check the README.md troubleshooting section")
    print("   - Use --help to see all available options")
    print()
    print("⚽ Ready to track some football players! ⚽")
    print("="*60)


def main():
    """Main setup function."""
    print_header()
    
    # System checks
    if not check_python_version():
        sys.exit(1)
    
    # Installation steps
    success = True
    
    if not install_dependencies():
        success = False
    
    check_gpu_support()
    create_directories()
    
    if success:
        download_test_model()
        check_credentials_setup()
        
        if run_quick_test():
            print_next_steps()
        else:
            print("\n⚠️  Setup completed with warnings")
            print("   Some components may need manual configuration")
    else:
        print("\n❌ Setup failed")
        print("   Please resolve the issues above and try again")
        sys.exit(1)


if __name__ == "__main__":
    main()