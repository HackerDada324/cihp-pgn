#!/usr/bin/env python3
"""
Setup script for PyTorch PGN
Replaces TensorFlow dependencies with PyTorch
"""
import os
import sys
import subprocess
import argparse
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 7):
        logger.error("Python 3.7 or higher is required")
        return False
    logger.info(f"✅ Python version: {sys.version}")
    return True


def check_cuda_availability():
    """Check if CUDA is available"""
    try:
        import torch
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            current_device = torch.cuda.current_device()
            device_name = torch.cuda.get_device_name(current_device)
            logger.info(f"✅ CUDA available: {device_count} device(s)")
            logger.info(f"   Current device: {device_name}")
            return True
        else:
            logger.warning("⚠️  CUDA not available, will use CPU")
            return False
    except ImportError:
        logger.warning("⚠️  PyTorch not installed yet")
        return False


def install_pytorch_cuda():
    """Install PyTorch with CUDA support"""
    logger.info("Installing PyTorch with CUDA support...")
    
    # PyTorch installation command for CUDA 11.8
    cmd = [
        sys.executable, "-m", "pip", "install", 
        "torch", "torchvision", "torchaudio", 
        "--index-url", "https://download.pytorch.org/whl/cu118"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        logger.info("✅ PyTorch with CUDA installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Failed to install PyTorch with CUDA: {e}")
        logger.info("Trying CPU-only installation...")
        return install_pytorch_cpu()


def install_pytorch_cpu():
    """Install PyTorch CPU-only version"""
    logger.info("Installing PyTorch CPU-only version...")
    
    cmd = [sys.executable, "-m", "pip", "install", "torch", "torchvision", "torchaudio"]
    
    try:
        subprocess.run(cmd, check=True)
        logger.info("✅ PyTorch CPU-only installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Failed to install PyTorch: {e}")
        return False


def install_requirements():
    """Install other requirements"""
    logger.info("Installing additional requirements...")
    
    requirements_file = "requirements_pytorch.txt"
    
    if not os.path.exists(requirements_file):
        logger.error(f"Requirements file not found: {requirements_file}")
        return False
    
    cmd = [sys.executable, "-m", "pip", "install", "-r", requirements_file]
    
    try:
        subprocess.run(cmd, check=True)
        logger.info("✅ Additional requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Failed to install requirements: {e}")
        return False


def create_directories():
    """Create necessary directories"""
    directories = [
        "checkpoint/CIHP_pgn_pytorch",
        "logs/CIHP_pgn_pytorch", 
        "results/pytorch",
        "test_results/pytorch"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"✅ Created directory: {directory}")


def verify_installation():
    """Verify PyTorch installation"""
    try:
        import torch
        import torchvision
        import cv2
        import numpy as np
        from PIL import Image
        
        logger.info("✅ Core dependencies verified:")
        logger.info(f"   PyTorch: {torch.__version__}")
        logger.info(f"   Torchvision: {torchvision.__version__}")
        logger.info(f"   OpenCV: {cv2.__version__}")
        logger.info(f"   NumPy: {np.__version__}")
        
        # Test CUDA
        if torch.cuda.is_available():
            logger.info(f"   CUDA: {torch.version.cuda}")
            logger.info(f"   cuDNN: {torch.backends.cudnn.version()}")
        
        return True
        
    except ImportError as e:
        logger.error(f"❌ Import error: {e}")
        return False


def test_model_import():
    """Test if our PyTorch model can be imported"""
    try:
        sys.path.append('utils')
        from utils.model_pgn_pytorch import PGNModel
        
        # Test model creation
        model = PGNModel(n_classes=20)
        logger.info(f"✅ PGN model created successfully")
        logger.info(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Model import failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Setup PyTorch PGN environment')
    parser.add_argument('--cpu-only', action='store_true', help='Install CPU-only version of PyTorch')
    parser.add_argument('--skip-pytorch', action='store_true', help='Skip PyTorch installation')
    parser.add_argument('--test-only', action='store_true', help='Only run tests, skip installation')
    
    args = parser.parse_args()
    
    logger.info("🚀 Setting up PyTorch PGN environment...")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    if not args.test_only:
        # Install PyTorch
        if not args.skip_pytorch:
            if args.cpu_only:
                success = install_pytorch_cpu()
            else:
                success = install_pytorch_cuda()
            
            if not success:
                logger.error("❌ PyTorch installation failed")
                sys.exit(1)
        
        # Install other requirements
        if not install_requirements():
            logger.error("❌ Requirements installation failed")
            sys.exit(1)
        
        # Create directories
        create_directories()
    
    # Verify installation
    if not verify_installation():
        logger.error("❌ Installation verification failed")
        sys.exit(1)
    
    # Test model import
    if not test_model_import():
        logger.error("❌ Model import test failed")
        sys.exit(1)
    
    # Check CUDA
    check_cuda_availability()
    
    logger.info("🎉 PyTorch PGN setup completed successfully!")
    logger.info("")
    logger.info("Next steps:")
    logger.info("1. Prepare your dataset in the datasets/CIHP directory")
    logger.info("2. Run training: python train_pgn_pytorch_main.py")
    logger.info("3. Run inference: python inference_pytorch_main.py --model_path <checkpoint>")
    logger.info("4. Run testing: python test_pytorch_main.py --model_path <checkpoint>")


if __name__ == "__main__":
    main()
