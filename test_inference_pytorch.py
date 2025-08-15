#!/usr/bin/env python3
"""
PyTorch inference script for CIHP PGN model
"""
import os
import sys
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

from model_pgn_pytorch import PGNModel


def load_and_preprocess_image(image_path, input_size=(512, 512)):
    """Load and preprocess image for inference"""
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to input size
        image = cv2.resize(image, input_size)
        
        # Normalize to [0, 1] and then apply ImageNet normalization
        image = image.astype(np.float32) / 255.0
        
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        
        # Convert to tensor and add batch dimension
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
        
        return image
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None


def visualize_results(original_image, parsing_output, edge_output, save_path=None):
    """Visualize the inference results"""
    try:
        # Convert tensors to numpy
        if isinstance(original_image, torch.Tensor):
            # Denormalize
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            original_image = original_image * std + mean
            original_image = torch.clamp(original_image, 0, 1)
            original_image = original_image.squeeze().permute(1, 2, 0).numpy()
        
        if isinstance(parsing_output, torch.Tensor):
            parsing_output = parsing_output.squeeze().numpy()
        
        if isinstance(edge_output, torch.Tensor):
            edge_output = torch.sigmoid(edge_output).squeeze().numpy()
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Parsing output
        parsing_vis = np.argmax(parsing_output, axis=0)
        axes[1].imshow(parsing_vis, cmap='nipy_spectral')
        axes[1].set_title('Human Parsing')
        axes[1].axis('off')
        
        # Edge output
        axes[2].imshow(edge_output, cmap='gray')
        axes[2].set_title('Edge Detection')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Results saved to: {save_path}")
        
        plt.show()
        
    except Exception as e:
        print(f"Error visualizing results: {e}")
        import traceback
        traceback.print_exc()


def main():
    print("🚀 Starting PyTorch inference test...")
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Model parameters
    num_classes = 20
    input_size = (512, 512)
    
    # Find a sample image
    image_dir = "instance-level_human_parsing/Training/Images"
    
    # Get first available image
    if os.path.exists(image_dir):
        image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]
        if image_files:
            sample_image = os.path.join(image_dir, image_files[0])
            print(f"Using sample image: {sample_image}")
        else:
            print("No .jpg files found in training images directory")
            return
    else:
        print(f"Image directory not found: {image_dir}")
        return
    
    try:
        # Load and preprocess image
        print("Loading and preprocessing image...")
        input_image = load_and_preprocess_image(sample_image, input_size)
        if input_image is None:
            return
        
        input_image = input_image.to(device)
        
        print("Creating model...")
        # Create model
        model = PGNModel(n_classes=num_classes).to(device)
        
        print("Loading weights...")
        # Try to load saved weights
        checkpoint_paths = [
            "checkpoint/CIHP_pgn_pytorch/best_checkpoint.pth",
            "checkpoint/CIHP_pgn_pytorch/latest_checkpoint.pth"
        ]
        
        model_loaded = False
        for checkpoint_path in checkpoint_paths:
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Loaded weights from: {checkpoint_path}")
                model_loaded = True
                break
        
        if not model_loaded:
            print("⚠️ No checkpoint found, using random weights")
        
        print("Running inference...")
        # Set model to evaluation mode
        model.eval()
        
        # Run inference
        with torch.no_grad():
            outputs = model(input_image)
        
        print("Inference completed successfully!")
        
        # Get main outputs
        parsing_output = outputs['parsing_fc']  # Main parsing output
        edge_output = outputs['edge_fc']        # Main edge output
        
        print(f"Parsing output shape: {parsing_output.shape}")
        print(f"Edge output shape: {edge_output.shape}")
        
        # Visualize results
        print("Creating visualization...")
        visualize_results(input_image.cpu(), parsing_output.cpu(), edge_output.cpu(), 
                         save_path="inference_results_pytorch.png")
        
        print("🎉 PyTorch inference test completed successfully!")
        
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
