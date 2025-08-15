#!/usr/bin/env python3
"""
PyTorch inference script for PGN
Converted from TensorFlow version with GPU support
"""
import os
import sys
import argparse
import logging
import time
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

from utils.model_pgn_pytorch import PGNModel
from utils.data_loader_pytorch_main import create_inference_dataloader

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PGNInference:
    """PyTorch inference for PGN model"""
    
    def __init__(self, model_path: str, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load model
        self.model = PGNModel(n_classes=config['n_classes']).to(self.device)
        self.load_model(model_path)
        self.model.eval()
        
        # Setup colormap for visualization
        self.colormap = self.create_colormap()
        
        logger.info("Model loaded and ready for inference")
    
    def load_model(self, model_path: str):
        """Load model from checkpoint"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        
        logger.info(f"Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Assume the file contains only the model state dict
            self.model.load_state_dict(checkpoint)
        
        logger.info("✅ Model loaded successfully")
    
    def create_colormap(self) -> np.ndarray:
        """Create colormap for visualization"""
        # CIHP human parsing colormap
        colormap = np.array([
            [0, 0, 0],        # background
            [128, 0, 0],      # hat
            [255, 0, 0],      # hair
            [0, 85, 0],       # glove
            [170, 0, 51],     # sunglasses
            [255, 85, 0],     # upperclothes
            [0, 0, 85],       # dress
            [0, 119, 221],    # coat
            [85, 85, 0],      # socks
            [0, 85, 85],      # pants
            [85, 51, 0],      # jumpsuits
            [52, 86, 128],    # scarf
            [0, 128, 0],      # skirt
            [0, 0, 255],      # face
            [51, 170, 221],   # left-arm
            [0, 255, 255],    # right-arm
            [85, 255, 170],   # left-leg
            [170, 255, 85],   # right-leg
            [255, 255, 0],    # left-shoe
            [255, 170, 0]     # right-shoe
        ], dtype=np.uint8)
        
        return colormap
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Preprocess single image for inference"""
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]
        
        # Resize to input size
        image_resized = cv2.resize(image, self.config['input_size'][::-1])
        
        # Normalize (ImageNet normalization)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        image_normalized = (image_resized.astype(np.float32) / 255.0 - mean) / std
        
        # Convert to tensor and add batch dimension
        image_tensor = torch.from_numpy(image_normalized.transpose(2, 0, 1)).unsqueeze(0)
        
        return image_tensor, original_size
    
    def postprocess_prediction(self, prediction: torch.Tensor, original_size: Tuple[int, int]) -> np.ndarray:
        """Postprocess prediction to original image size"""
        # Get prediction probabilities
        probabilities = F.softmax(prediction, dim=1)
        
        # Get predicted classes
        predicted_classes = torch.argmax(probabilities, dim=1).squeeze().cpu().numpy()
        
        # Resize to original size
        predicted_resized = cv2.resize(
            predicted_classes.astype(np.uint8),
            (original_size[1], original_size[0]),
            interpolation=cv2.INTER_NEAREST
        )
        
        return predicted_resized
    
    def colorize_prediction(self, prediction: np.ndarray) -> np.ndarray:
        """Convert prediction to colored visualization"""
        colored = self.colormap[prediction]
        return colored
    
    def predict_single_image(self, image_path: str, save_path: str = None) -> Dict:
        """Predict on single image"""
        logger.info(f"Processing image: {image_path}")
        start_time = time.time()
        
        # Preprocess
        image_tensor, original_size = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(image_tensor)
            
            # Use the main parsing output
            parsing_pred = outputs['parsing_fc']
            edge_pred = outputs['edge_fc']
        
        # Postprocess
        parsing_result = self.postprocess_prediction(parsing_pred, original_size)
        
        # Postprocess edge prediction
        edge_prob = torch.sigmoid(edge_pred).squeeze().cpu().numpy()
        edge_resized = cv2.resize(edge_prob, (original_size[1], original_size[0]))
        edge_binary = (edge_resized > 0.5).astype(np.uint8) * 255
        
        # Create colored visualization
        colored_result = self.colorize_prediction(parsing_result)
        
        # Save results if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # Save parsing result
            parsing_save_path = save_path.replace('.png', '_parsing.png')
            Image.fromarray(colored_result).save(parsing_save_path)
            
            # Save edge result
            edge_save_path = save_path.replace('.png', '_edge.png')
            Image.fromarray(edge_binary, mode='L').save(edge_save_path)
            
            # Save raw prediction
            raw_save_path = save_path.replace('.png', '_raw.png')
            Image.fromarray(parsing_result, mode='L').save(raw_save_path)
            
            logger.info(f"Results saved to: {parsing_save_path}, {edge_save_path}, {raw_save_path}")
        
        inference_time = time.time() - start_time
        logger.info(f"Inference completed in {inference_time:.3f}s")
        
        return {
            'parsing': parsing_result,
            'edge': edge_binary,
            'colored': colored_result,
            'inference_time': inference_time
        }
    
    def predict_batch(self, image_list: List[str], output_dir: str):
        """Predict on batch of images"""
        logger.info(f"Processing {len(image_list)} images...")
        os.makedirs(output_dir, exist_ok=True)
        
        total_time = 0
        
        for i, image_path in enumerate(image_list):
            try:
                # Generate output path
                image_name = os.path.splitext(os.path.basename(image_path))[0]
                output_path = os.path.join(output_dir, f"{image_name}.png")
                
                # Predict
                result = self.predict_single_image(image_path, output_path)
                total_time += result['inference_time']
                
                logger.info(f"Processed {i+1}/{len(image_list)}: {image_path}")
                
            except Exception as e:
                logger.error(f"Error processing {image_path}: {str(e)}")
                continue
        
        avg_time = total_time / len(image_list)
        logger.info(f"Batch processing completed. Average time per image: {avg_time:.3f}s")
    
    def predict_from_dataloader(self, dataloader, output_dir: str):
        """Predict using dataloader"""
        logger.info("Starting batch inference with dataloader...")
        os.makedirs(output_dir, exist_ok=True)
        
        self.model.eval()
        total_time = 0
        num_processed = 0
        
        with torch.no_grad():
            for batch_idx, (images, image_names) in enumerate(dataloader):
                batch_start_time = time.time()
                
                # Move to device
                images = images.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                parsing_preds = outputs['parsing_fc']
                edge_preds = outputs['edge_fc']
                
                # Process each image in batch
                for i in range(images.shape[0]):
                    image_name = image_names[i] if isinstance(image_names, list) else f"image_{batch_idx}_{i}"
                    
                    # Get predictions for this image
                    parsing_pred = parsing_preds[i:i+1]
                    edge_pred = edge_preds[i:i+1]
                    
                    # Postprocess
                    parsing_result = self.postprocess_prediction(parsing_pred, self.config['input_size'])
                    
                    # Edge postprocessing
                    edge_prob = torch.sigmoid(edge_pred).squeeze().cpu().numpy()
                    edge_binary = (edge_prob > 0.5).astype(np.uint8) * 255
                    
                    # Colorize
                    colored_result = self.colorize_prediction(parsing_result)
                    
                    # Save results
                    base_name = os.path.splitext(image_name)[0]
                    
                    parsing_path = os.path.join(output_dir, f"{base_name}_parsing.png")
                    edge_path = os.path.join(output_dir, f"{base_name}_edge.png")
                    raw_path = os.path.join(output_dir, f"{base_name}_raw.png")
                    
                    Image.fromarray(colored_result).save(parsing_path)
                    Image.fromarray(edge_binary, mode='L').save(edge_path)
                    Image.fromarray(parsing_result, mode='L').save(raw_path)
                    
                    num_processed += 1
                
                batch_time = time.time() - batch_start_time
                total_time += batch_time
                
                if batch_idx % 10 == 0:
                    logger.info(f"Processed batch {batch_idx+1}/{len(dataloader)}")
        
        avg_time = total_time / num_processed
        logger.info(f"Batch inference completed. Processed {num_processed} images. Average time: {avg_time:.3f}s")


def main():
    parser = argparse.ArgumentParser(description='PyTorch PGN Inference')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input_path', type=str, help='Input image path or directory')
    parser.add_argument('--list_path', type=str, help='Path to image list file')
    parser.add_argument('--output_dir', type=str, default='./results', help='Output directory')
    parser.add_argument('--input_size', type=int, nargs=2, default=[512, 512], help='Input size [height, width]')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for dataloader inference')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers for dataloader')
    
    args = parser.parse_args()
    
    # Configuration
    config = {
        'n_classes': 20,
        'input_size': tuple(args.input_size)
    }
    
    # Create inference object
    inference = PGNInference(args.model_path, config)
    
    # Different inference modes
    if args.input_path:
        if os.path.isfile(args.input_path):
            # Single image inference
            output_path = os.path.join(args.output_dir, 'result.png')
            result = inference.predict_single_image(args.input_path, output_path)
            logger.info("Single image inference completed")
            
        elif os.path.isdir(args.input_path):
            # Directory inference
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            image_list = []
            
            for ext in image_extensions:
                image_list.extend([
                    os.path.join(args.input_path, f) 
                    for f in os.listdir(args.input_path) 
                    if f.lower().endswith(ext)
                ])
            
            if image_list:
                inference.predict_batch(image_list, args.output_dir)
            else:
                logger.error(f"No images found in directory: {args.input_path}")
                
    elif args.list_path:
        # Dataloader inference
        dataloader = create_inference_dataloader(
            list_path=args.list_path,
            batch_size=args.batch_size,
            input_size=config['input_size'],
            num_workers=args.num_workers
        )
        inference.predict_from_dataloader(dataloader, args.output_dir)
        
    else:
        logger.error("Please provide either --input_path or --list_path")
        return
    
    logger.info("Inference completed successfully!")


if __name__ == "__main__":
    main()
