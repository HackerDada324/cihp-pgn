#!/usr/bin/env python3
"""
PyTorch test script for PGN
Converted from TensorFlow version with GPU support
"""
import os
import sys
import argparse
import logging
import time
from typing import Dict, List
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

from utils.model_pgn_pytorch import PGNModel
from utils.data_loader_pytorch_main import create_dataloader, create_inference_dataloader

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PGNTester:
    """PyTorch tester for PGN model"""
    
    def __init__(self, model_path: str, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load model
        self.model = PGNModel(n_classes=config['n_classes']).to(self.device)
        self.load_model(model_path)
        self.model.eval()
        
        logger.info("Model loaded and ready for testing")
    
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
    
    def compute_metrics(self, predictions: np.ndarray, labels: np.ndarray, 
                       ignore_label: int = 255) -> Dict[str, float]:
        """Compute evaluation metrics"""
        # Flatten arrays
        pred_flat = predictions.flatten()
        label_flat = labels.flatten()
        
        # Create mask for valid pixels
        valid_mask = label_flat != ignore_label
        pred_valid = pred_flat[valid_mask]
        label_valid = label_flat[valid_mask]
        
        # Overall accuracy
        accuracy = accuracy_score(label_valid, pred_valid)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            label_valid, pred_valid, average=None, zero_division=0
        )
        
        # Mean metrics
        mean_precision = np.mean(precision)
        mean_recall = np.mean(recall)
        mean_f1 = np.mean(f1)
        
        # Mean IoU calculation
        ious = []
        for cls in range(self.config['n_classes']):
            pred_cls = (pred_valid == cls)
            label_cls = (label_valid == cls)
            
            intersection = np.logical_and(pred_cls, label_cls).sum()
            union = np.logical_or(pred_cls, label_cls).sum()
            
            if union > 0:
                iou = intersection / union
            else:
                iou = float('nan')
            
            ious.append(iou)
        
        # Filter out NaN values for mean IoU
        valid_ious = [iou for iou in ious if not np.isnan(iou)]
        mean_iou = np.mean(valid_ious) if valid_ious else 0.0
        
        return {
            'accuracy': accuracy,
            'mean_precision': mean_precision,
            'mean_recall': mean_recall,
            'mean_f1': mean_f1,
            'mean_iou': mean_iou,
            'per_class_iou': ious
        }
    
    def test_single_image(self, image_path: str, label_path: str = None) -> Dict:
        """Test on single image"""
        logger.info(f"Testing image: {image_path}")
        
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]
        
        # Resize to input size
        image_resized = cv2.resize(image, self.config['input_size'][::-1])
        
        # Normalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_normalized = (image_resized.astype(np.float32) / 255.0 - mean) / std
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image_normalized.transpose(2, 0, 1)).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)
        
        # Inference
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model(image_tensor)
            parsing_pred = outputs['parsing_fc']
            edge_pred = outputs['edge_fc']
        
        inference_time = time.time() - start_time
        
        # Postprocess predictions
        probabilities = F.softmax(parsing_pred, dim=1)
        predicted_classes = torch.argmax(probabilities, dim=1).squeeze().cpu().numpy()
        
        # Resize to original size
        predicted_resized = cv2.resize(
            predicted_classes.astype(np.uint8),
            (original_size[1], original_size[0]),
            interpolation=cv2.INTER_NEAREST
        )
        
        # Edge prediction
        edge_prob = torch.sigmoid(edge_pred).squeeze().cpu().numpy()
        edge_resized = cv2.resize(edge_prob, (original_size[1], original_size[0]))
        
        result = {
            'parsing_prediction': predicted_resized,
            'edge_prediction': edge_resized,
            'inference_time': inference_time
        }
        
        # If label is provided, compute metrics
        if label_path and os.path.exists(label_path):
            label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            if label is not None:
                # Resize label if needed
                if label.shape != predicted_resized.shape:
                    label = cv2.resize(label, (original_size[1], original_size[0]), 
                                     interpolation=cv2.INTER_NEAREST)
                
                metrics = self.compute_metrics(predicted_resized, label)
                result['metrics'] = metrics
                logger.info(f"Metrics - Accuracy: {metrics['accuracy']:.4f}, "
                          f"Mean IoU: {metrics['mean_iou']:.4f}")
        
        logger.info(f"Inference time: {inference_time:.3f}s")
        return result
    
    def test_dataset(self, dataloader) -> Dict:
        """Test on full dataset"""
        logger.info("Starting dataset testing...")
        
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        total_inference_time = 0
        num_samples = 0
        
        with torch.no_grad():
            for batch_idx, (images, labels, _) in enumerate(dataloader):
                batch_start_time = time.time()
                
                # Move to device
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                parsing_preds = outputs['parsing_fc']
                
                # Get predictions
                probabilities = F.softmax(parsing_preds, dim=1)
                predicted_classes = torch.argmax(probabilities, dim=1)
                
                # Move to CPU and convert to numpy
                pred_np = predicted_classes.cpu().numpy()
                label_np = labels.cpu().numpy()
                
                # Collect predictions and labels
                for i in range(pred_np.shape[0]):
                    all_predictions.append(pred_np[i])
                    all_labels.append(label_np[i])
                    num_samples += 1
                
                batch_time = time.time() - batch_start_time
                total_inference_time += batch_time
                
                if batch_idx % 10 == 0:
                    logger.info(f"Processed batch {batch_idx+1}/{len(dataloader)}")
        
        # Concatenate all predictions and labels
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        # Compute overall metrics
        logger.info("Computing final metrics...")
        metrics = self.compute_metrics(all_predictions, all_labels)
        
        avg_inference_time = total_inference_time / num_samples
        
        # Log results
        logger.info("=== Test Results ===")
        logger.info(f"Samples processed: {num_samples}")
        logger.info(f"Average inference time: {avg_inference_time:.3f}s")
        logger.info(f"Overall accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Mean precision: {metrics['mean_precision']:.4f}")
        logger.info(f"Mean recall: {metrics['mean_recall']:.4f}")
        logger.info(f"Mean F1-score: {metrics['mean_f1']:.4f}")
        logger.info(f"Mean IoU: {metrics['mean_iou']:.4f}")
        
        # Per-class IoU
        logger.info("Per-class IoU:")
        for cls, iou in enumerate(metrics['per_class_iou']):
            if not np.isnan(iou):
                logger.info(f"  Class {cls}: {iou:.4f}")
        
        return {
            'metrics': metrics,
            'num_samples': num_samples,
            'avg_inference_time': avg_inference_time,
            'total_time': total_inference_time
        }
    
    def test_with_visualization(self, dataloader, output_dir: str, max_samples: int = 10):
        """Test with visualization output"""
        logger.info(f"Testing with visualization (max {max_samples} samples)...")
        os.makedirs(output_dir, exist_ok=True)
        
        # Create colormap for visualization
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
        
        self.model.eval()
        sample_count = 0
        
        with torch.no_grad():
            for batch_idx, (images, labels, _) in enumerate(dataloader):
                if sample_count >= max_samples:
                    break
                
                # Move to device
                images = images.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                parsing_preds = outputs['parsing_fc']
                edge_preds = outputs['edge_fc']
                
                # Process each image in batch
                for i in range(images.shape[0]):
                    if sample_count >= max_samples:
                        break
                    
                    # Get predictions
                    parsing_prob = F.softmax(parsing_preds[i:i+1], dim=1)
                    parsing_pred = torch.argmax(parsing_prob, dim=1).squeeze().cpu().numpy()
                    
                    edge_prob = torch.sigmoid(edge_preds[i:i+1]).squeeze().cpu().numpy()
                    edge_binary = (edge_prob > 0.5).astype(np.uint8) * 255
                    
                    # Get ground truth
                    label_gt = labels[i].cpu().numpy()
                    
                    # Colorize predictions and ground truth
                    parsing_colored = colormap[parsing_pred]
                    label_colored = colormap[label_gt]
                    
                    # Save results
                    sample_name = f"sample_{sample_count:04d}"
                    
                    Image.fromarray(parsing_colored).save(
                        os.path.join(output_dir, f"{sample_name}_pred.png")
                    )
                    Image.fromarray(label_colored).save(
                        os.path.join(output_dir, f"{sample_name}_gt.png")
                    )
                    Image.fromarray(edge_binary, mode='L').save(
                        os.path.join(output_dir, f"{sample_name}_edge.png")
                    )
                    
                    sample_count += 1
        
        logger.info(f"Saved {sample_count} visualization samples to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Test PGN model with PyTorch')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default='./datasets/CIHP', help='Dataset directory')
    parser.add_argument('--list_path', type=str, default='./datasets/CIHP/list/val.txt', help='Test list path')
    parser.add_argument('--output_dir', type=str, default='./test_results', help='Output directory for visualizations')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--input_size', type=int, nargs=2, default=[512, 512], help='Input size [height, width]')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--single_image', type=str, help='Test on single image')
    parser.add_argument('--single_label', type=str, help='Ground truth label for single image')
    parser.add_argument('--visualize', action='store_true', help='Save visualization results')
    parser.add_argument('--max_vis_samples', type=int, default=10, help='Maximum samples for visualization')
    
    args = parser.parse_args()
    
    # Configuration
    config = {
        'n_classes': 20,
        'input_size': tuple(args.input_size)
    }
    
    # Create tester
    tester = PGNTester(args.model_path, config)
    
    if args.single_image:
        # Single image testing
        result = tester.test_single_image(args.single_image, args.single_label)
        logger.info("Single image testing completed")
        
        if 'metrics' in result:
            metrics = result['metrics']
            logger.info(f"Single image metrics:")
            logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"  Mean IoU: {metrics['mean_iou']:.4f}")
    
    else:
        # Dataset testing
        logger.info("Creating test dataloader...")
        dataloader = create_dataloader(
            data_dir=args.data_dir,
            list_path=args.list_path,
            batch_size=args.batch_size,
            input_size=config['input_size'],
            is_training=False,
            num_workers=args.num_workers,
            shuffle=False
        )
        
        logger.info(f"Test dataset loaded: {len(dataloader.dataset)} samples")
        
        # Run testing
        results = tester.test_dataset(dataloader)
        
        # Visualization if requested
        if args.visualize:
            tester.test_with_visualization(
                dataloader, 
                args.output_dir, 
                max_samples=args.max_vis_samples
            )
    
    logger.info("Testing completed successfully!")


if __name__ == "__main__":
    main()
