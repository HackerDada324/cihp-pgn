"""
PyTorch data loader for CIHP PGN training  
Converted from TensorFlow version to PyTorch
"""
import os
# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional
import random
from PIL import Image
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class PGNDataset(Dataset):
    """Dataset for PGN training using PyTorch"""
    
    def __init__(self,
                 data_dir: str,
                 list_path: str,
                 batch_size: int = 4,
                 input_size: Tuple[int, int] = (512, 512),
                 is_training: bool = True,
                 ignore_label: int = 255):
        """
        Initialize PyTorch dataset for CIHP PGN training
        
        Args:
            data_dir: Root directory containing Images/ and Categories/ subdirectories
            list_path: Path to file containing list of image IDs
            batch_size: Batch size for training
            input_size: Target size for resizing images (height, width)
            is_training: Whether this is for training (enables augmentation)
            ignore_label: Label value to ignore in loss computation
        """
        self.data_dir = data_dir
        self.list_path = list_path
        self.batch_size = batch_size
        self.input_size = input_size
        self.is_training = is_training
        self.ignore_label = ignore_label
        
        # Load image IDs
        self.image_ids = self._load_image_list()
        
        # Construct paths
        self.images_dir = os.path.join(data_dir, 'Images')
        self.labels_dir = os.path.join(data_dir, 'Categories')
        self.edges_dir = os.path.join(data_dir, 'Edge_labels')  # Will be created if needed
        
        logger.info(f"Loaded {len(self.image_ids)} samples from {list_path}")
        logger.info(f"Images dir: {self.images_dir}")
        logger.info(f"Labels dir: {self.labels_dir}")
        
    def __len__(self) -> int:
        """Return the number of samples in the dataset"""
        return len(self.image_ids)
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single sample from the dataset
        
        Returns:
            Tuple of (image, label, edge) tensors
        """
        image_id = self.image_ids[index]
        
        # Load image
        image = self._load_image(image_id)
        
        # Load label
        label = self._load_label(image_id)
        
        # Load or generate edge
        edge = self._load_or_generate_edge(image_id, label)
        
        # Apply augmentations if training
        if self.is_training:
            image, label, edge = self._apply_augmentations(image, label, edge)
        
        # Resize to target size
        image = self._resize_image(image)
        label = self._resize_label(label)
        edge = self._resize_edge(edge)
        
        # Convert to tensors
        image_tensor = self._to_tensor_image(image)
        label_tensor = self._to_tensor_label(label)
        edge_tensor = self._to_tensor_edge(edge)
        
        return image_tensor, label_tensor, edge_tensor
    
    def _load_image_list(self) -> List[str]:
        """Load image IDs from list file"""
        try:
            with open(self.list_path, 'r', encoding='utf-8-sig') as f:  # Handle BOM
                image_ids = []
                for line in f.readlines():
                    line = line.strip()
                    # Remove any BOM characters
                    line = line.replace('\ufeff', '').replace('\u200b', '')
                    if line:
                        image_ids.append(line)
            return image_ids
        except Exception as e:
            logger.error(f"Error loading image list from {self.list_path}: {e}")
            raise
    
    def _load_image(self, image_id: str) -> np.ndarray:
        """Load image from file"""
        image_path = os.path.join(self.images_dir, f"{image_id}.jpg")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            raise
    
    def _rgb_to_class_index(self, rgb_label: np.ndarray) -> np.ndarray:
        """Convert RGB label to class indices for CIHP dataset"""
        if rgb_label.ndim != 3:
            # Already single channel, just ensure values are in range
            return np.clip(rgb_label, 0, 19).astype(np.uint8)
        
        # Define RGB to class mapping for CIHP dataset
        # This is a common mapping for human parsing datasets
        rgb_to_class = {
            (0, 0, 0): 0,        # Background
            (255, 0, 0): 1,      # Hat
            (0, 255, 0): 2,      # Hair
            (0, 0, 255): 3,      # Face
            (255, 255, 0): 4,    # Sunglasses
            (255, 0, 255): 5,    # Upper-clothes
            (0, 255, 255): 6,    # Dress
            (128, 0, 0): 7,      # Coat
            (0, 128, 0): 8,      # Socks
            (0, 0, 128): 9,      # Pants
            (128, 128, 0): 10,   # Jumpsuits
            (128, 0, 128): 11,   # Scarf
            (0, 128, 128): 12,   # Skirt
            (255, 128, 0): 13,   # Shoes
            (255, 0, 128): 14,   # Arms
            (128, 255, 0): 15,   # Legs
            (0, 255, 128): 16,   # Bag
            (128, 128, 255): 17, # Gloves
            (255, 255, 128): 18, # Left-shoe
            (255, 128, 255): 19, # Right-shoe
        }
        
        # Create class label array
        class_label = np.zeros(rgb_label.shape[:2], dtype=np.uint8)
        
        # Map each RGB color to class index
        for (r, g, b), class_idx in rgb_to_class.items():
            mask = (rgb_label[:, :, 0] == r) & (rgb_label[:, :, 1] == g) & (rgb_label[:, :, 2] == b)
            class_label[mask] = class_idx
        
        # For unmapped colors, find nearest color
        unmapped_mask = np.zeros(rgb_label.shape[:2], dtype=bool)
        for (r, g, b), class_idx in rgb_to_class.items():
            mask = (rgb_label[:, :, 0] == r) & (rgb_label[:, :, 1] == g) & (rgb_label[:, :, 2] == b)
            unmapped_mask |= mask
        
        if not unmapped_mask.all():
            # Find nearest color for unmapped pixels
            unmapped_pixels = ~unmapped_mask
            if unmapped_pixels.any():
                rgb_colors = np.array(list(rgb_to_class.keys()))
                for i in range(rgb_label.shape[0]):
                    for j in range(rgb_label.shape[1]):
                        if unmapped_pixels[i, j]:
                            pixel_rgb = rgb_label[i, j]
                            # Find nearest color using Euclidean distance
                            distances = np.sum((rgb_colors - pixel_rgb) ** 2, axis=1)
                            nearest_idx = np.argmin(distances)
                            nearest_rgb = tuple(rgb_colors[nearest_idx])
                            class_label[i, j] = rgb_to_class[nearest_rgb]
        
        return class_label

    def _load_label(self, image_id: str) -> np.ndarray:
        """Load segmentation label from file"""
        label_path = os.path.join(self.labels_dir, f"{image_id}.png")
        
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Label not found: {label_path}")
        
        try:
            # Load as RGB first to check format
            label_rgb = cv2.imread(label_path, cv2.IMREAD_COLOR)
            if label_rgb is None:
                raise ValueError(f"Could not load label: {label_path}")
            
            # Convert BGR to RGB
            label_rgb = cv2.cvtColor(label_rgb, cv2.COLOR_BGR2RGB)
            
            # Convert RGB to class indices
            label = self._rgb_to_class_index(label_rgb)
            
            return label
        except Exception as e:
            logger.error(f"Error loading label {label_path}: {e}")
            raise
    
    def _load_or_generate_edge(self, image_id: str, label: np.ndarray) -> np.ndarray:
        """Load edge labels or generate from segmentation labels"""
        edge_path = os.path.join(self.edges_dir, f"{image_id}.png")
        
        # Try to load existing edge file
        if os.path.exists(edge_path):
            try:
                edge = cv2.imread(edge_path, cv2.IMREAD_GRAYSCALE)
                if edge is not None:
                    return (edge > 128).astype(np.float32)
            except Exception as e:
                logger.warning(f"Error loading edge {edge_path}: {e}")
        
        # Generate edge from label
        return self._generate_edge_from_label(label)
    
    def _generate_edge_from_label(self, label: np.ndarray) -> np.ndarray:
        """Generate edge map from segmentation label using morphological operations"""
        try:
            # Create edge using morphological gradient
            kernel = np.ones((3, 3), np.uint8)
            edge = cv2.morphologyEx(label, cv2.MORPH_GRADIENT, kernel)
            
            # Convert to binary edge map
            edge = (edge > 0).astype(np.float32)
            
            return edge
        except Exception as e:
            logger.warning(f"Error generating edge from label: {e}")
            # Return zero edge map as fallback
            return np.zeros_like(label, dtype=np.float32)
    
    def _apply_augmentations(self, image: np.ndarray, label: np.ndarray, edge: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply data augmentations during training"""
        try:
            # Random horizontal flip
            if random.random() > 0.5:
                image = cv2.flip(image, 1)
                label = cv2.flip(label, 1)
                edge = cv2.flip(edge, 1)
            
            # Random scaling (0.75 to 1.25)
            if random.random() > 0.5:
                scale = random.uniform(0.75, 1.25)
                h, w = image.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                
                image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                label = cv2.resize(label, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                edge = cv2.resize(edge, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            
            return image, label, edge
        except Exception as e:
            logger.warning(f"Error applying augmentations: {e}")
            return image, label, edge
    
    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        """Resize image to target size"""
        return cv2.resize(image, self.input_size, interpolation=cv2.INTER_LINEAR)
    
    def _resize_label(self, label: np.ndarray) -> np.ndarray:
        """Resize label to target size"""
        return cv2.resize(label, self.input_size, interpolation=cv2.INTER_NEAREST)
    
    def _resize_edge(self, edge: np.ndarray) -> np.ndarray:
        """Resize edge to target size"""
        return cv2.resize(edge, self.input_size, interpolation=cv2.INTER_NEAREST)
    
    def _to_tensor_image(self, image: np.ndarray) -> torch.Tensor:
        """Convert image to PyTorch tensor"""
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        # Convert HWC to CHW
        image = np.transpose(image, (2, 0, 1))
        return torch.from_numpy(image)
    
    def _to_tensor_label(self, label: np.ndarray) -> torch.Tensor:
        """Convert label to PyTorch tensor"""
        return torch.from_numpy(label.astype(np.int64))
    
    def _to_tensor_edge(self, edge: np.ndarray) -> torch.Tensor:
        """Convert edge to PyTorch tensor"""
        # Add channel dimension: [H, W] -> [1, H, W]
        edge = edge.astype(np.float32)
        if edge.ndim == 2:
            edge = np.expand_dims(edge, axis=0)
        return torch.from_numpy(edge)


def create_dataloader(
    data_dir: str,
    list_path: str,
    batch_size: int = 4,
    input_size: Tuple[int, int] = (512, 512),
    is_training: bool = True,
    num_workers: int = 4,
    shuffle: bool = True
) -> DataLoader:
    """
    Create PyTorch DataLoader for PGN training
    
    Args:
        data_dir: Root directory containing Images/ and Categories/ subdirectories
        list_path: Path to file containing list of image IDs
        batch_size: Batch size for training
        input_size: Target size for resizing images (height, width)
        is_training: Whether this is for training (enables augmentation)
        num_workers: Number of worker processes for data loading
        shuffle: Whether to shuffle the dataset
    
    Returns:
        PyTorch DataLoader
    """
    dataset = PGNDataset(
        data_dir=data_dir,
        list_path=list_path,
        batch_size=batch_size,
        input_size=input_size,
        is_training=is_training
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_training
    )
    
    return dataloader


def create_inference_dataloader(
    list_path: str,
    batch_size: int = 1,
    input_size: Tuple[int, int] = (512, 512),
    num_workers: int = 2
) -> DataLoader:
    """
    Create PyTorch DataLoader for inference
    
    Args:
        list_path: Path to file containing list of image paths
        batch_size: Batch size for inference
        input_size: Target size for resizing images (height, width)
        num_workers: Number of worker processes for data loading
    
    Returns:
        PyTorch DataLoader for inference
    """
    from torch.utils.data import Dataset
    
    class InferenceDataset(Dataset):
        def __init__(self, list_path: str, input_size: Tuple[int, int]):
            self.input_size = input_size
            self.image_paths = []
            self.image_names = []
            
            # Read image list
            with open(list_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        # Handle different list formats
                        if ' ' in line:
                            # Format: image_path label_path
                            parts = line.split()
                            image_path = parts[0]
                        else:
                            # Format: just image_path
                            image_path = line
                        
                        self.image_paths.append(image_path)
                        self.image_names.append(os.path.basename(image_path))
        
        def __len__(self):
            return len(self.image_paths)
        
        def __getitem__(self, idx):
            image_path = self.image_paths[idx]
            image_name = self.image_names[idx]
            
            # Load and preprocess image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize
            image = cv2.resize(image, (self.input_size[1], self.input_size[0]))
            
            # Normalize
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = (image.astype(np.float32) / 255.0 - mean) / std
            
            # Convert to tensor
            image = torch.from_numpy(image.transpose(2, 0, 1))
            
            return image, image_name
    
    dataset = InferenceDataset(list_path, input_size)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader


if __name__ == "__main__":
    # Test the dataset
    print("Testing PyTorch dataset...")
    
    try:
        # Test parameters
        data_dir = "./instance-level_human_parsing/Training"
        list_path = "./instance-level_human_parsing/Training/train_id_small.txt"
        
        # Create dataset
        dataset = PGNDataset(
            data_dir=data_dir,
            list_path=list_path,
            batch_size=2,
            input_size=(512, 512),
            is_training=True
        )
        
        print(f"Dataset created with {len(dataset)} samples")
        
        # Test loading a sample
        image, label, edge = dataset[0]
        print(f"Sample 0:")
        print(f"  Image shape: {image.shape}, dtype: {image.dtype}")
        print(f"  Label shape: {label.shape}, dtype: {label.dtype}")
        print(f"  Edge shape: {edge.shape}, dtype: {edge.dtype}")
        
        # Test dataloader
        dataloader = create_dataloader(
            data_dir=data_dir,
            list_path=list_path,
            batch_size=2,
            num_workers=0  # Use 0 for testing
        )
        
        print(f"DataLoader created")
        
        # Test batch loading
        for batch_idx, (images, labels, edges) in enumerate(dataloader):
            print(f"Batch {batch_idx}:")
            print(f"  Images shape: {images.shape}")
            print(f"  Labels shape: {labels.shape}")
            print(f"  Edges shape: {edges.shape}")
            if batch_idx >= 1:  # Only test first 2 batches
                break
        
        print("✅ PyTorch dataset test passed!")
        
    except Exception as e:
        print(f"❌ Dataset test failed: {e}")
        import traceback
        traceback.print_exc()
