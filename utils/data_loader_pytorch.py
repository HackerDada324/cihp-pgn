"""
PyTorch data loader for CIHP dataset
Converted from TensorFlow version
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from typing import List, Tuple, Dict, Optional
import random


class CIHPDataset(Dataset):
    """CIHP dataset for PyTorch"""
    
    def __init__(
        self,
        data_dir: str,
        list_path: str,
        input_size: Tuple[int, int] = (512, 512),
        is_training: bool = True,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ):
        self.data_dir = data_dir
        self.input_size = input_size
        self.is_training = is_training
        self.mean = mean
        self.std = std
        
        # Read image list
        with open(list_path, 'r') as f:
            self.image_list = [line.strip() for line in f.readlines()]
        
        print(f"Dataset initialized with {len(self.image_list)} samples")
        
        # Define transformations
        self.img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
    
    def __len__(self):
        return len(self.image_list)
    
    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        
        # Load image
        image_path = os.path.join(self.data_dir, 'Images', f'{image_name}.jpg')
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]
        
        # Load parsing label
        parsing_path = os.path.join(self.data_dir, 'Categories', f'{image_name}.png')
        parsing_label = cv2.imread(parsing_path, cv2.IMREAD_GRAYSCALE)
        if parsing_label is None:
            raise ValueError(f"Could not load parsing label: {parsing_path}")
        
        # Load edge label
        edge_path = os.path.join(self.data_dir, 'edges', f'{image_name}.png')
        edge_label = cv2.imread(edge_path, cv2.IMREAD_GRAYSCALE)
        if edge_label is None:
            # Create edge from parsing if edge file doesn't exist
            edge_label = self._create_edge_from_parsing(parsing_label)
        
        # Resize all to input size
        image = cv2.resize(image, self.input_size)
        parsing_label = cv2.resize(parsing_label, self.input_size, interpolation=cv2.INTER_NEAREST)
        edge_label = cv2.resize(edge_label, self.input_size, interpolation=cv2.INTER_NEAREST)
        
        # Data augmentation for training
        if self.is_training:
            image, parsing_label, edge_label = self._augment(image, parsing_label, edge_label)
        
        # Convert to tensors
        image = self.img_transform(image)
        parsing_label = torch.from_numpy(parsing_label).long()
        edge_label = torch.from_numpy(edge_label).float() / 255.0  # Normalize to [0, 1]
        
        # Add channel dimension to edge label
        edge_label = edge_label.unsqueeze(0)
        
        return {
            'image': image,
            'parsing_label': parsing_label,
            'edge_label': edge_label,
            'image_name': image_name,
            'original_size': original_size
        }
    
    def _create_edge_from_parsing(self, parsing_label):
        """Create edge labels from parsing labels"""
        # Simple edge detection using gradients
        grad_x = cv2.Sobel(parsing_label, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(parsing_label, cv2.CV_64F, 0, 1, ksize=3)
        edge = np.sqrt(grad_x**2 + grad_y**2)
        edge = (edge > 0).astype(np.uint8) * 255
        return edge
    
    def _augment(self, image, parsing_label, edge_label):
        """Data augmentation"""
        # Random horizontal flip
        if random.random() > 0.5:
            image = cv2.flip(image, 1)
            parsing_label = cv2.flip(parsing_label, 1)
            edge_label = cv2.flip(edge_label, 1)
        
        # Random scale (0.8 to 1.2)
        if random.random() > 0.5:
            scale = random.uniform(0.8, 1.2)
            h, w = image.shape[:2]
            new_h, new_w = int(h * scale), int(w * scale)
            
            image = cv2.resize(image, (new_w, new_h))
            parsing_label = cv2.resize(parsing_label, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            edge_label = cv2.resize(edge_label, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            
            # Crop or pad to target size
            image = self._crop_or_pad(image, self.input_size)
            parsing_label = self._crop_or_pad(parsing_label, self.input_size)
            edge_label = self._crop_or_pad(edge_label, self.input_size)
        
        return image, parsing_label, edge_label
    
    def _crop_or_pad(self, img, target_size):
        """Crop or pad image to target size"""
        h, w = img.shape[:2]
        target_h, target_w = target_size
        
        if len(img.shape) == 3:
            # Color image
            if h > target_h or w > target_w:
                # Crop
                start_h = (h - target_h) // 2 if h > target_h else 0
                start_w = (w - target_w) // 2 if w > target_w else 0
                img = img[start_h:start_h + target_h, start_w:start_w + target_w]
            elif h < target_h or w < target_w:
                # Pad
                pad_h = max(0, target_h - h)
                pad_w = max(0, target_w - w)
                img = cv2.copyMakeBorder(img, pad_h//2, pad_h - pad_h//2, 
                                       pad_w//2, pad_w - pad_w//2, cv2.BORDER_CONSTANT, value=0)
        else:
            # Grayscale image
            if h > target_h or w > target_w:
                # Crop
                start_h = (h - target_h) // 2 if h > target_h else 0
                start_w = (w - target_w) // 2 if w > target_w else 0
                img = img[start_h:start_h + target_h, start_w:start_w + target_w]
            elif h < target_h or w < target_w:
                # Pad
                pad_h = max(0, target_h - h)
                pad_w = max(0, target_w - w)
                img = cv2.copyMakeBorder(img, pad_h//2, pad_h - pad_h//2, 
                                       pad_w//2, pad_w - pad_w//2, cv2.BORDER_CONSTANT, value=0)
        
        return img


def create_data_loader(
    data_dir: str,
    list_path: str,
    batch_size: int = 4,
    input_size: Tuple[int, int] = (512, 512),
    is_training: bool = True,
    num_workers: int = 4
) -> DataLoader:
    """Create data loader"""
    dataset = CIHPDataset(
        data_dir=data_dir,
        list_path=list_path,
        input_size=input_size,
        is_training=is_training
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_training,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_training
    )
    
    return data_loader


if __name__ == "__main__":
    # Test the data loader
    data_dir = "./instance-level_human_parsing/Training"
    list_path = "./instance-level_human_parsing/Training/train_id_small.txt"
    
    if os.path.exists(data_dir) and os.path.exists(list_path):
        data_loader = create_data_loader(
            data_dir=data_dir,
            list_path=list_path,
            batch_size=2,
            input_size=(512, 512),
            is_training=True,
            num_workers=0  # Set to 0 for testing
        )
        
        # Test loading a batch
        for batch in data_loader:
            print("Batch loaded successfully!")
            print(f"Image shape: {batch['image'].shape}")
            print(f"Parsing label shape: {batch['parsing_label'].shape}")
            print(f"Edge label shape: {batch['edge_label'].shape}")
            print(f"Image names: {batch['image_name']}")
            break
    else:
        print("Data directory or list file not found!")
