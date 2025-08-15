"""
PyTorch utilities for PGN
Converted from TensorFlow version
"""
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
import os
import cv2
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt

# Number of classes for CIHP dataset
N_CLASSES = 20

# CIHP colormap for visualization
LABEL_COLOURS = [
    (0, 0, 0),        # 0: background
    (128, 0, 0),      # 1: hat
    (255, 0, 0),      # 2: hair
    (0, 85, 0),       # 3: glove
    (170, 0, 51),     # 4: sunglasses
    (255, 85, 0),     # 5: upperclothes
    (0, 0, 85),       # 6: dress
    (0, 119, 221),    # 7: coat
    (85, 85, 0),      # 8: socks
    (0, 85, 85),      # 9: pants
    (85, 51, 0),      # 10: jumpsuits
    (52, 86, 128),    # 11: scarf
    (0, 128, 0),      # 12: skirt
    (0, 0, 255),      # 13: face
    (51, 170, 221),   # 14: left-arm
    (0, 255, 255),    # 15: right-arm
    (85, 255, 170),   # 16: left-leg
    (170, 255, 85),   # 17: right-leg
    (255, 255, 0),    # 18: left-shoe
    (255, 170, 0)     # 19: right-shoe
]

# ImageNet normalization values
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Original TensorFlow BGR mean (for backward compatibility)
TF_IMG_MEAN = np.array([104.00698793, 116.66876762, 122.67891434], dtype=np.float32)


def decode_labels(mask: torch.Tensor, num_images: int = 1, num_classes: int = 20) -> np.ndarray:
    """
    Decode batch of segmentation masks to RGB images.
    
    Args:
        mask: PyTorch tensor of shape [batch_size, height, width] with predicted classes
        num_images: number of images to decode from the batch
        num_classes: number of classes to predict (including background)
    
    Returns:
        A batch with num_images RGB images of the same size as the input
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    
    if len(mask.shape) == 4:
        # If mask has shape [batch, height, width, 1], squeeze last dimension
        mask = mask.squeeze(-1)
    
    batch_size, height, width = mask.shape
    assert batch_size >= num_images, f'Batch size {batch_size} should be >= number of images to save {num_images}'
    
    # Create colormap array
    colormap = np.array(LABEL_COLOURS, dtype=np.uint8)
    
    # Decode labels to colors
    outputs = np.zeros((num_images, height, width, 3), dtype=np.uint8)
    for i in range(num_images):
        # Clip values to valid range
        mask_clipped = np.clip(mask[i], 0, num_classes - 1)
        outputs[i] = colormap[mask_clipped]
    
    return outputs


def decode_single_label(mask: np.ndarray, num_classes: int = 20) -> np.ndarray:
    """
    Decode single segmentation mask to RGB image.
    
    Args:
        mask: numpy array of shape [height, width] with predicted classes
        num_classes: number of classes
    
    Returns:
        RGB image as numpy array
    """
    # Create colormap array
    colormap = np.array(LABEL_COLOURS, dtype=np.uint8)
    
    # Clip values to valid range
    mask_clipped = np.clip(mask, 0, num_classes - 1)
    
    # Map labels to colors
    colored = colormap[mask_clipped]
    
    return colored


def prepare_label(input_batch: torch.Tensor, new_size: Tuple[int, int], 
                 one_hot: bool = True, ignore_label: int = 255) -> torch.Tensor:
    """
    Resize labels and optionally perform one-hot encoding.
    
    Args:
        input_batch: input tensor of shape [batch_size, height, width]
        new_size: target size (height, width)
        one_hot: whether to perform one-hot encoding
        ignore_label: label value to ignore
    
    Returns:
        Processed label tensor
    """
    # Add channel dimension if needed
    if len(input_batch.shape) == 3:
        input_batch = input_batch.unsqueeze(1).float()
    
    # Resize using nearest neighbor interpolation
    resized = F.interpolate(
        input_batch, 
        size=new_size, 
        mode='nearest'
    )
    
    # Remove channel dimension
    resized = resized.squeeze(1).long()
    
    if one_hot:
        # Create one-hot encoding
        batch_size, height, width = resized.shape
        one_hot_labels = torch.zeros(batch_size, N_CLASSES, height, width, 
                                   dtype=torch.float32, device=resized.device)
        
        # Create mask for valid labels
        valid_mask = (resized != ignore_label)
        
        # Only encode valid labels
        resized_masked = resized.clone()
        resized_masked[~valid_mask] = 0  # Set invalid labels to 0 temporarily
        
        # Create one-hot encoding
        one_hot_labels.scatter_(1, resized_masked.unsqueeze(1), 1)
        
        # Zero out invalid labels
        one_hot_labels[:, 0, ~valid_mask] = 0  # Don't assign invalid pixels to background
        
        return one_hot_labels
    
    return resized


def inv_preprocess(imgs: torch.Tensor, mean: Optional[np.ndarray] = None) -> torch.Tensor:
    """
    Inverse preprocessing to convert normalized images back to [0, 255] range.
    
    Args:
        imgs: preprocessed images tensor [batch_size, channels, height, width]
        mean: mean values used for normalization
    
    Returns:
        Images in [0, 255] range
    """
    if mean is None:
        # Use ImageNet normalization by default
        mean = IMG_MEAN
        std = IMG_STD
        
        # Denormalize
        imgs_denorm = imgs.clone()
        for i in range(3):
            imgs_denorm[:, i] = imgs_denorm[:, i] * std[i] + mean[i]
        
        # Convert to [0, 255] range
        imgs_denorm = torch.clamp(imgs_denorm * 255.0, 0, 255)
    else:
        # Use TensorFlow-style BGR mean subtraction
        imgs_denorm = imgs.clone()
        if len(mean) == 3:
            # Convert from RGB to BGR order for TF compatibility
            imgs_denorm[:, 0] += mean[2]  # B
            imgs_denorm[:, 1] += mean[1]  # G  
            imgs_denorm[:, 2] += mean[0]  # R
        
        imgs_denorm = torch.clamp(imgs_denorm, 0, 255)
    
    return imgs_denorm


def preprocess_image(image: np.ndarray, input_size: Tuple[int, int], 
                    mean: Optional[np.ndarray] = None, 
                    std: Optional[np.ndarray] = None) -> torch.Tensor:
    """
    Preprocess image for model input.
    
    Args:
        image: input image as numpy array [height, width, channels]
        input_size: target size (height, width)
        mean: mean values for normalization
        std: standard deviation values for normalization
    
    Returns:
        Preprocessed image tensor
    """
    # Resize image
    image_resized = cv2.resize(image, (input_size[1], input_size[0]))
    
    # Convert to float32 and normalize to [0, 1]
    image_float = image_resized.astype(np.float32) / 255.0
    
    # Normalize
    if mean is None:
        mean = IMG_MEAN
    if std is None:
        std = IMG_STD
    
    image_normalized = (image_float - mean) / std
    
    # Convert to tensor and transpose to CHW format
    image_tensor = torch.from_numpy(image_normalized.transpose(2, 0, 1))
    
    return image_tensor


def postprocess_prediction(prediction: torch.Tensor, original_size: Tuple[int, int]) -> np.ndarray:
    """
    Postprocess model prediction to original image size.
    
    Args:
        prediction: model prediction tensor [batch_size, num_classes, height, width]
        original_size: original image size (height, width)
    
    Returns:
        Resized prediction as numpy array
    """
    # Get predicted classes
    if prediction.dim() == 4:
        # Multi-class prediction
        probabilities = F.softmax(prediction, dim=1)
        predicted_classes = torch.argmax(probabilities, dim=1)
    else:
        # Binary prediction
        predicted_classes = (torch.sigmoid(prediction) > 0.5).long()
    
    # Convert to numpy
    if isinstance(predicted_classes, torch.Tensor):
        predicted_classes = predicted_classes.cpu().numpy()
    
    # Remove batch dimension if present
    if predicted_classes.ndim == 3:
        predicted_classes = predicted_classes[0]
    
    # Resize to original size
    predicted_resized = cv2.resize(
        predicted_classes.astype(np.uint8),
        (original_size[1], original_size[0]),
        interpolation=cv2.INTER_NEAREST
    )
    
    return predicted_resized


def compute_iou(pred: np.ndarray, label: np.ndarray, num_classes: int = 20, 
               ignore_label: int = 255) -> List[float]:
    """
    Compute IoU for each class.
    
    Args:
        pred: predicted labels [height, width]
        label: ground truth labels [height, width]
        num_classes: number of classes
        ignore_label: label value to ignore
    
    Returns:
        List of IoU values for each class
    """
    ious = []
    
    # Create mask for valid pixels
    valid_mask = (label != ignore_label)
    pred_valid = pred[valid_mask]
    label_valid = label[valid_mask]
    
    for cls in range(num_classes):
        pred_cls = (pred_valid == cls)
        label_cls = (label_valid == cls)
        
        intersection = np.logical_and(pred_cls, label_cls).sum()
        union = np.logical_or(pred_cls, label_cls).sum()
        
        if union > 0:
            iou = intersection / union
        else:
            iou = float('nan')  # No ground truth or prediction for this class
        
        ious.append(iou)
    
    return ious


def compute_mean_iou(pred: np.ndarray, label: np.ndarray, num_classes: int = 20,
                    ignore_label: int = 255) -> float:
    """
    Compute mean IoU across all classes.
    
    Args:
        pred: predicted labels
        label: ground truth labels
        num_classes: number of classes
        ignore_label: label value to ignore
    
    Returns:
        Mean IoU value
    """
    ious = compute_iou(pred, label, num_classes, ignore_label)
    
    # Filter out NaN values (classes not present)
    valid_ious = [iou for iou in ious if not np.isnan(iou)]
    
    if len(valid_ious) > 0:
        return np.mean(valid_ious)
    else:
        return 0.0


def save_prediction_image(prediction: np.ndarray, save_path: str, 
                         colorize: bool = True) -> None:
    """
    Save prediction as image.
    
    Args:
        prediction: prediction array [height, width]
        save_path: path to save the image
        colorize: whether to save as colored visualization
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if colorize:
        colored = decode_single_label(prediction)
        Image.fromarray(colored).save(save_path)
    else:
        Image.fromarray(prediction.astype(np.uint8), mode='L').save(save_path)


def visualize_results(image: np.ndarray, prediction: np.ndarray, 
                     ground_truth: np.ndarray = None, 
                     save_path: str = None) -> None:
    """
    Create visualization of results.
    
    Args:
        image: original image
        prediction: predicted segmentation
        ground_truth: ground truth segmentation (optional)
        save_path: path to save visualization (optional)
    """
    num_plots = 2 if ground_truth is None else 3
    
    fig, axes = plt.subplots(1, num_plots, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Prediction
    pred_colored = decode_single_label(prediction)
    axes[1].imshow(pred_colored)
    axes[1].set_title('Prediction')
    axes[1].axis('off')
    
    # Ground truth
    if ground_truth is not None:
        gt_colored = decode_single_label(ground_truth)
        axes[2].imshow(gt_colored)
        axes[2].set_title('Ground Truth')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_edge_from_label(label: np.ndarray, edge_width: int = 1) -> np.ndarray:
    """
    Create edge map from segmentation label.
    
    Args:
        label: segmentation label [height, width]
        edge_width: width of edge pixels
    
    Returns:
        Binary edge map
    """
    # Create edge map using morphological operations
    kernel = np.ones((edge_width * 2 + 1, edge_width * 2 + 1), np.uint8)
    
    # Find edges by comparing dilated and eroded versions
    dilated = cv2.dilate(label.astype(np.uint8), kernel, iterations=1)
    eroded = cv2.erode(label.astype(np.uint8), kernel, iterations=1)
    
    # Edge pixels are where dilation and erosion differ
    edges = (dilated != eroded).astype(np.float32)
    
    return edges


def colormap_to_label(colormap_image: np.ndarray) -> np.ndarray:
    """
    Convert colormap image back to label array.
    
    Args:
        colormap_image: RGB image with color-coded labels
    
    Returns:
        Label array with class indices
    """
    height, width = colormap_image.shape[:2]
    label = np.zeros((height, width), dtype=np.uint8)
    
    colormap = np.array(LABEL_COLOURS, dtype=np.uint8)
    
    for cls, color in enumerate(colormap):
        # Find pixels matching this color
        mask = np.all(colormap_image == color, axis=-1)
        label[mask] = cls
    
    return label


# Backward compatibility functions
def decode_labels_tf_style(mask, num_images=1, num_classes=20):
    """TensorFlow-style decode_labels for backward compatibility"""
    return decode_labels(mask, num_images, num_classes)


def prepare_label_tf_style(input_batch, new_size, one_hot=True):
    """TensorFlow-style prepare_label for backward compatibility"""
    return prepare_label(input_batch, tuple(new_size), one_hot)


def inv_preprocess_tf_style(imgs, mean=TF_IMG_MEAN):
    """TensorFlow-style inv_preprocess for backward compatibility"""
    return inv_preprocess(imgs, mean)
