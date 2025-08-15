#!/usr/bin/env python3
"""
PyTorch training script for PGN
Converted from TensorFlow version with GPU support
"""
import os
import sys
import argparse
import logging
import time
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

from utils.model_pgn_pytorch import PGNModel
from utils.data_loader_pytorch_main import create_dataloader

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PGNTrainer:
    """PyTorch trainer for PGN model"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Setup model
        self.model = PGNModel(n_classes=config['n_classes']).to(self.device)
        
        # Setup optimizer with polynomial learning rate decay
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=config['learning_rate'],
            momentum=config['momentum'],
            weight_decay=1e-4
        )
        
        # Learning rate scheduler (polynomial decay)
        self.scheduler = optim.lr_scheduler.PolynomialLR(
            self.optimizer,
            total_iters=config['num_epochs'] * config['steps_per_epoch'],
            power=config['power']
        )
        
        # Setup loss functions
        self.parsing_criterion = nn.CrossEntropyLoss(ignore_index=255)
        self.edge_criterion = nn.BCEWithLogitsLoss()
        
        # Setup metrics tracking
        self.train_losses = {'total': [], 'parsing': [], 'edge': []}
        
        # Setup TensorBoard
        self.writer = SummaryWriter(config['log_dir'])
        
        # Setup model saving
        os.makedirs(config['snapshot_dir'], exist_ok=True)
        
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
    
    def compute_parsing_loss(self, predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute parsing loss using cross-entropy"""
        # Flatten predictions and labels
        predictions_flat = predictions.view(-1, self.config['n_classes'])
        labels_flat = labels.view(-1)
        
        # Compute cross-entropy loss
        loss = self.parsing_criterion(predictions_flat, labels_flat)
        return loss
    
    def compute_edge_loss(self, predictions: torch.Tensor, edges: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute edge loss with class-balanced weighting"""
        # Resize predictions to match edge size if needed
        if predictions.shape[-2:] != edges.shape[-2:]:
            predictions = torch.nn.functional.interpolate(
                predictions, size=edges.shape[-2:], mode='bilinear', align_corners=False
            )
        
        # Squeeze predictions to remove channel dimension if single channel
        if predictions.shape[1] == 1:
            predictions = predictions.squeeze(1)
        
        # Create mask for valid pixels (where labels > 0)
        parsing_mask = (labels > 0).float()
        
        # Compute positive and negative weights for class balance
        pos_mask = (edges == 1).float()
        neg_mask = (edges == 0).float()
        
        total_pixels = torch.numel(edges)
        pos_pixels = torch.sum(pos_mask)
        neg_pixels = total_pixels - pos_pixels
        
        # Avoid division by zero
        pos_weight = neg_pixels / (pos_pixels + 1e-8)
        neg_weight = pos_pixels / (neg_pixels + 1e-8)
        
        # Normalize weights
        pos_weight = pos_weight / (pos_weight + neg_weight)
        neg_weight = neg_weight / (pos_weight + neg_weight)
        
        # Compute BCE loss
        bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            predictions, edges, reduction='none'
        )
        
        # Apply class weights
        weighted_loss = pos_weight * pos_mask * bce_loss + neg_weight * neg_mask * bce_loss
        
        # Apply parsing mask and return mean
        masked_loss = weighted_loss * parsing_mask
        return torch.mean(masked_loss)
    
    def train_step(self, images: torch.Tensor, labels: torch.Tensor, edges: torch.Tensor) -> Dict[str, float]:
        """Single training step"""
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        outputs = self.model(images)
        
        # Compute parsing losses
        parsing_loss_1 = self.compute_parsing_loss(outputs['parsing_fc'], labels)
        parsing_loss_2 = self.compute_parsing_loss(outputs['parsing_rf_fc'], labels)
        parsing_loss = parsing_loss_1 + parsing_loss_2
        
        # Compute edge losses
        edge_loss_1 = self.compute_edge_loss(outputs['edge_fc'], edges, labels)
        edge_loss_2 = self.compute_edge_loss(outputs['edge_rf_fc'], edges, labels)
        edge_loss_3 = self.compute_edge_loss(outputs['fc1_edge_res5'], edges, labels)
        edge_loss_4 = self.compute_edge_loss(outputs['fc1_edge_res4'], edges, labels)
        edge_loss_5 = self.compute_edge_loss(outputs['fc1_edge_res3'], edges, labels)
        
        edge_loss = edge_loss_1 + edge_loss_2 + edge_loss_3 + edge_loss_4 + edge_loss_5
        
        # Total loss
        total_loss = (self.config['p_weight'] * parsing_loss + 
                     self.config['e_weight'] * edge_loss)
        
        # Backward pass
        total_loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        
        # Return losses
        return {
            'total_loss': total_loss.item(),
            'parsing_loss': parsing_loss.item(),
            'edge_loss': edge_loss.item(),
            'learning_rate': self.scheduler.get_last_lr()[0]
        }
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train one epoch"""
        epoch_losses = {'total': 0.0, 'parsing': 0.0, 'edge': 0.0}
        num_batches = len(dataloader)
        
        self.model.train()
        
        for batch_idx, (images, labels, edges) in enumerate(dataloader):
            # Move to device
            images = images.to(self.device)
            labels = labels.to(self.device)
            edges = edges.to(self.device)
            
            # Training step
            losses = self.train_step(images, labels, edges)
            
            # Accumulate losses
            epoch_losses['total'] += losses['total_loss']
            epoch_losses['parsing'] += losses['parsing_loss']
            epoch_losses['edge'] += losses['edge_loss']
            
            # Log progress
            if batch_idx % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{self.config['num_epochs']}, "
                    f"Batch {batch_idx+1}/{num_batches}, "
                    f"Loss: {losses['total_loss']:.4f}, "
                    f"LR: {losses['learning_rate']:.6f}"
                )
            
            # Log to TensorBoard
            global_step = epoch * num_batches + batch_idx
            self.writer.add_scalar('Loss/Total', losses['total_loss'], global_step)
            self.writer.add_scalar('Loss/Parsing', losses['parsing_loss'], global_step)
            self.writer.add_scalar('Loss/Edge', losses['edge_loss'], global_step)
            self.writer.add_scalar('Learning_Rate', losses['learning_rate'], global_step)
        
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        return epoch_losses
    
    def save_checkpoint(self, epoch: int, losses: Dict[str, float]):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'losses': losses,
            'config': self.config
        }
        
        # Save latest checkpoint
        checkpoint_path = os.path.join(self.config['snapshot_dir'], 'latest_checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save epoch-specific checkpoint
        if (epoch + 1) % self.config['save_every'] == 0:
            epoch_checkpoint_path = os.path.join(
                self.config['snapshot_dir'], 
                f'checkpoint_epoch_{epoch+1:04d}.pth'
            )
            torch.save(checkpoint, epoch_checkpoint_path)
            logger.info(f"✅ Saved checkpoint: {epoch_checkpoint_path}")
    
    def train(self, dataloader: DataLoader):
        """Main training loop"""
        logger.info("Starting training...")
        start_time = time.time()
        
        for epoch in range(self.config['num_epochs']):
            epoch_start_time = time.time()
            
            # Train one epoch
            epoch_losses = self.train_epoch(dataloader, epoch)
            
            # Log epoch results
            epoch_time = time.time() - epoch_start_time
            logger.info(
                f"Epoch {epoch+1}/{self.config['num_epochs']} completed in {epoch_time:.2f}s"
            )
            logger.info(
                f"  Total Loss: {epoch_losses['total']:.4f}, "
                f"Parsing Loss: {epoch_losses['parsing']:.4f}, "
                f"Edge Loss: {epoch_losses['edge']:.4f}"
            )
            
            # Save checkpoint
            self.save_checkpoint(epoch, epoch_losses)
            
            # Log epoch metrics to TensorBoard
            self.writer.add_scalar('Epoch/Total_Loss', epoch_losses['total'], epoch)
            self.writer.add_scalar('Epoch/Parsing_Loss', epoch_losses['parsing'], epoch)
            self.writer.add_scalar('Epoch/Edge_Loss', epoch_losses['edge'], epoch)
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f}s")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train PGN model with PyTorch')
    parser.add_argument('--data_dir', type=str, default='./datasets/CIHP', help='Dataset directory')
    parser.add_argument('--list_path', type=str, default='./datasets/CIHP/list/train_rev.txt', help='Training list path')
    parser.add_argument('--snapshot_dir', type=str, default='./checkpoint/CIHP_pgn_pytorch', help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='./logs/CIHP_pgn_pytorch', help='Log directory')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--input_size', type=int, nargs=2, default=[512, 512], help='Input size [height, width]')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    
    args = parser.parse_args()
    
    # Configuration
    config = {
        'data_dir': args.data_dir,
        'list_path': args.list_path,
        'snapshot_dir': args.snapshot_dir,
        'log_dir': args.log_dir,
        'n_classes': 20,
        'input_size': tuple(args.input_size),
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'momentum': 0.9,
        'power': 0.9,
        'p_weight': 50.0,
        'e_weight': 0.005,
        'num_epochs': args.num_epochs,
        'save_every': 5,  # Save every 5 epochs
        'steps_per_epoch': 0  # Will be calculated
    }
    
    # Create directories
    os.makedirs(config['snapshot_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Create dataloader
    logger.info("Creating dataloader...")
    dataloader = create_dataloader(
        data_dir=config['data_dir'],
        list_path=config['list_path'],
        batch_size=config['batch_size'],
        input_size=config['input_size'],
        is_training=True,
        num_workers=args.num_workers,
        shuffle=True
    )
    
    # Update steps per epoch
    config['steps_per_epoch'] = len(dataloader)
    logger.info(f"Dataset loaded: {len(dataloader.dataset)} samples, {len(dataloader)} batches")
    
    # Create trainer and start training
    trainer = PGNTrainer(config)
    trainer.train(dataloader)


if __name__ == "__main__":
    main()
