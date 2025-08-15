#!/usr/bin/env python3
"""
PyTorch training script for CIHP PGN model
Converted from TensorFlow version with GPU support
"""
import os
import sys
import argparse
import logging
import time
from typing import Dict, Any

# Suppress TensorFlow warnings before any imports that might trigger TF
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN optimizations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

from utils.model_pgn_pytorch import PGNModel
from utils.data_loader_pytorch_main import create_dataloader


class PGNTrainer:
    """PGN model trainer using PyTorch"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # Initialize model
        self.model = PGNModel(n_classes=config['n_classes']).to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=config['learning_rate'],
            momentum=config['momentum'],
            weight_decay=1e-4
        )
        
        # Initialize loss functions
        self.parsing_criterion = nn.CrossEntropyLoss(ignore_index=255)
        self.edge_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config['edge_pos_weight']).to(self.device))
        
        # Initialize data loaders
        self.train_loader = create_dataloader(
            data_dir=config['data_dir'],
            list_path=config['list_path'],
            batch_size=config['batch_size'],
            input_size=config['input_size'],
            is_training=True,
            num_workers=4
        )
        
        # TensorBoard writer
        self.writer = SummaryWriter(config['log_dir'])
        
        # Metrics
        self.global_step = 0
        self.best_loss = float('inf')
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(config['log_dir'], 'training.log')),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        self.logger.info(f"Training configuration:")
        for key, value in config.items():
            self.logger.info(f"  {key}: {value}")
    
    def compute_losses(self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute all losses"""
        parsing_label = targets['parsing_label']
        edge_label = targets['edge_label']
        
        # Parsing losses
        parsing_loss_1 = self.parsing_criterion(outputs['parsing_fc'], parsing_label)
        parsing_loss_2 = self.parsing_criterion(outputs['parsing_rf_fc'], parsing_label)
        parsing_loss = parsing_loss_1 + parsing_loss_2
        
        # Edge losses
        edge_loss_1 = self.edge_criterion(outputs['edge_fc'], edge_label)
        edge_loss_2 = self.edge_criterion(outputs['edge_rf_fc'], edge_label)
        edge_loss_res5 = self.edge_criterion(outputs['fc1_edge_res5'], edge_label)
        edge_loss_res4 = self.edge_criterion(outputs['fc1_edge_res4'], edge_label)
        edge_loss_res3 = self.edge_criterion(outputs['fc1_edge_res3'], edge_label)
        
        edge_loss = (edge_loss_1 + edge_loss_2 + edge_loss_res5 + edge_loss_res4 + edge_loss_res3) / 5
        
        # Total loss
        total_loss = (
            self.config['p_weight'] * parsing_loss + 
            self.config['e_weight'] * edge_loss
        )
        
        return {
            'total_loss': total_loss,
            'parsing_loss': parsing_loss,
            'edge_loss': edge_loss,
            'parsing_loss_1': parsing_loss_1,
            'parsing_loss_2': parsing_loss_2,
            'edge_loss_1': edge_loss_1,
            'edge_loss_2': edge_loss_2
        }
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train one epoch"""
        self.model.train()
        
        epoch_losses = {
            'total_loss': 0.0,
            'parsing_loss': 0.0,
            'edge_loss': 0.0
        }
        
        num_batches = len(self.train_loader)
        
        # Create progress bar for batches
        pbar = tqdm(self.train_loader, 
                   desc=f'Epoch {epoch+1}/{self.config["num_epochs"]}',
                   unit='batch',
                   leave=False)
        
        for batch_idx, batch_data in enumerate(pbar):
            # Unpack batch data (dataloader returns list)
            images, parsing_labels, edge_labels = batch_data
            
            # Move data to device
            images = images.to(self.device)
            parsing_labels = parsing_labels.to(self.device)
            edge_labels = edge_labels.to(self.device)
            
            targets = {
                'parsing_label': parsing_labels,
                'edge_label': edge_labels
            }
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Compute losses
            losses = self.compute_losses(outputs, targets)
            
            # Backward pass
            losses['total_loss'].backward()
            self.optimizer.step()
            
            # Update metrics
            for key in epoch_losses:
                epoch_losses[key] += losses[key].item()
            
            self.global_step += 1
            
            # Log to TensorBoard
            if batch_idx % 10 == 0:
                for key, value in losses.items():
                    self.writer.add_scalar(f'Train/{key}', value.item(), self.global_step)
                
                # Log learning rate
                self.writer.add_scalar('Train/learning_rate', self.optimizer.param_groups[0]['lr'], self.global_step)
            
            # Update progress bar with current losses
            pbar.set_postfix({
                'Loss': f"{losses['total_loss'].item():.4f}",
                'Parse': f"{losses['parsing_loss'].item():.4f}", 
                'Edge': f"{losses['edge_loss'].item():.4f}"
            })
        
        # Close progress bar
        pbar.close()
        
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        return epoch_losses
    
    def save_checkpoint(self, epoch: int, loss: float):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'global_step': self.global_step,
            'config': self.config
        }
        
        # Save latest checkpoint
        checkpoint_path = os.path.join(self.config['snapshot_dir'], 'last_checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best checkpoint
        if loss < self.best_loss:
            self.best_loss = loss
            best_path = os.path.join(self.config['snapshot_dir'], 'best_checkpoint.pth')
            torch.save(checkpoint, best_path)
            self.logger.info(f"BEST: Saved best checkpoint: {best_path}")
        
        # Save epoch checkpoint
        epoch_path = os.path.join(self.config['snapshot_dir'], f'checkpoint_epoch_{epoch:04d}.pth')
        torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            self.best_loss = checkpoint.get('loss', float('inf'))
            self.global_step = checkpoint.get('global_step', 0)
            self.logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}, global_step {self.global_step}")
            return start_epoch
        return 0
    
    def train(self):
        """Main training loop"""
        start_epoch = 0
        
        # Try to load existing checkpoint
        latest_checkpoint = os.path.join(self.config['snapshot_dir'], 'last_checkpoint.pth')
        if os.path.exists(latest_checkpoint):
            start_epoch = self.load_checkpoint(latest_checkpoint)
        
        self.logger.info(f"Starting training from epoch {start_epoch}")
        
        # Create progress bar for epochs
        epoch_pbar = tqdm(range(start_epoch, self.config['num_epochs']),
                         desc='Training Progress',
                         unit='epoch',
                         initial=start_epoch,
                         total=self.config['num_epochs'])
        
        for epoch in epoch_pbar:
            epoch_start_time = time.time()
            
            # Train one epoch
            epoch_losses = self.train_epoch(epoch)
            
            epoch_time = time.time() - epoch_start_time
            
            # Log epoch results
            self.logger.info(
                f"EPOCH {epoch:3d}/{self.config['num_epochs']:3d} completed in {epoch_time:.1f}s - "
                f"Total Loss: {epoch_losses['total_loss']:.4f}, "
                f"Parsing Loss: {epoch_losses['parsing_loss']:.4f}, "
                f"Edge Loss: {epoch_losses['edge_loss']:.4f}"
            )
            
            # Update epoch progress bar
            epoch_pbar.set_postfix({
                'Total Loss': f"{epoch_losses['total_loss']:.4f}",
                'Parse Loss': f"{epoch_losses['parsing_loss']:.4f}",
                'Edge Loss': f"{epoch_losses['edge_loss']:.4f}",
                'Time': f"{epoch_time:.1f}s"
            })
            
            # Log to TensorBoard
            for key, value in epoch_losses.items():
                self.writer.add_scalar(f'Epoch/{key}', value, epoch)
            
            # Save checkpoint
            if (epoch + 1) % self.config['save_every'] == 0 or epoch == self.config['num_epochs'] - 1:
                self.save_checkpoint(epoch, epoch_losses['total_loss'])
        
        # Close epoch progress bar
        epoch_pbar.close()
        
        self.logger.info("Training completed!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train PGN model with PyTorch')
    parser.add_argument('--data_dir', type=str, default='./instance-level_human_parsing/Training', help='Dataset directory')
    parser.add_argument('--list_path', type=str, default='./instance-level_human_parsing/Training/train_id.txt', help='Training list path')
    parser.add_argument('--snapshot_dir', type=str, default='./checkpoint/CIHP_pgn_pytorch', help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='./logs/CIHP_pgn_pytorch', help='Log directory')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--input_size', type=int, nargs=2, default=[512, 512], help='Input size [height, width]')
    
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
        'p_weight': 50.0,
        'e_weight': 0.005,
        'edge_pos_weight': 2.0,
        'num_epochs': args.num_epochs,
        'save_every': 1,  # Save every epoch
    }
    
    # Create directories
    os.makedirs(config['snapshot_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Initialize trainer and start training
    trainer = PGNTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
