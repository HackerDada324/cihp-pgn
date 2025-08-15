#!/usr/bin/env python3
"""Test data loader format"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from utils.data_loader_pytorch_main import create_dataloader

def test_dataloader():
    """Test what format the dataloader returns"""
    print("🧪 Testing dataloader format...")
    
    # Create dataloader with small batch
    train_loader = create_dataloader(
        data_dir="./datasets/Training",
        list_path="./datasets/Training/train_id_small.txt",
        batch_size=1,
        input_size=(512, 512),
        shuffle=False,
        num_workers=0
    )
    
    # Get one batch
    for batch_idx, batch_data in enumerate(train_loader):
        print(f"📦 Batch type: {type(batch_data)}")
        
        if isinstance(batch_data, (list, tuple)):
            print(f"📦 Batch length: {len(batch_data)}")
            for i, item in enumerate(batch_data):
                print(f"  Item {i}: {type(item)}, shape: {item.shape if hasattr(item, 'shape') else 'no shape'}")
        
        elif isinstance(batch_data, dict):
            print(f"📦 Batch keys: {list(batch_data.keys())}")
            for key, item in batch_data.items():
                print(f"  {key}: {type(item)}, shape: {item.shape if hasattr(item, 'shape') else 'no shape'}")
        
        else:
            print(f"📦 Unexpected batch format: {type(batch_data)}")
        
        break  # Only test first batch
    
    print("✅ Dataloader test complete")

if __name__ == "__main__":
    test_dataloader()
