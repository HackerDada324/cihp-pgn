"""
PyTorch implementation of PGN Model
Converted from TensorFlow 2.x version while maintaining the same architecture
"""
import os
# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class ResNetBlock(nn.Module):
    """ResNet Block with bottleneck design"""
    
    def __init__(self, filters: Tuple[int, int, int], stride: int = 1, downsample: bool = False, name: str = None):
        super(ResNetBlock, self).__init__()
        self.filters = filters
        self.stride = stride
        self.downsample_flag = downsample
        
        # Main path
        self.conv1 = nn.Conv2d(filters[0], filters[0], kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(filters[0])
        
        self.conv2 = nn.Conv2d(filters[0], filters[1], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters[1])
        
        self.conv3 = nn.Conv2d(filters[1], filters[2], kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(filters[2])
        
        # Shortcut path
        if downsample:
            self.shortcut_conv = nn.Conv2d(filters[0], filters[2], kernel_size=1, stride=stride, bias=False)
            self.shortcut_bn = nn.BatchNorm2d(filters[2])
        else:
            self.shortcut_conv = None
            self.shortcut_bn = None
    
    def forward(self, x):
        identity = x
        
        # Main path
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        # Shortcut path
        if self.downsample_flag:
            identity = self.shortcut_conv(x)
            identity = self.shortcut_bn(identity)
        
        out += identity
        out = F.relu(out)
        
        return out


class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling Module"""
    
    def __init__(self, in_channels: int, out_channels: int = 256, rates: Tuple[int, ...] = (6, 12, 18)):
        super(ASPPModule, self).__init__()
        
        # 1x1 convolution
        self.conv_1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Atrous convolutions
        self.atrous_convs = nn.ModuleList()
        for rate in rates:
            self.atrous_convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        # Global average pooling
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Final 1x1 conv
        self.final_conv = nn.Sequential(
            nn.Conv2d(out_channels * (len(rates) + 2), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        # Get input size for upsampling
        size = x.shape[-2:]
        
        # 1x1 conv
        x1 = self.conv_1x1(x)
        
        # Atrous convolutions
        atrous_outputs = []
        for atrous_conv in self.atrous_convs:
            atrous_outputs.append(atrous_conv(x))
        
        # Global average pooling
        x_global = self.global_avg_pool(x)
        x_global = F.interpolate(x_global, size=size, mode='bilinear', align_corners=False)
        
        # Concatenate all outputs
        out = torch.cat([x1] + atrous_outputs + [x_global], dim=1)
        
        # Final conv and dropout
        out = self.final_conv(out)
        out = self.dropout(out)
        
        return out


class PGNModel(nn.Module):
    """Part Grouping Network model using PyTorch"""
    
    def __init__(self, n_classes: int = 20):
        super(PGNModel, self).__init__()
        self.n_classes = n_classes
        
        # Initial convolution
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn_conv1 = nn.BatchNorm2d(64)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet stages
        self.res2a = ResNetBlock((64, 64, 256), stride=1, downsample=True, name='res2a')
        self.res2b = ResNetBlock((256, 64, 256), stride=1, downsample=False, name='res2b')
        self.res2c = ResNetBlock((256, 64, 256), stride=1, downsample=False, name='res2c')
        
        self.res3a = ResNetBlock((256, 128, 512), stride=2, downsample=True, name='res3a')
        self.res3b = ResNetBlock((512, 128, 512), stride=1, downsample=False, name='res3b')
        self.res3c = ResNetBlock((512, 128, 512), stride=1, downsample=False, name='res3c')
        self.res3d = ResNetBlock((512, 128, 512), stride=1, downsample=False, name='res3d')
        
        self.res4a = ResNetBlock((512, 256, 1024), stride=2, downsample=True, name='res4a')
        self.res4b = ResNetBlock((1024, 256, 1024), stride=1, downsample=False, name='res4b')
        self.res4c = ResNetBlock((1024, 256, 1024), stride=1, downsample=False, name='res4c')
        self.res4d = ResNetBlock((1024, 256, 1024), stride=1, downsample=False, name='res4d')
        self.res4e = ResNetBlock((1024, 256, 1024), stride=1, downsample=False, name='res4e')
        self.res4f = ResNetBlock((1024, 256, 1024), stride=1, downsample=False, name='res4f')
        
        self.res5a = ResNetBlock((1024, 512, 2048), stride=1, downsample=True, name='res5a')  # stride=1 for dense prediction
        self.res5b = ResNetBlock((2048, 512, 2048), stride=1, downsample=False, name='res5b')
        self.res5c = ResNetBlock((2048, 512, 2048), stride=1, downsample=False, name='res5c')
        
        # ASPP modules
        self.aspp_parsing = ASPPModule(2048, 256, rates=(6, 12, 18))
        self.aspp_edge = ASPPModule(2048, 256, rates=(6, 12, 18))
        
        # Final classification layers
        self.parsing_fc = nn.Conv2d(256, n_classes, kernel_size=1)
        self.parsing_rf_fc = nn.Conv2d(256, n_classes, kernel_size=1)
        
        self.edge_fc = nn.Conv2d(256, 1, kernel_size=1)
        self.edge_rf_fc = nn.Conv2d(256, 1, kernel_size=1)
        
        # Multi-scale edge detection
        self.fc1_edge_res5 = nn.Conv2d(2048, 1, kernel_size=1)
        self.fc1_edge_res4 = nn.Conv2d(1024, 1, kernel_size=1)
        self.fc1_edge_res3 = nn.Conv2d(512, 1, kernel_size=1)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Store intermediate features for edge detection
        features = {}
        input_size = x.shape[-2:]
        
        # Initial convolution
        x = self.conv1(x)
        x = self.bn_conv1(x)
        x = F.relu(x)
        x = self.max_pool(x)
        
        # ResNet stages
        x = self.res2a(x)
        x = self.res2b(x)
        x = self.res2c(x)
        features['res2'] = x
        
        x = self.res3a(x)
        x = self.res3b(x)
        x = self.res3c(x)
        x = self.res3d(x)
        features['res3'] = x
        
        x = self.res4a(x)
        x = self.res4b(x)
        x = self.res4c(x)
        x = self.res4d(x)
        x = self.res4e(x)
        x = self.res4f(x)
        features['res4'] = x
        
        x = self.res5a(x)
        x = self.res5b(x)
        x = self.res5c(x)
        features['res5'] = x
        
        # Parsing branch
        parsing_feat = self.aspp_parsing(x)
        parsing_feat = self.dropout(parsing_feat)
        
        parsing_out1 = self.parsing_fc(parsing_feat)
        parsing_out2 = self.parsing_rf_fc(parsing_feat)
        
        # Edge branch
        edge_feat = self.aspp_edge(x)
        edge_feat = self.dropout(edge_feat)
        
        edge_out1_final = self.edge_fc(edge_feat)
        edge_out2_final = self.edge_rf_fc(edge_feat)
        
        # Multi-scale edge outputs
        edge_out1_res5 = self.fc1_edge_res5(features['res5'])
        edge_out1_res4 = self.fc1_edge_res4(features['res4'])
        edge_out1_res3 = self.fc1_edge_res3(features['res3'])
        
        # Resize outputs to input size
        parsing_out1 = F.interpolate(parsing_out1, size=input_size, mode='bilinear', align_corners=False)
        parsing_out2 = F.interpolate(parsing_out2, size=input_size, mode='bilinear', align_corners=False)
        
        edge_out1_final = F.interpolate(edge_out1_final, size=input_size, mode='bilinear', align_corners=False)
        edge_out2_final = F.interpolate(edge_out2_final, size=input_size, mode='bilinear', align_corners=False)
        edge_out1_res5 = F.interpolate(edge_out1_res5, size=input_size, mode='bilinear', align_corners=False)
        edge_out1_res4 = F.interpolate(edge_out1_res4, size=input_size, mode='bilinear', align_corners=False)
        edge_out1_res3 = F.interpolate(edge_out1_res3, size=input_size, mode='bilinear', align_corners=False)
        
        return {
            'parsing_fc': parsing_out1,
            'parsing_rf_fc': parsing_out2,
            'edge_fc': edge_out1_final,
            'edge_rf_fc': edge_out2_final,
            'fc1_edge_res5': edge_out1_res5,
            'fc1_edge_res4': edge_out1_res4,
            'fc1_edge_res3': edge_out1_res3,
        }


def create_pgn_model(n_classes: int = 20) -> PGNModel:
    """Create and return a PGN model"""
    model = PGNModel(n_classes=n_classes)
    return model


if __name__ == "__main__":
    # Test the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = create_pgn_model(n_classes=20).to(device)
    
    # Test forward pass
    test_input = torch.randn(2, 3, 512, 512).to(device)
    outputs = model(test_input)
    
    print("Output shapes:")
    for key, value in outputs.items():
        print(f"{key}: {value.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
