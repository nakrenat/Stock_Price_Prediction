"""
Transformer Model for Financial Time Series Prediction - StockWiseAI.
State-of-the-art transformer architecture for stock price prediction.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam, AdamW
import math
import numpy as np
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class TransformerModel(pl.LightningModule):
    """
    Transformer model for financial time series prediction.
    """
    
    def __init__(
        self,
        input_size: int = 1,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        output_size: int = 1,
        max_seq_len: int = 100,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        **kwargs
    ):
        """
        Initialize Transformer model.
        
        Args:
            input_size: Number of input features
            d_model: Dimension of model (embedding size)
            nhead: Number of attention heads
            num_encoder_layers: Number of encoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
            output_size: Number of output features
            max_seq_len: Maximum sequence length
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
        """
        super(TransformerModel, self).__init__()
        self.save_hyperparameters()
        
        self.d_model = d_model
        self.input_size = input_size
        self.output_size = output_size
        
        # Input projection layer
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_encoder_layers
        )
        
        # Output layers
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Multi-layer output head
        self.output_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, dim_feedforward // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 4, output_size)
        )
        
        # Global average pooling for sequence aggregation
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize model weights"""
        initrange = 0.1
        self.input_projection.weight.data.uniform_(-initrange, initrange)
        self.input_projection.bias.data.zero_()
        
        for layer in self.output_head:
            if isinstance(layer, nn.Linear):
                layer.weight.data.uniform_(-initrange, initrange)
                layer.bias.data.zero_()
    
    def create_padding_mask(self, x, seq_lengths=None):
        """Create padding mask for sequences"""
        if seq_lengths is None:
            return None
        
        batch_size, max_len = x.size(0), x.size(1)
        mask = torch.arange(max_len).expand(batch_size, max_len) >= seq_lengths.unsqueeze(1)
        return mask.to(x.device)
    
    def forward(self, x, src_key_padding_mask=None):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            src_key_padding_mask: Padding mask for attention
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Input projection
        x = self.input_projection(x) * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoder(x.transpose(0, 1)).transpose(0, 1)
        
        # Apply transformer encoder
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        
        # Layer normalization
        x = self.layer_norm(x)
        
        # Global pooling - aggregate sequence information
        # x shape: (batch_size, seq_len, d_model)
        pooled = self.global_pool(x.transpose(1, 2)).squeeze(-1)  # (batch_size, d_model)
        
        # Apply dropout
        pooled = self.dropout(pooled)
        
        # Output projection
        output = self.output_head(pooled)
        
        return output
    
    def training_step(self, batch, batch_idx):
        """Training step"""
        x, y = batch
        y_hat = self(x)
        
        # Reshape if necessary
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        if y_hat.dim() == 1:
            y_hat = y_hat.unsqueeze(-1)
        
        # Calculate loss
        loss = F.mse_loss(y_hat, y)
        
        # Calculate metrics
        mae = F.l1_loss(y_hat, y)
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_mae', mae, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step"""
        x, y = batch
        y_hat = self(x)
        
        # Reshape if necessary
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        if y_hat.dim() == 1:
            y_hat = y_hat.unsqueeze(-1)
        
        # Calculate loss
        loss = F.mse_loss(y_hat, y)
        mae = F.l1_loss(y_hat, y)
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_mae', mae, prog_bar=True)
        
        return {
            'val_loss': loss,
            'val_mae': mae,
            'y_true': y.cpu(),
            'y_pred': y_hat.cpu()
        }
    
    def test_step(self, batch, batch_idx):
        """Test step"""
        x, y = batch
        y_hat = self(x)
        
        # Reshape if necessary
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        if y_hat.dim() == 1:
            y_hat = y_hat.unsqueeze(-1)
        
        # Calculate loss
        loss = F.mse_loss(y_hat, y)
        mae = F.l1_loss(y_hat, y)
        
        return {
            'test_loss': loss,
            'test_mae': mae,
            'y_true': y.cpu(),
            'y_pred': y_hat.cpu()
        }
    
    def configure_optimizers(self):
        """Configure optimizers and schedulers"""
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        # Warm-up scheduler
        def lr_lambda(step):
            if step < 4000:
                return step / 4000
            return (self.hparams.d_model ** -0.5) * min(step ** -0.5, step * (4000 ** -1.5))
        
        scheduler = {
            'scheduler': torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda),
            'interval': 'step',
            'frequency': 1
        }
        
        return [optimizer], [scheduler]
    
    def predict(self, x):
        """Make predictions"""
        self.eval()
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                x = torch.FloatTensor(x)
            
            if x.dim() == 2:
                x = x.unsqueeze(0)  # Add batch dimension
            
            predictions = self(x)
            return predictions.cpu().numpy()


# Model configurations
TRANSFORMER_CONFIGS = {
    'small': {
        'd_model': 64,
        'nhead': 4,
        'num_encoder_layers': 3,
        'dim_feedforward': 256,
        'dropout': 0.1
    },
    'medium': {
        'd_model': 128,
        'nhead': 8,
        'num_encoder_layers': 6,
        'dim_feedforward': 512,
        'dropout': 0.1
    },
    'large': {
        'd_model': 256,
        'nhead': 16,
        'num_encoder_layers': 9,
        'dim_feedforward': 1024,
        'dropout': 0.1
    }
}


def create_transformer_model(config_name: str = 'medium', **kwargs) -> TransformerModel:
    """
    Create Transformer model with predefined configuration
    
    Args:
        config_name: Configuration name ('small', 'medium', 'large')
        **kwargs: Additional parameters to override defaults
        
    Returns:
        TransformerModel instance
    """
    if config_name not in TRANSFORMER_CONFIGS:
        raise ValueError(f"Unknown config: {config_name}. Available: {list(TRANSFORMER_CONFIGS.keys())}")
    
    config = TRANSFORMER_CONFIGS[config_name].copy()
    config.update(kwargs)
    
    return TransformerModel(**config) 