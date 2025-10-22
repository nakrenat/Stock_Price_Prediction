"""
Bidirectional LSTM with Attention Mechanism for StockWiseAI.
Enhanced version of LSTM with bidirectional processing and attention.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam, AdamW
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)


class AttentionLayer(nn.Module):
    """Attention mechanism for sequence data"""
    
    def __init__(self, hidden_size: int):
        super(AttentionLayer, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.Linear(hidden_size, 1, bias=False)
        
    def forward(self, lstm_output):
        # lstm_output: (batch_size, seq_len, hidden_size)
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        # attention_weights: (batch_size, seq_len, 1)
        
        # Apply attention weights
        attended_output = torch.sum(attention_weights * lstm_output, dim=1)
        # attended_output: (batch_size, hidden_size)
        
        return attended_output, attention_weights


class BiLSTMModel(pl.LightningModule):
    """
    Bidirectional LSTM with Attention for stock price prediction.
    """
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.2,
        use_attention: bool = True,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        **kwargs
    ):
        """
        Initialize BiLSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            output_size: Number of output features
            dropout: Dropout rate
            use_attention: Whether to use attention mechanism
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
        """
        super(BiLSTMModel, self).__init__()
        self.save_hyperparameters()
        
        # Model architecture
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.use_attention = use_attention
        
        # Bidirectional LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,  # Key difference: bidirectional
            batch_first=True
        )
        
        # Attention mechanism
        if use_attention:
            self.attention = AttentionLayer(hidden_size * 2)  # *2 for bidirectional
            fc_input_size = hidden_size * 2
        else:
            fc_input_size = hidden_size * 2
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Linear(fc_input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize model weights"""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
                # Forget gate bias trick
                if 'bias_ih' in name:
                    n = param.size(0)
                    param.data[(n//4):(n//2)].fill_(1)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        batch_size = x.size(0)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        # lstm_out shape: (batch_size, seq_len, hidden_size * 2)
        
        if self.use_attention:
            # Apply attention mechanism
            attended_output, attention_weights = self.attention(lstm_out)
            output = self.fc_layers(attended_output)
        else:
            # Use last output from both directions
            output = self.fc_layers(lstm_out[:, -1, :])
        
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
            weight_decay=self.hparams.weight_decay
        )
        
        scheduler = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                mode='min',
                factor=0.5,
                patience=10,
                verbose=True
            ),
            'monitor': 'val_loss',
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


# Model configuration
BILSTM_CONFIGS = {
    'small': {
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.2,
        'use_attention': True
    },
    'medium': {
        'hidden_size': 128,
        'num_layers': 3,
        'dropout': 0.3,
        'use_attention': True
    },
    'large': {
        'hidden_size': 256,
        'num_layers': 4,
        'dropout': 0.4,
        'use_attention': True
    }
}


def create_bilstm_model(config_name: str = 'medium', **kwargs) -> BiLSTMModel:
    """
    Create BiLSTM model with predefined configuration
    
    Args:
        config_name: Configuration name ('small', 'medium', 'large')
        **kwargs: Additional parameters to override defaults
        
    Returns:
        BiLSTMModel instance
    """
    if config_name not in BILSTM_CONFIGS:
        raise ValueError(f"Unknown config: {config_name}. Available: {list(BILSTM_CONFIGS.keys())}")
    
    config = BILSTM_CONFIGS[config_name].copy()
    config.update(kwargs)
    
    return BiLSTMModel(**config) 