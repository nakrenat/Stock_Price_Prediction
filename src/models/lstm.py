"""
LSTM model implementation using PyTorch Lightning for StockWiseAI.
Supports various LSTM architectures for stock price prediction.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam, AdamW, SGD, RMSprop
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR, ExponentialLR
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)


class LSTMModel(pl.LightningModule):
    """
    LSTM model for stock price prediction using PyTorch Lightning.
    """
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        optimizer: str = "Adam",
        scheduler_config: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Initialize LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            output_size: Number of output features
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
            optimizer: Optimizer type
            scheduler_config: Learning rate scheduler configuration
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer_name = optimizer
        self.scheduler_config = scheduler_config or {}
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Calculate the size after LSTM
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Fully connected layers
        self.fc1 = nn.Linear(lstm_output_size, hidden_size)
        self.dropout_layer = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc_out = nn.Linear(hidden_size // 2, output_size)
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        
        # Initialize weights
        self._init_weights()
        
        # Training metrics
        self.train_losses = []
        self.val_losses = []
        
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif 'fc' in name and 'weight' in name:
                nn.init.xavier_uniform_(param.data)
    
    def forward(self, x):
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        batch_size = x.size(0)
        
        # Initialize hidden state
        h0, c0 = self._init_hidden(batch_size, x.device)
        
        # LSTM forward pass
        lstm_out, (hn, cn) = self.lstm(x, (h0, c0))
        
        # Take the last output
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            last_output = torch.cat((hn[-2], hn[-1]), dim=1)
        else:
            last_output = hn[-1]
        
        # Fully connected layers with residual connection
        out = F.relu(self.fc1(last_output))
        
        # Apply batch normalization
        if out.size(0) > 1:  # Only apply if batch size > 1
            out = self.batch_norm(out)
        
        out = self.dropout_layer(out)
        out = F.relu(self.fc2(out))
        out = self.dropout_layer(out)
        output = self.fc_out(out)
        
        return output
    
    def _init_hidden(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize hidden and cell states."""
        num_directions = 2 if self.bidirectional else 1
        h0 = torch.zeros(
            self.num_layers * num_directions,
            batch_size,
            self.hidden_size,
            device=device
        )
        c0 = torch.zeros(
            self.num_layers * num_directions,
            batch_size,
            self.hidden_size,
            device=device
        )
        return h0, c0
    
    def training_step(self, batch, batch_idx):
        """Training step."""
        x, y = batch
        y_hat = self(x)
        
        # Ensure y has the same shape as y_hat
        if y.dim() == 1:
            y = y.unsqueeze(1)
        
        loss = F.mse_loss(y_hat, y)
        
        # Log metrics
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step."""
        x, y = batch
        y_hat = self(x)
        
        # Ensure y has the same shape as y_hat
        if y.dim() == 1:
            y = y.unsqueeze(1)
        
        loss = F.mse_loss(y_hat, y)
        
        # Calculate additional metrics
        y_np = y.detach().cpu().numpy()
        y_hat_np = y_hat.detach().cpu().numpy()
        
        mae = mean_absolute_error(y_np, y_hat_np)
        
        # Log metrics
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_mae', mae, on_step=False, on_epoch=True, prog_bar=True)
        
        return {
            'val_loss': loss,
            'val_mae': mae,
            'y_true': y_np,
            'y_pred': y_hat_np
        }
    
    def test_step(self, batch, batch_idx):
        """Test step."""
        x, y = batch
        y_hat = self(x)
        
        # Ensure y has the same shape as y_hat
        if y.dim() == 1:
            y = y.unsqueeze(1)
        
        loss = F.mse_loss(y_hat, y)
        
        # Calculate metrics
        y_np = y.detach().cpu().numpy()
        y_hat_np = y_hat.detach().cpu().numpy()
        
        mae = mean_absolute_error(y_np, y_hat_np)
        rmse = np.sqrt(mean_squared_error(y_np, y_hat_np))
        
        try:
            r2 = r2_score(y_np, y_hat_np)
        except:
            r2 = 0.0
        
        # Log metrics
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        self.log('test_mae', mae, on_step=False, on_epoch=True)
        self.log('test_rmse', rmse, on_step=False, on_epoch=True)
        self.log('test_r2', r2, on_step=False, on_epoch=True)
        
        return {
            'test_loss': loss,
            'test_mae': mae,
            'test_rmse': rmse,
            'test_r2': r2,
            'y_true': y_np,
            'y_pred': y_hat_np
        }
    
    def predict_step(self, batch, batch_idx):
        """Prediction step."""
        x, _ = batch
        y_hat = self(x)
        return y_hat
    
    def configure_optimizers(self):
        """Configure optimizers and schedulers."""
        # Configure optimizer
        if self.optimizer_name.lower() == "adam":
            optimizer = Adam(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif self.optimizer_name.lower() == "adamw":
            optimizer = AdamW(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif self.optimizer_name.lower() == "sgd":
            optimizer = SGD(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                momentum=0.9
            )
        elif self.optimizer_name.lower() == "rmsprop":
            optimizer = RMSprop(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        else:
            optimizer = Adam(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        
        # Configure scheduler if specified
        if not self.scheduler_config:
            return optimizer
        
        scheduler_type = self.scheduler_config.get('type', 'ReduceLROnPlateau')
        
        if scheduler_type == 'ReduceLROnPlateau':
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=self.scheduler_config.get('factor', 0.5),
                patience=self.scheduler_config.get('patience', 10),
                min_lr=self.scheduler_config.get('min_lr', 1e-6)
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'monitor': 'val_loss',
                    'frequency': 1
                }
            }
        
        elif scheduler_type == 'StepLR':
            scheduler = StepLR(
                optimizer,
                step_size=self.scheduler_config.get('step_size', 30),
                gamma=self.scheduler_config.get('gamma', 0.1)
            )
        
        elif scheduler_type == 'ExponentialLR':
            scheduler = ExponentialLR(
                optimizer,
                gamma=self.scheduler_config.get('gamma', 0.95)
            )
        
        else:
            return optimizer
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'frequency': 1
            }
        }


class BiLSTMModel(LSTMModel):
    """Bidirectional LSTM model."""
    
    def __init__(self, **kwargs):
        """Initialize bidirectional LSTM."""
        kwargs['bidirectional'] = True
        super().__init__(**kwargs)


class LSTMWithAttention(pl.LightningModule):
    """LSTM model with attention mechanism."""
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.2,
        attention_size: int = 64,
        **kwargs
    ):
        """
        Initialize LSTM with attention.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            output_size: Number of output features
            dropout: Dropout rate
            attention_size: Attention mechanism size
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.dropout = dropout
        self.attention_size = attention_size
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Attention mechanism
        self.attention = nn.Linear(hidden_size, attention_size)
        self.attention_context = nn.Linear(attention_size, 1, bias=False)
        
        # Output layers
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(self, x):
        """Forward pass with attention mechanism."""
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)  # (batch_size, seq_len, hidden_size)
        
        # Attention mechanism
        attention_weights = self.attention(lstm_out)  # (batch_size, seq_len, attention_size)
        attention_weights = torch.tanh(attention_weights)
        attention_weights = self.attention_context(attention_weights)  # (batch_size, seq_len, 1)
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # Apply attention weights
        attended_output = torch.sum(lstm_out * attention_weights, dim=1)  # (batch_size, hidden_size)
        
        # Final output
        output = self.dropout_layer(attended_output)
        output = self.fc(output)
        
        return output
    
    def training_step(self, batch, batch_idx):
        """Training step."""
        x, y = batch
        y_hat = self(x)
        
        if y.dim() == 1:
            y = y.unsqueeze(1)
        
        loss = F.mse_loss(y_hat, y)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step."""
        x, y = batch
        y_hat = self(x)
        
        if y.dim() == 1:
            y = y.unsqueeze(1)
        
        loss = F.mse_loss(y_hat, y)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss
    
    def configure_optimizers(self):
        """Configure optimizer."""
        return Adam(self.parameters(), lr=0.001)


def create_lstm_model(
    model_type: str = "LSTM",
    config: Optional[Dict[str, Any]] = None
) -> pl.LightningModule:
    """
    Factory function to create LSTM models.
    
    Args:
        model_type: Type of model ('LSTM', 'BiLSTM', 'LSTMAttention')
        config: Model configuration
        
    Returns:
        PyTorch Lightning model
    """
    if config is None:
        config = {}
    
    if model_type.upper() == "LSTM":
        return LSTMModel(**config)
    elif model_type.upper() == "BILSTM":
        return BiLSTMModel(**config)
    elif model_type.upper() == "LSTMATTENTION":
        return LSTMWithAttention(**config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test model creation
    config = {
        'input_size': 10,
        'hidden_size': 128,
        'num_layers': 2,
        'output_size': 1,
        'dropout': 0.2,
        'learning_rate': 0.001
    }
    
    # Create different model types
    lstm_model = create_lstm_model("LSTM", config)
    bilstm_model = create_lstm_model("BiLSTM", config)
    lstm_attention_model = create_lstm_model("LSTMAttention", config)
    
    print("LSTM Models created successfully!")
    print(f"LSTM parameters: {sum(p.numel() for p in lstm_model.parameters())}")
    print(f"BiLSTM parameters: {sum(p.numel() for p in bilstm_model.parameters())}")
    print(f"LSTM+Attention parameters: {sum(p.numel() for p in lstm_attention_model.parameters())}")
    
    # Test forward pass
    batch_size, seq_len, input_size = 32, 60, 10
    x = torch.randn(batch_size, seq_len, input_size)
    
    with torch.no_grad():
        output_lstm = lstm_model(x)
        output_bilstm = bilstm_model(x)
        output_attention = lstm_attention_model(x)
    
    print(f"\nOutput shapes:")
    print(f"LSTM: {output_lstm.shape}")
    print(f"BiLSTM: {output_bilstm.shape}")
    print(f"LSTM+Attention: {output_attention.shape}") 