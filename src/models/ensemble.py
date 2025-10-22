"""
Ensemble Model System for StockWiseAI.
Combines LSTM, BiLSTM, and Transformer models for superior predictions.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import pickle

from .lstm import LSTMModel
from .bidirectional_lstm import BiLSTMModel  
from .transformer import TransformerModel

logger = logging.getLogger(__name__)


class EnsembleModel(pl.LightningModule):
    """
    Ensemble model combining LSTM, BiLSTM, and Transformer models.
    """
    
    def __init__(
        self,
        input_size: int = 1,
        output_size: int = 1,
        ensemble_method: str = 'weighted_average',
        weights: Optional[List[float]] = None,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        model_configs: Optional[Dict] = None,
        **kwargs
    ):
        """
        Initialize Ensemble model.
        
        Args:
            input_size: Number of input features
            output_size: Number of output features
            ensemble_method: Method to combine predictions ('average', 'weighted_average', 'voting')
            weights: Weights for weighted average (if None, equal weights)
            learning_rate: Learning rate for fine-tuning
            weight_decay: Weight decay for regularization
            model_configs: Configuration for individual models
        """
        super(EnsembleModel, self).__init__()
        self.save_hyperparameters()
        
        self.input_size = input_size
        self.output_size = output_size
        self.ensemble_method = ensemble_method
        
        # Default model configurations
        if model_configs is None:
            model_configs = {
                'lstm': {'hidden_size': 128, 'num_layers': 3},
                'bilstm': {'hidden_size': 128, 'num_layers': 3, 'use_attention': True},
                'transformer': {'d_model': 128, 'nhead': 8, 'num_encoder_layers': 6}
            }
        
        # Initialize individual models
        self.lstm_model = LSTMModel(
            input_size=input_size,
            output_size=output_size,
            **model_configs.get('lstm', {})
        )
        
        self.bilstm_model = BiLSTMModel(
            input_size=input_size,
            output_size=output_size,
            **model_configs.get('bilstm', {})
        )
        
        self.transformer_model = TransformerModel(
            input_size=input_size,
            output_size=output_size,
            **model_configs.get('transformer', {})
        )
        
        # Ensemble weights
        if weights is None:
            self.weights = torch.nn.Parameter(torch.ones(3) / 3)  # Equal weights initially
        else:
            self.weights = torch.nn.Parameter(torch.tensor(weights, dtype=torch.float32))
        
        # Meta-learner for advanced ensemble (optional)
        self.meta_learner = nn.Sequential(
            nn.Linear(3, 16),  # 3 model outputs
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
        
        # Model names for tracking
        self.model_names = ['LSTM', 'BiLSTM', 'Transformer']
    
    def forward(self, x):
        """
        Forward pass through ensemble
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Ensemble prediction and individual model predictions
        """
        # Get predictions from all models
        lstm_pred = self.lstm_model(x)
        bilstm_pred = self.bilstm_model(x)
        transformer_pred = self.transformer_model(x)
        
        # Stack predictions
        individual_preds = torch.stack([lstm_pred, bilstm_pred, transformer_pred], dim=-1)
        
        if self.ensemble_method == 'average':
            # Simple average
            ensemble_pred = torch.mean(individual_preds, dim=-1, keepdim=True)
            
        elif self.ensemble_method == 'weighted_average':
            # Weighted average with learnable weights
            weights = F.softmax(self.weights, dim=0)
            ensemble_pred = torch.sum(individual_preds * weights, dim=-1, keepdim=True)
            
        elif self.ensemble_method == 'meta_learning':
            # Meta-learner approach
            batch_size = individual_preds.size(0)
            meta_input = individual_preds.view(batch_size, -1)
            ensemble_pred = self.meta_learner(meta_input)
            
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")
        
        return ensemble_pred, {
            'lstm': lstm_pred,
            'bilstm': bilstm_pred,
            'transformer': transformer_pred,
            'weights': F.softmax(self.weights, dim=0) if self.ensemble_method == 'weighted_average' else None
        }
    
    def training_step(self, batch, batch_idx):
        """Training step"""
        x, y = batch
        ensemble_pred, individual_preds = self(x)
        
        # Reshape if necessary
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        if ensemble_pred.dim() == 1:
            ensemble_pred = ensemble_pred.unsqueeze(-1)
        
        # Calculate ensemble loss
        ensemble_loss = F.mse_loss(ensemble_pred, y)
        
        # Calculate individual losses for monitoring
        individual_losses = {}
        for name, pred in individual_preds.items():
            if isinstance(pred, torch.Tensor):
                if pred.dim() == 1:
                    pred = pred.unsqueeze(-1)
                individual_losses[f'{name}_loss'] = F.mse_loss(pred, y)
        
        # Calculate metrics
        mae = F.l1_loss(ensemble_pred, y)
        
        # Log metrics
        self.log('train_loss', ensemble_loss, prog_bar=True)
        self.log('train_mae', mae, prog_bar=True)
        
        # Log individual losses
        for name, loss in individual_losses.items():
            self.log(f'train_{name}', loss)
        
        # Log ensemble weights
        if individual_preds['weights'] is not None:
            for i, weight in enumerate(individual_preds['weights']):
                self.log(f'weight_{self.model_names[i]}', weight)
        
        return ensemble_loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step"""
        x, y = batch
        ensemble_pred, individual_preds = self(x)
        
        # Reshape if necessary
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        if ensemble_pred.dim() == 1:
            ensemble_pred = ensemble_pred.unsqueeze(-1)
        
        # Calculate ensemble loss
        ensemble_loss = F.mse_loss(ensemble_pred, y)
        mae = F.l1_loss(ensemble_pred, y)
        
        # Calculate individual losses
        individual_losses = {}
        for name, pred in individual_preds.items():
            if isinstance(pred, torch.Tensor):
                if pred.dim() == 1:
                    pred = pred.unsqueeze(-1)
                individual_losses[f'{name}_loss'] = F.mse_loss(pred, y)
        
        # Log metrics
        self.log('val_loss', ensemble_loss, prog_bar=True)
        self.log('val_mae', mae, prog_bar=True)
        
        # Log individual losses
        for name, loss in individual_losses.items():
            self.log(f'val_{name}', loss)
        
        return {
            'val_loss': ensemble_loss,
            'val_mae': mae,
            'y_true': y.cpu(),
            'y_pred': ensemble_pred.cpu(),
            'individual_preds': {k: v.cpu() for k, v in individual_preds.items() if isinstance(v, torch.Tensor)}
        }
    
    def test_step(self, batch, batch_idx):
        """Test step"""
        x, y = batch
        ensemble_pred, individual_preds = self(x)
        
        # Reshape if necessary
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        if ensemble_pred.dim() == 1:
            ensemble_pred = ensemble_pred.unsqueeze(-1)
        
        # Calculate ensemble loss
        ensemble_loss = F.mse_loss(ensemble_pred, y)
        mae = F.l1_loss(ensemble_pred, y)
        
        return {
            'test_loss': ensemble_loss,
            'test_mae': mae,
            'y_true': y.cpu(),
            'y_pred': ensemble_pred.cpu(),
            'individual_preds': {k: v.cpu() for k, v in individual_preds.items() if isinstance(v, torch.Tensor)}
        }
    
    def configure_optimizers(self):
        """Configure optimizers and schedulers"""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        scheduler = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                mode='min',
                factor=0.5,
                patience=15,
                verbose=True
            ),
            'monitor': 'val_loss',
            'frequency': 1
        }
        
        return [optimizer], [scheduler]
    
    def predict(self, x, return_individual=False):
        """
        Make predictions
        
        Args:
            x: Input data
            return_individual: Whether to return individual model predictions
            
        Returns:
            Ensemble predictions and optionally individual predictions
        """
        self.eval()
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                x = torch.FloatTensor(x)
            
            if x.dim() == 2:
                x = x.unsqueeze(0)  # Add batch dimension
            
            ensemble_pred, individual_preds = self(x)
            
            if return_individual:
                return (
                    ensemble_pred.cpu().numpy(),
                    {k: v.cpu().numpy() for k, v in individual_preds.items() if isinstance(v, torch.Tensor)}
                )
            else:
                return ensemble_pred.cpu().numpy()
    
    def get_model_weights(self):
        """Get current ensemble weights"""
        if self.ensemble_method == 'weighted_average':
            return F.softmax(self.weights, dim=0).detach().cpu().numpy()
        else:
            return np.ones(3) / 3
    
    def save_ensemble(self, path: str):
        """Save ensemble model"""
        save_dict = {
            'state_dict': self.state_dict(),
            'hparams': self.hparams,
            'model_names': self.model_names,
            'weights': self.get_model_weights()
        }
        torch.save(save_dict, path)
        logger.info(f"Ensemble model saved to {path}")
    
    @classmethod
    def load_ensemble(cls, path: str):
        """Load ensemble model"""
        checkpoint = torch.load(path, map_location='cpu')
        model = cls(**checkpoint['hparams'])
        model.load_state_dict(checkpoint['state_dict'])
        logger.info(f"Ensemble model loaded from {path}")
        return model


# Ensemble configurations
ENSEMBLE_CONFIGS = {
    'light': {
        'model_configs': {
            'lstm': {'hidden_size': 64, 'num_layers': 2},
            'bilstm': {'hidden_size': 64, 'num_layers': 2, 'use_attention': False},
            'transformer': {'d_model': 64, 'nhead': 4, 'num_encoder_layers': 3}
        },
        'ensemble_method': 'average'
    },
    'standard': {
        'model_configs': {
            'lstm': {'hidden_size': 128, 'num_layers': 3},
            'bilstm': {'hidden_size': 128, 'num_layers': 3, 'use_attention': True},
            'transformer': {'d_model': 128, 'nhead': 8, 'num_encoder_layers': 6}
        },
        'ensemble_method': 'weighted_average'
    },
    'heavy': {
        'model_configs': {
            'lstm': {'hidden_size': 256, 'num_layers': 4},
            'bilstm': {'hidden_size': 256, 'num_layers': 4, 'use_attention': True},
            'transformer': {'d_model': 256, 'nhead': 16, 'num_encoder_layers': 9}
        },
        'ensemble_method': 'meta_learning'
    }
}


def create_ensemble_model(config_name: str = 'standard', **kwargs) -> EnsembleModel:
    """
    Create Ensemble model with predefined configuration
    
    Args:
        config_name: Configuration name ('light', 'standard', 'heavy')
        **kwargs: Additional parameters to override defaults
        
    Returns:
        EnsembleModel instance
    """
    if config_name not in ENSEMBLE_CONFIGS:
        raise ValueError(f"Unknown config: {config_name}. Available: {list(ENSEMBLE_CONFIGS.keys())}")
    
    config = ENSEMBLE_CONFIGS[config_name].copy()
    config.update(kwargs)
    
    return EnsembleModel(**config) 