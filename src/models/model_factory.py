"""
Model Factory for StockWiseAI.
Centralized model creation and management system.
"""

import logging
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import torch

from .lstm import LSTMModel
from .bidirectional_lstm import BiLSTMModel, create_bilstm_model
from .transformer import TransformerModel, create_transformer_model  
from .ensemble import EnsembleModel, create_ensemble_model

logger = logging.getLogger(__name__)


class ModelFactory:
    """Factory class for creating and managing AI models"""
    
    # Supported model types
    SUPPORTED_MODELS = {
        'lstm': LSTMModel,
        'bilstm': BiLSTMModel,
        'transformer': TransformerModel,
        'ensemble': EnsembleModel
    }
    
    # Model configurations
    MODEL_CONFIGS = {
        'lstm': {
            'small': {'hidden_size': 64, 'num_layers': 2, 'dropout': 0.2},
            'medium': {'hidden_size': 128, 'num_layers': 3, 'dropout': 0.3},
            'large': {'hidden_size': 256, 'num_layers': 4, 'dropout': 0.4}
        },
        'bilstm': {
            'small': {'hidden_size': 64, 'num_layers': 2, 'use_attention': True, 'dropout': 0.2},
            'medium': {'hidden_size': 128, 'num_layers': 3, 'use_attention': True, 'dropout': 0.3},
            'large': {'hidden_size': 256, 'num_layers': 4, 'use_attention': True, 'dropout': 0.4}
        },
        'transformer': {
            'small': {'d_model': 64, 'nhead': 4, 'num_encoder_layers': 3, 'dim_feedforward': 256},
            'medium': {'d_model': 128, 'nhead': 8, 'num_encoder_layers': 6, 'dim_feedforward': 512},
            'large': {'d_model': 256, 'nhead': 16, 'num_encoder_layers': 9, 'dim_feedforward': 1024}
        },
        'ensemble': {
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
    }
    
    @classmethod
    def create_model(
        cls,
        model_type: str,
        config_size: str = 'medium',
        input_size: int = 1,
        output_size: int = 1,
        **kwargs
    ):
        """
        Create a model of specified type and configuration
        
        Args:
            model_type: Type of model ('lstm', 'bilstm', 'transformer', 'ensemble')
            config_size: Configuration size ('small', 'medium', 'large', etc.)
            input_size: Number of input features
            output_size: Number of output features
            **kwargs: Additional model parameters
            
        Returns:
            Model instance
        """
        if model_type not in cls.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model type: {model_type}. "
                           f"Supported types: {list(cls.SUPPORTED_MODELS.keys())}")
        
        if model_type not in cls.MODEL_CONFIGS:
            raise ValueError(f"No configuration found for model type: {model_type}")
        
        if config_size not in cls.MODEL_CONFIGS[model_type]:
            raise ValueError(f"Unsupported config size: {config_size} for {model_type}. "
                           f"Available: {list(cls.MODEL_CONFIGS[model_type].keys())}")
        
        # Get base configuration
        config = cls.MODEL_CONFIGS[model_type][config_size].copy()
        
        # Add input/output sizes
        config.update({
            'input_size': input_size,
            'output_size': output_size
        })
        
        # Override with custom parameters
        config.update(kwargs)
        
        # Create model
        model_class = cls.SUPPORTED_MODELS[model_type]
        model = model_class(**config)
        
        logger.info(f"Created {model_type} model with {config_size} configuration")
        return model
    
    @classmethod
    def create_lstm_model(cls, config_size: str = 'medium', **kwargs):
        """Create LSTM model"""
        return cls.create_model('lstm', config_size, **kwargs)
    
    @classmethod
    def create_bilstm_model(cls, config_size: str = 'medium', **kwargs):
        """Create BiLSTM model"""
        return cls.create_model('bilstm', config_size, **kwargs)
    
    @classmethod
    def create_transformer_model(cls, config_size: str = 'medium', **kwargs):
        """Create Transformer model"""
        return cls.create_model('transformer', config_size, **kwargs)
    
    @classmethod
    def create_ensemble_model(cls, config_size: str = 'standard', **kwargs):
        """Create Ensemble model"""
        return cls.create_model('ensemble', config_size, **kwargs)
    
    @classmethod
    def get_model_info(cls, model_type: str) -> Dict:
        """Get information about a model type"""
        if model_type not in cls.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        model_class = cls.SUPPORTED_MODELS[model_type]
        configs = cls.MODEL_CONFIGS.get(model_type, {})
        
        return {
            'model_class': model_class.__name__,
            'description': model_class.__doc__ or "No description available",
            'available_configs': list(configs.keys()),
            'config_details': configs
        }
    
    @classmethod
    def list_available_models(cls) -> List[str]:
        """List all available model types"""
        return list(cls.SUPPORTED_MODELS.keys())
    
    @classmethod
    def compare_model_complexity(cls, model_type: str) -> Dict:
        """Compare complexity of different configurations for a model type"""
        if model_type not in cls.MODEL_CONFIGS:
            raise ValueError(f"No configurations found for {model_type}")
        
        configs = cls.MODEL_CONFIGS[model_type]
        complexity_info = {}
        
        for config_name, config in configs.items():
            if model_type == 'lstm':
                complexity = config.get('hidden_size', 0) * config.get('num_layers', 0)
            elif model_type == 'bilstm':
                complexity = config.get('hidden_size', 0) * config.get('num_layers', 0) * 2  # Bidirectional
            elif model_type == 'transformer':
                complexity = config.get('d_model', 0) * config.get('num_encoder_layers', 0)
            else:
                complexity = 0
            
            complexity_info[config_name] = {
                'complexity_score': complexity,
                'parameters': config
            }
        
        return complexity_info
    
    @classmethod
    def recommend_model(cls, dataset_size: int, available_memory_gb: float = 8.0) -> Dict:
        """
        Recommend best model configuration based on dataset size and available resources
        
        Args:
            dataset_size: Number of training samples
            available_memory_gb: Available GPU/RAM memory in GB
            
        Returns:
            Recommendation dictionary
        """
        recommendations = []
        
        # Small dataset (< 1000 samples)
        if dataset_size < 1000:
            recommendations.append({
                'model_type': 'lstm',
                'config_size': 'small',
                'reason': 'Small dataset - simple LSTM prevents overfitting',
                'priority': 1
            })
            recommendations.append({
                'model_type': 'bilstm',
                'config_size': 'small', 
                'reason': 'Small dataset with bidirectional processing',
                'priority': 2
            })
        
        # Medium dataset (1000-10000 samples)
        elif dataset_size < 10000:
            recommendations.append({
                'model_type': 'bilstm',
                'config_size': 'medium',
                'reason': 'Medium dataset - BiLSTM with attention',
                'priority': 1
            })
            recommendations.append({
                'model_type': 'transformer',
                'config_size': 'small',
                'reason': 'Transformer for pattern recognition',
                'priority': 2
            })
            recommendations.append({
                'model_type': 'ensemble',
                'config_size': 'light',
                'reason': 'Light ensemble for better predictions',
                'priority': 3
            })
        
        # Large dataset (> 10000 samples)
        else:
            if available_memory_gb >= 16:
                recommendations.append({
                    'model_type': 'ensemble',
                    'config_size': 'standard',
                    'reason': 'Large dataset with sufficient memory - standard ensemble',
                    'priority': 1
                })
                recommendations.append({
                    'model_type': 'transformer',
                    'config_size': 'medium',
                    'reason': 'Large dataset - medium transformer',
                    'priority': 2
                })
            elif available_memory_gb >= 8:
                recommendations.append({
                    'model_type': 'ensemble',
                    'config_size': 'light',
                    'reason': 'Large dataset with limited memory - light ensemble',
                    'priority': 1
                })
                recommendations.append({
                    'model_type': 'bilstm',
                    'config_size': 'medium',
                    'reason': 'Efficient BiLSTM for large dataset',
                    'priority': 2
                })
            else:
                recommendations.append({
                    'model_type': 'bilstm',
                    'config_size': 'small',
                    'reason': 'Memory constrained - small BiLSTM',
                    'priority': 1
                })
                recommendations.append({
                    'model_type': 'lstm',
                    'config_size': 'medium',
                    'reason': 'Memory efficient LSTM',
                    'priority': 2
                })
        
        return {
            'dataset_size': dataset_size,
            'available_memory_gb': available_memory_gb,
            'recommendations': sorted(recommendations, key=lambda x: x['priority'])
        }
    
    @classmethod
    def save_model(cls, model, filepath: str, metadata: Optional[Dict] = None):
        """Save model with metadata"""
        save_dict = {
            'model_state_dict': model.state_dict(),
            'model_type': model.__class__.__name__,
            'hparams': model.hparams if hasattr(model, 'hparams') else {},
            'metadata': metadata or {}
        }
        
        torch.save(save_dict, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str, model_type: str = None, **kwargs):
        """Load model from file"""
        checkpoint = torch.load(filepath, map_location='cpu')
        
        if model_type is None:
            model_type = checkpoint.get('model_type', 'LSTMModel').lower()
            # Convert class name to model type
            if 'bilstm' in model_type:
                model_type = 'bilstm'
            elif 'transformer' in model_type:
                model_type = 'transformer'
            elif 'ensemble' in model_type:
                model_type = 'ensemble'
            else:
                model_type = 'lstm'
        
        # Load hyperparameters
        hparams = checkpoint.get('hparams', {})
        hparams.update(kwargs)
        
        # Create model
        if model_type == 'ensemble' and 'EnsembleModel' in checkpoint.get('model_type', ''):
            model = EnsembleModel(**hparams)
        else:
            model = cls.create_model(model_type, **hparams)
        
        # Load state
        model.load_state_dict(checkpoint['model_state_dict'])
        
        logger.info(f"Model loaded from {filepath}")
        return model, checkpoint.get('metadata', {})


# Convenience functions
def create_lstm(config='medium', **kwargs):
    """Create LSTM model"""
    return ModelFactory.create_lstm_model(config, **kwargs)

def create_bilstm(config='medium', **kwargs):
    """Create BiLSTM model"""
    return ModelFactory.create_bilstm_model(config, **kwargs)

def create_transformer(config='medium', **kwargs):
    """Create Transformer model"""
    return ModelFactory.create_transformer_model(config, **kwargs)

def create_ensemble(config='standard', **kwargs):
    """Create Ensemble model"""
    return ModelFactory.create_ensemble_model(config, **kwargs)

def get_model_recommendation(dataset_size, memory_gb=8.0):
    """Get model recommendation"""
    return ModelFactory.recommend_model(dataset_size, memory_gb) 