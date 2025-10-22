"""
StockWiseAI Models Package
Advanced AI models for financial time series prediction
"""

from .lstm import LSTMModel
from .bidirectional_lstm import BiLSTMModel, create_bilstm_model
from .transformer import TransformerModel, create_transformer_model
from .ensemble import EnsembleModel, create_ensemble_model
from .model_factory import (
    ModelFactory,
    create_lstm,
    create_bilstm,
    create_transformer,
    create_ensemble,
    get_model_recommendation
)

__all__ = [
    # Base models
    'LSTMModel',
    'BiLSTMModel', 
    'TransformerModel',
    'EnsembleModel',
    
    # Factory functions
    'ModelFactory',
    'create_lstm',
    'create_bilstm',
    'create_transformer',
    'create_ensemble',
    'create_bilstm_model',
    'create_transformer_model',
    'create_ensemble_model',
    'get_model_recommendation'
]

# Model version info
__version__ = "2.0.0"
__models__ = ["LSTM", "BiLSTM", "Transformer", "Ensemble"]
