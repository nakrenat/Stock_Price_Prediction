"""
Training pipeline for StockWiseAI models using PyTorch Lightning.
Handles model training, validation, and hyperparameter optimization.
"""

import logging
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping, ModelCheckpoint, LearningRateMonitor,
    RichProgressBar, RichModelSummary
)
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
import numpy as np
import pandas as pd

# StockWiseAI imports
from src.models.lstm import create_lstm_model
from src.utils.config import ConfigManager

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class StockDataModule(pl.LightningDataModule):
    """Data module for stock price prediction."""
    
    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        batch_size: int = 32,
        num_workers: int = 0
    ):
        """
        Initialize data module.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            X_test: Test features (optional)
            y_test: Test targets (optional)
            batch_size: Batch size for data loaders
            num_workers: Number of workers for data loading
        """
        super().__init__()
        self.X_train = torch.FloatTensor(X_train)
        self.y_train = torch.FloatTensor(y_train)
        self.X_val = torch.FloatTensor(X_val)
        self.y_val = torch.FloatTensor(y_val)
        
        if X_test is not None and y_test is not None:
            self.X_test = torch.FloatTensor(X_test)
            self.y_test = torch.FloatTensor(y_test)
        else:
            self.X_test = None
            self.y_test = None
            
        self.batch_size = batch_size
        self.num_workers = num_workers
        
    def train_dataloader(self):
        """Create training data loader."""
        dataset = TensorDataset(self.X_train, self.y_train)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self):
        """Create validation data loader."""
        dataset = TensorDataset(self.X_val, self.y_val)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self):
        """Create test data loader."""
        if self.X_test is not None and self.y_test is not None:
            dataset = TensorDataset(self.X_test, self.y_test)
            return DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True
            )
        return None


class ModelTrainer:
    """Handles model training and evaluation."""
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None
    ):
        """
        Initialize model trainer.
        
        Args:
            config: Configuration dictionary
            config_path: Path to configuration file
        """
        if config is None:
            if config_path:
                config_manager = ConfigManager(config_path)
            else:
                config_manager = ConfigManager()
            config = config_manager.load_config()
        
        self.config = config
        self.model_config = config.get('model', {})
        self.training_config = config.get('training', {})
        self.data_config = config.get('data', {})
        
        # Set up paths
        self.setup_paths()
        
        # Initialize components
        self.model = None
        self.data_module = None
        self.trainer = None
        self.callbacks = []
        self.logger_instances = []
        
    def setup_paths(self):
        """Set up directories for model checkpoints and logs."""
        self.checkpoint_dir = Path("models/checkpoints")
        self.log_dir = Path("logs")
        
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
    def setup_data(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None
    ):
        """
        Set up data module.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            X_test: Test features
            y_test: Test targets
        """
        batch_size = self.training_config.get('batch_size', 32)
        
        self.data_module = StockDataModule(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            batch_size=batch_size,
            num_workers=0  # Use 0 for Windows compatibility
        )
        
        logger.info(f"Data module set up with batch size: {batch_size}")
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        if X_test is not None:
            logger.info(f"Test samples: {len(X_test)}")
    
    def setup_model(
        self,
        model_type: str = "LSTM",
        input_size: Optional[int] = None,
        **model_kwargs
    ):
        """
        Set up the model.
        
        Args:
            model_type: Type of model to create
            input_size: Input feature size
            **model_kwargs: Additional model arguments
        """
        # Get model configuration
        if model_type.upper() == "LSTM":
            model_config = self.model_config.get('lstm', {})
        elif model_type.upper() == "BILSTM":
            model_config = self.model_config.get('bilstm', {})
        else:
            model_config = self.model_config.get('lstm', {})
        
        # Update with provided arguments
        model_config.update(model_kwargs)
        
        # Set input size if provided
        if input_size is not None:
            model_config['input_size'] = input_size
        
        # Add training configuration
        model_config.update({
            'learning_rate': self.training_config.get('learning_rate', 0.001),
            'weight_decay': self.training_config.get('weight_decay', 0.0001),
            'optimizer': self.training_config.get('optimizer', 'Adam'),
            'scheduler_config': self.training_config.get('scheduler', {})
        })
        
        # Create model
        self.model = create_lstm_model(model_type, model_config)
        
        logger.info(f"Model created: {model_type}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def setup_callbacks(self):
        """Set up training callbacks."""
        self.callbacks = []
        
        # Model checkpoint callback
        checkpoint_callback = ModelCheckpoint(
            dirpath=self.checkpoint_dir,
            filename="best-{epoch:02d}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=3,
            save_last=True,
            verbose=True
        )
        self.callbacks.append(checkpoint_callback)
        
        # Early stopping callback
        early_stopping_config = self.training_config.get('early_stopping', {})
        if early_stopping_config.get('patience', 0) > 0:
            early_stopping = EarlyStopping(
                monitor=early_stopping_config.get('monitor', 'val_loss'),
                patience=early_stopping_config.get('patience', 15),
                min_delta=early_stopping_config.get('min_delta', 0.001),
                mode='min',
                verbose=True
            )
            self.callbacks.append(early_stopping)
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        self.callbacks.append(lr_monitor)
        
        # Progress bar
        progress_bar = RichProgressBar()
        self.callbacks.append(progress_bar)
        
        # Model summary
        model_summary = RichModelSummary(max_depth=2)
        self.callbacks.append(model_summary)
        
        logger.info(f"Set up {len(self.callbacks)} callbacks")
    
    def setup_loggers(self, experiment_name: Optional[str] = None):
        """Set up experiment loggers."""
        self.logger_instances = []
        
        # Default experiment name
        if experiment_name is None:
            experiment_name = f"stockwise_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # TensorBoard logger
        tb_logger = TensorBoardLogger(
            save_dir=self.log_dir,
            name="tensorboard",
            version=experiment_name
        )
        self.logger_instances.append(tb_logger)
        
        # WandB logger (optional)
        try:
            wandb_logger = WandbLogger(
                project="stockwise-ai",
                name=experiment_name,
                save_dir=self.log_dir
            )
            self.logger_instances.append(wandb_logger)
            logger.info("WandB logger initialized")
        except Exception as e:
            logger.warning(f"Could not initialize WandB logger: {e}")
        
        logger.info(f"Set up {len(self.logger_instances)} loggers")
    
    def train(
        self,
        model_type: str = "LSTM",
        experiment_name: Optional[str] = None,
        **model_kwargs
    ) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            model_type: Type of model to train
            experiment_name: Name for the experiment
            **model_kwargs: Additional model arguments
            
        Returns:
            Training results dictionary
        """
        logger.info(f"Starting training for {model_type} model")
        
        # Validate data module
        if self.data_module is None:
            raise ValueError("Data module not set up. Call setup_data() first.")
        
        # Set up model
        input_size = self.data_module.X_train.shape[-1]  # Last dimension is features
        self.setup_model(model_type, input_size, **model_kwargs)
        
        # Set up callbacks and loggers
        self.setup_callbacks()
        self.setup_loggers(experiment_name)
        
        # Configure trainer
        trainer_config = {
            'max_epochs': self.training_config.get('epochs', 100),
            'callbacks': self.callbacks,
            'logger': self.logger_instances,
            'enable_checkpointing': True,
            'enable_progress_bar': True,
            'enable_model_summary': True,
            'deterministic': False,  # Set to True for reproducibility
            'log_every_n_steps': 10,
        }
        
        # GPU/CPU configuration
        device = self.training_config.get('device', 'auto')
        if device == 'auto':
            if torch.cuda.is_available():
                trainer_config['accelerator'] = 'gpu'
                trainer_config['devices'] = 1
                logger.info("Using GPU for training")
            else:
                trainer_config['accelerator'] = 'cpu'
                logger.info("Using CPU for training")
        elif device == 'gpu' and torch.cuda.is_available():
            trainer_config['accelerator'] = 'gpu'
            trainer_config['devices'] = 1
        else:
            trainer_config['accelerator'] = 'cpu'
        
        # Create trainer
        self.trainer = pl.Trainer(**trainer_config)
        
        # Train model
        start_time = datetime.now()
        self.trainer.fit(self.model, self.data_module)
        end_time = datetime.now()
        
        training_time = (end_time - start_time).total_seconds()
        
        # Get best model path
        best_model_path = self.trainer.checkpoint_callback.best_model_path
        
        # Prepare results
        results = {
            'model_type': model_type,
            'experiment_name': experiment_name,
            'training_time': training_time,
            'best_model_path': best_model_path,
            'best_val_loss': self.trainer.checkpoint_callback.best_model_score.item(),
            'total_epochs': self.trainer.current_epoch + 1,
            'model_parameters': sum(p.numel() for p in self.model.parameters())
        }
        
        logger.info(f"Training completed in {training_time:.2f} seconds")
        logger.info(f"Best validation loss: {results['best_val_loss']:.6f}")
        logger.info(f"Best model saved to: {best_model_path}")
        
        return results
    
    def test(self, checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Test the model.
        
        Args:
            checkpoint_path: Path to model checkpoint
            
        Returns:
            Test results dictionary
        """
        if self.data_module is None or self.data_module.test_dataloader() is None:
            logger.warning("No test data available")
            return {}
        
        if checkpoint_path:
            # Load model from checkpoint
            self.model = self.model.load_from_checkpoint(checkpoint_path)
        
        if self.trainer is None:
            # Create a simple trainer for testing
            self.trainer = pl.Trainer(
                accelerator='gpu' if torch.cuda.is_available() else 'cpu',
                devices=1 if torch.cuda.is_available() else None,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False
            )
        
        # Run test
        test_results = self.trainer.test(self.model, self.data_module)
        
        logger.info("Testing completed")
        return test_results[0] if test_results else {}
    
    def predict(
        self,
        X: np.ndarray,
        checkpoint_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Make predictions with the model.
        
        Args:
            X: Input features
            checkpoint_path: Path to model checkpoint
            
        Returns:
            Predictions array
        """
        if checkpoint_path:
            self.model = self.model.load_from_checkpoint(checkpoint_path)
        
        if self.model is None:
            raise ValueError("No model available for prediction")
        
        # Set model to evaluation mode
        self.model.eval()
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X)
        
        # Create data loader
        dataset = TensorDataset(X_tensor, torch.zeros(len(X_tensor)))  # Dummy targets
        dataloader = DataLoader(dataset, batch_size=self.training_config.get('batch_size', 32))
        
        # Make predictions
        predictions = []
        with torch.no_grad():
            for batch_x, _ in dataloader:
                pred = self.model(batch_x)
                predictions.append(pred.cpu().numpy())
        
        return np.concatenate(predictions, axis=0)
    
    def save_model(self, path: str):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save")
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str, model_type: str = "LSTM", **model_kwargs):
        """Load a saved model."""
        self.setup_model(model_type, **model_kwargs)
        self.model.load_state_dict(torch.load(path))
        self.model.eval()
        logger.info(f"Model loaded from {path}")


if __name__ == "__main__":
    # Example usage
    from src.data.processors import create_ml_dataset
    from src.data.collectors import StockDataCollector
    from src.data.technical_indicators import calculate_all_indicators
    
    # Create sample data
    collector = StockDataCollector()
    data = collector.get_stock_data("AAPL", start_date="2022-01-01")
    data_with_indicators = calculate_all_indicators(data)
    
    # Create ML dataset
    dataset = create_ml_dataset(
        data_with_indicators,
        target_column='Close',
        sequence_length=60
    )
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Set up data
    trainer.setup_data(
        X_train=dataset['X_train'],
        y_train=dataset['y_train'],
        X_val=dataset['X_val'],
        y_val=dataset['y_val'],
        X_test=dataset['X_test'],
        y_test=dataset['y_test']
    )
    
    # Train model
    results = trainer.train(
        model_type="LSTM",
        experiment_name="test_training"
    )
    
    print("Training results:", results) 