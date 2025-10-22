"""
Configuration management utilities for StockWiseAI.
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Data configuration parameters."""
    sources: Dict[str, str]
    symbols: list
    start_date: str
    end_date: Optional[str]
    technical_indicators: list
    sequence_length: int
    prediction_horizon: int
    train_split: float
    validation_split: float
    test_split: float


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    types: list
    lstm: Dict[str, Any]
    bilstm: Dict[str, Any]
    transformer: Dict[str, Any]
    ensemble: Dict[str, Any]


@dataclass
class TrainingConfig:
    """Training configuration parameters."""
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    loss_function: str
    optimizer: str
    scheduler: Dict[str, Any]
    early_stopping: Dict[str, Any]
    device: str


class ConfigManager:
    """Manages configuration loading and validation."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        if config_path is None:
            config_path = self._get_default_config_path()
        
        self.config_path = Path(config_path)
        self._config: Optional[Dict[str, Any]] = None
        
    def _get_default_config_path(self) -> str:
        """Get default configuration file path."""
        # Try to find config file in project root
        project_root = self._find_project_root()
        config_path = project_root / "configs" / "model_config.yaml"
        
        if not config_path.exists():
            logger.warning(f"Config file not found at {config_path}")
            # Create default config path
            config_path.parent.mkdir(parents=True, exist_ok=True)
            
        return str(config_path)
    
    def _find_project_root(self) -> Path:
        """Find project root directory."""
        current_path = Path(__file__).resolve()
        
        # Look for project indicators
        indicators = [
            "requirements.txt",
            "setup.py",
            "pyproject.toml",
            ".git",
            "README.md"
        ]
        
        for parent in current_path.parents:
            if any((parent / indicator).exists() for indicator in indicators):
                return parent
                
        # Fallback to current directory
        return Path.cwd()
    
    def load_config(self) -> Dict[str, Any]:
        """
        Load configuration from file.
        
        Returns:
            Configuration dictionary
        """
        if self._config is not None:
            return self._config
            
        try:
            with open(self.config_path, 'r', encoding='utf-8') as file:
                self._config = yaml.safe_load(file)
                logger.info(f"Configuration loaded from {self.config_path}")
                
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {self.config_path}")
            self._config = self._get_default_config()
            
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}")
            self._config = self._get_default_config()
            
        return self._config
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            "data": {
                "sources": {
                    "primary": "yfinance",
                    "backup": "alpha_vantage"
                },
                "symbols": ["AAPL", "GOOGL", "MSFT"],
                "start_date": "2020-01-01",
                "end_date": None,
                "technical_indicators": ["RSI", "MACD", "EMA"],
                "sequence_length": 60,
                "prediction_horizon": 1,
                "train_split": 0.8,
                "validation_split": 0.1,
                "test_split": 0.1
            },
            "model": {
                "types": ["LSTM"],
                "lstm": {
                    "input_size": 1,
                    "hidden_size": 128,
                    "num_layers": 2,
                    "dropout": 0.2,
                    "bidirectional": False
                }
            },
            "training": {
                "batch_size": 32,
                "epochs": 100,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "loss_function": "MSELoss",
                "optimizer": "Adam",
                "device": "auto"
            }
        }
    
    def get_data_config(self) -> DataConfig:
        """Get data configuration."""
        config = self.load_config()
        data_config = config.get("data", {})
        
        return DataConfig(
            sources=data_config.get("sources", {}),
            symbols=data_config.get("symbols", []),
            start_date=data_config.get("start_date", "2020-01-01"),
            end_date=data_config.get("end_date"),
            technical_indicators=data_config.get("technical_indicators", []),
            sequence_length=data_config.get("sequence_length", 60),
            prediction_horizon=data_config.get("prediction_horizon", 1),
            train_split=data_config.get("train_split", 0.8),
            validation_split=data_config.get("validation_split", 0.1),
            test_split=data_config.get("test_split", 0.1)
        )
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration."""
        config = self.load_config()
        model_config = config.get("model", {})
        
        return ModelConfig(
            types=model_config.get("types", ["LSTM"]),
            lstm=model_config.get("lstm", {}),
            bilstm=model_config.get("bilstm", {}),
            transformer=model_config.get("transformer", {}),
            ensemble=model_config.get("ensemble", {})
        )
    
    def get_training_config(self) -> TrainingConfig:
        """Get training configuration."""
        config = self.load_config()
        training_config = config.get("training", {})
        
        return TrainingConfig(
            batch_size=training_config.get("batch_size", 32),
            epochs=training_config.get("epochs", 100),
            learning_rate=training_config.get("learning_rate", 0.001),
            weight_decay=training_config.get("weight_decay", 0.0001),
            loss_function=training_config.get("loss_function", "MSELoss"),
            optimizer=training_config.get("optimizer", "Adam"),
            scheduler=training_config.get("scheduler", {}),
            early_stopping=training_config.get("early_stopping", {}),
            device=training_config.get("device", "auto")
        )
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        config = self.load_config()
        
        # Support dot notation for nested keys
        keys = key.split('.')
        value = config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def update_config(self, updates: Dict[str, Any]) -> None:
        """
        Update configuration with new values.
        
        Args:
            updates: Dictionary of updates to apply
        """
        config = self.load_config()
        config.update(updates)
        self._config = config
        
        # Optionally save to file
        self.save_config()
    
    def save_config(self) -> None:
        """Save current configuration to file."""
        if self._config is None:
            logger.warning("No configuration to save")
            return
            
        try:
            # Ensure directory exists
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.config_path, 'w', encoding='utf-8') as file:
                yaml.dump(self._config, file, default_flow_style=False, indent=2)
                logger.info(f"Configuration saved to {self.config_path}")
                
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")


# Global configuration manager instance
config_manager = ConfigManager()


def get_config() -> ConfigManager:
    """Get global configuration manager instance."""
    return config_manager


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    if config_path:
        manager = ConfigManager(config_path)
    else:
        manager = get_config()
        
    return manager.load_config()


# Environment variable support
def get_env_config() -> Dict[str, Any]:
    """Get configuration from environment variables."""
    env_config = {}
    
    # Map environment variables to config keys
    env_mappings = {
        "STOCKWISE_API_KEY": "api.key",
        "STOCKWISE_DATABASE_URL": "database.url",
        "STOCKWISE_REDIS_URL": "redis.url",
        "STOCKWISE_LOG_LEVEL": "logging.level",
        "STOCKWISE_MODEL_TYPE": "model.default_type"
    }
    
    for env_var, config_key in env_mappings.items():
        value = os.getenv(env_var)
        if value:
            # Set nested config value
            keys = config_key.split('.')
            current = env_config
            for key in keys[:-1]:
                current = current.setdefault(key, {})
            current[keys[-1]] = value
            
    return env_config 