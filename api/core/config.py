"""
FastAPI Configuration Settings
"""

from pydantic_settings import BaseSettings
from typing import List
import os

class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    APP_NAME: str = "StockWiseAI API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api"
    DEBUG: bool = True
    
    # Security
    SECRET_KEY: str = "your-super-secret-key-here-change-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    ALGORITHM: str = "HS256"
    
    # CORS
    BACKEND_CORS_ORIGINS: List[str] = [
        "http://localhost:8501",  # Streamlit
        "http://localhost:3000",  # React
        "http://localhost:8080",  # Vue
    ]
    
    # Database
    DATABASE_URL: str = "sqlite:///./stockwise.db"  # SQLite for simplicity
    POSTGRES_URL: str = "postgresql://user:password@localhost/stockwise"
    
    # Redis Cache
    REDIS_URL: str = "redis://localhost:6379"
    CACHE_TTL: int = 300  # 5 minutes
    
    # External APIs
    ALPHA_VANTAGE_API_KEY: str = os.getenv("ALPHA_VANTAGE_API_KEY", "demo")
    NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "demo")
    
    # ML Models
    MODEL_PATH: str = "./models"
    DEFAULT_MODEL: str = "lstm_v1"
    MAX_PREDICTION_DAYS: int = 30
    
    # Stock Data
    DEFAULT_SYMBOLS: List[str] = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
    MAX_HISTORICAL_DAYS: int = 365 * 5  # 5 years
    
    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = 100
    
    # Background Tasks
    TASK_TIMEOUT: int = 300  # 5 minutes
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global settings instance
settings = Settings() 