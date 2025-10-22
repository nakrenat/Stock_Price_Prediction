"""
Pydantic schemas for API requests and responses
"""

from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional, Union
from datetime import datetime, date
from enum import Enum

# Enums
class ModelType(str, Enum):
    LSTM = "LSTM"
    BiLSTM = "BiLSTM"
    LSTMAttention = "LSTMAttention"
    Transformer = "Transformer"
    Ensemble = "Ensemble"

class SignalType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"

class PredictionStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

# Base schemas
class BaseResponse(BaseModel):
    """Base response model"""
    success: bool = True
    message: str = "Success"
    timestamp: datetime = Field(default_factory=datetime.now)

class ErrorResponse(BaseModel):
    """Error response model"""
    success: bool = False
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)

# Stock Data Schemas
class StockDataRequest(BaseModel):
    """Request for stock data"""
    symbol: str = Field(..., min_length=1, max_length=10, description="Stock symbol (e.g., AAPL)")
    start_date: Optional[date] = Field(None, description="Start date for historical data")
    end_date: Optional[date] = Field(None, description="End date for historical data")
    include_indicators: bool = Field(True, description="Include technical indicators")
    
    @validator('symbol')
    def symbol_must_be_uppercase(cls, v):
        return v.upper()

class StockPrice(BaseModel):
    """Stock price data point"""
    date: date
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: int = Field(..., ge=0)

class TechnicalIndicators(BaseModel):
    """Technical indicators for a data point"""
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_lower: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None

class StockDataPoint(BaseModel):
    """Complete stock data point with indicators"""
    price: StockPrice
    indicators: Optional[TechnicalIndicators] = None

class StockDataResponse(BaseResponse):
    """Response for stock data"""
    symbol: str
    data_points: List[StockDataPoint]
    total_points: int
    date_range: Dict[str, date]

# Prediction Schemas
class PredictionRequest(BaseModel):
    """Request for stock price prediction"""
    symbol: str = Field(..., min_length=1, max_length=10)
    model_type: ModelType = ModelType.LSTM
    prediction_days: int = Field(1, ge=1, le=30, description="Number of days to predict")
    include_confidence: bool = Field(True, description="Include confidence intervals")
    
    @validator('symbol')
    def symbol_must_be_uppercase(cls, v):
        return v.upper()

class PredictionPoint(BaseModel):
    """Single prediction point"""
    date: date
    predicted_price: float = Field(..., gt=0)
    confidence_upper: Optional[float] = None
    confidence_lower: Optional[float] = None
    confidence_score: Optional[float] = Field(None, ge=0, le=1)

class PredictionResponse(BaseResponse):
    """Response for predictions"""
    symbol: str
    model_type: ModelType
    predictions: List[PredictionPoint]
    metadata: Dict[str, Any] = Field(default_factory=dict)

# Model Training Schemas
class TrainingRequest(BaseModel):
    """Request for model training"""
    symbol: str = Field(..., min_length=1, max_length=10)
    model_type: ModelType = ModelType.LSTM
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    training_config: Dict[str, Any] = Field(default_factory=dict)
    
    @validator('symbol')
    def symbol_must_be_uppercase(cls, v):
        return v.upper()

class TrainingStatus(BaseModel):
    """Training job status"""
    job_id: str
    symbol: str
    model_type: ModelType
    status: PredictionStatus
    progress: float = Field(0.0, ge=0, le=1)
    current_epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    current_loss: Optional[float] = None
    best_loss: Optional[float] = None
    started_at: datetime
    estimated_completion: Optional[datetime] = None

class TrainingResponse(BaseResponse):
    """Response for training request"""
    job_id: str
    status: TrainingStatus

class ModelInfo(BaseModel):
    """Model information"""
    model_id: str
    model_type: ModelType
    symbol: str
    version: str
    created_at: datetime
    parameters: int
    performance_metrics: Dict[str, float]
    is_active: bool

# Backtesting Schemas
class BacktestStrategy(str, Enum):
    RSI_MACD = "rsi_macd"
    MOVING_AVERAGE = "moving_average"
    BOLLINGER_BANDS = "bollinger_bands"
    AI_HYBRID = "ai_hybrid"

class BacktestRequest(BaseModel):
    """Request for backtesting"""
    symbol: str = Field(..., min_length=1, max_length=10)
    strategy: BacktestStrategy
    start_date: date
    end_date: date
    initial_capital: float = Field(10000.0, gt=0)
    strategy_params: Dict[str, Any] = Field(default_factory=dict)
    
    @validator('symbol')
    def symbol_must_be_uppercase(cls, v):
        return v.upper()

class TradeAction(BaseModel):
    """Individual trade action"""
    date: date
    action: SignalType
    price: float = Field(..., gt=0)
    quantity: int = Field(..., ge=0)
    value: float = Field(..., ge=0)
    portfolio_value: float = Field(..., ge=0)

class BacktestResults(BaseModel):
    """Backtesting results"""
    total_return: float
    annual_return: float
    sharpe_ratio: float
    max_drawdown: float
    volatility: float
    total_trades: int
    win_rate: float
    profit_factor: float

class BacktestResponse(BaseResponse):
    """Response for backtesting"""
    symbol: str
    strategy: BacktestStrategy
    period: Dict[str, date]
    results: BacktestResults
    trades: List[TradeAction]
    portfolio_values: List[Dict[str, Union[date, float]]]

# Authentication Schemas
class UserCreate(BaseModel):
    """User creation schema"""
    username: str = Field(..., min_length=3, max_length=50)
    email: str = Field(..., regex=r'^[\w\.-]+@[\w\.-]+\.\w+$')
    password: str = Field(..., min_length=8)

class UserLogin(BaseModel):
    """User login schema"""
    username: str
    password: str

class Token(BaseModel):
    """JWT token response"""
    access_token: str
    token_type: str = "bearer"
    expires_in: int

class User(BaseModel):
    """User information"""
    id: int
    username: str
    email: str
    is_active: bool
    created_at: datetime

# Signal Schemas
class TradingSignal(BaseModel):
    """Trading signal"""
    symbol: str
    signal: SignalType
    strength: float = Field(..., ge=0, le=1)
    price: float = Field(..., gt=0)
    indicators: Dict[str, float]
    generated_at: datetime
    confidence: float = Field(..., ge=0, le=1)

class SignalResponse(BaseResponse):
    """Response for trading signals"""
    signals: List[TradingSignal]

# Utility Schemas
class HealthCheck(BaseModel):
    """Health check response"""
    status: str
    timestamp: datetime
    services: Dict[str, str]
    version: str

class PaginatedResponse(BaseModel):
    """Paginated response wrapper"""
    items: List[Any]
    total: int
    page: int
    size: int
    pages: int 