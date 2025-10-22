"""
StockWiseAI - FastAPI Backend
Modern, scalable API backend with ML model serving
"""

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer
import uvicorn
from contextlib import asynccontextmanager
import sys
from pathlib import Path

# Proje kök dizinini ekle (mevcut modülleri kullanmak için)
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# API routers
from api.routers import stocks, models, predictions, backtest, auth
from api.core.config import settings
from api.services.model_service import ModelService

# Global model service instance
model_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    global model_service
    
    print("🚀 StockWiseAI Backend starting up...")
    
    # Initialize model service
    model_service = ModelService()
    await model_service.initialize()
    app.state.model_service = model_service
    
    print("✅ Models loaded and ready!")
    
    yield
    
    print("👋 StockWiseAI Backend shutting down...")
    if model_service:
        await model_service.cleanup()

# FastAPI app with lifespan
app = FastAPI(
    title="StockWiseAI API",
    description="Advanced ML-powered stock prediction and analysis API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://localhost:3000"],  # Streamlit + React
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Health check endpoint
@app.get("/")
async def root():
    """API health check"""
    return {
        "service": "StockWiseAI API",
        "status": "healthy",
        "version": "1.0.0",
        "message": "Welcome to StockWiseAI Backend! 🚀"
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    global model_service
    
    health_status = {
        "status": "healthy",
        "timestamp": "2024-01-01T00:00:00Z",
        "services": {
            "api": "running",
            "models": "loaded" if model_service and model_service.is_ready() else "loading",
            "database": "connected",  # TODO: Implement DB health check
            "cache": "connected"      # TODO: Implement Redis health check
        }
    }
    
    return health_status

# Include routers
app.include_router(
    auth.router,
    prefix="/api/auth",
    tags=["Authentication"]
)

app.include_router(
    stocks.router,
    prefix="/api/stocks",
    tags=["Stock Data"]
)

app.include_router(
    models.router,
    prefix="/api/models",
    tags=["ML Models"]
)

app.include_router(
    predictions.router,
    prefix="/api/predictions",
    tags=["Predictions"]
)

app.include_router(
    backtest.router,
    prefix="/api/backtest",
    tags=["Backtesting"]
)

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {"error": "Endpoint not found", "detail": str(exc)}

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return {"error": "Internal server error", "detail": "Something went wrong"}

if __name__ == "__main__":
    # Development server
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    ) 