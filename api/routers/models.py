"""
ML Models API Endpoints
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List, Dict, Any
from datetime import datetime
import uuid

from api.schemas import (
    TrainingRequest, TrainingResponse, TrainingStatus, ModelInfo,
    ModelType, PredictionStatus, BaseResponse
)

router = APIRouter()

# Mock model storage (production'da database kullanılacak)
active_models: Dict[str, ModelInfo] = {}
training_jobs: Dict[str, TrainingStatus] = {}

@router.get("/", response_model=List[ModelInfo])
async def list_models():
    """Get list of all available models"""
    return list(active_models.values())

@router.get("/{model_id}", response_model=ModelInfo)
async def get_model(model_id: str):
    """Get specific model information"""
    if model_id not in active_models:
        raise HTTPException(status_code=404, detail="Model not found")
    
    return active_models[model_id]

@router.post("/train", response_model=TrainingResponse)
async def train_model(request: TrainingRequest, background_tasks: BackgroundTasks):
    """Start training a new model"""
    
    # Yeni training job oluştur
    job_id = str(uuid.uuid4())
    
    training_status = TrainingStatus(
        job_id=job_id,
        symbol=request.symbol,
        model_type=request.model_type,
        status=PredictionStatus.PENDING,
        progress=0.0,
        started_at=datetime.now()
    )
    
    training_jobs[job_id] = training_status
    
    # Background task olarak eğitimi başlat
    background_tasks.add_task(simulate_training, job_id, request)
    
    return TrainingResponse(
        job_id=job_id,
        status=training_status,
        message="Training job started successfully"
    )

@router.get("/training/{job_id}", response_model=TrainingStatus)
async def get_training_status(job_id: str):
    """Get training job status"""
    if job_id not in training_jobs:
        raise HTTPException(status_code=404, detail="Training job not found")
    
    return training_jobs[job_id]

@router.get("/training", response_model=List[TrainingStatus])
async def list_training_jobs():
    """Get list of all training jobs"""
    return list(training_jobs.values())

@router.delete("/{model_id}")
async def delete_model(model_id: str):
    """Delete a model"""
    if model_id not in active_models:
        raise HTTPException(status_code=404, detail="Model not found")
    
    del active_models[model_id]
    
    return BaseResponse(message=f"Model {model_id} deleted successfully")

@router.post("/{model_id}/activate")
async def activate_model(model_id: str):
    """Activate a model for predictions"""
    if model_id not in active_models:
        raise HTTPException(status_code=404, detail="Model not found")
    
    # Diğer modelleri deaktive et
    for model in active_models.values():
        if model.symbol == active_models[model_id].symbol:
            model.is_active = False
    
    # Bu modeli aktive et
    active_models[model_id].is_active = True
    
    return BaseResponse(message=f"Model {model_id} activated successfully")

async def simulate_training(job_id: str, request: TrainingRequest):
    """Background task to simulate model training"""
    import asyncio
    import random
    
    try:
        # Training simulation
        total_epochs = 20
        
        for epoch in range(total_epochs):
            await asyncio.sleep(2)  # Simulate training time
            
            progress = (epoch + 1) / total_epochs
            current_loss = 0.1 * (1 - progress) + random.uniform(0.01, 0.05)
            
            # Update training status
            training_jobs[job_id].status = PredictionStatus.PROCESSING
            training_jobs[job_id].progress = progress
            training_jobs[job_id].current_epoch = epoch + 1
            training_jobs[job_id].total_epochs = total_epochs
            training_jobs[job_id].current_loss = current_loss
            
            if training_jobs[job_id].best_loss is None or current_loss < training_jobs[job_id].best_loss:
                training_jobs[job_id].best_loss = current_loss
        
        # Training completed - create model
        model_id = str(uuid.uuid4())
        
        model_info = ModelInfo(
            model_id=model_id,
            model_type=request.model_type,
            symbol=request.symbol,
            version="1.0.0",
            created_at=datetime.now(),
            parameters=random.randint(50000, 200000),
            performance_metrics={
                "val_loss": training_jobs[job_id].best_loss,
                "val_mae": random.uniform(0.02, 0.08),
                "val_rmse": random.uniform(0.03, 0.12),
                "accuracy": random.uniform(0.75, 0.95)
            },
            is_active=True
        )
        
        active_models[model_id] = model_info
        
        # Update final status
        training_jobs[job_id].status = PredictionStatus.COMPLETED
        training_jobs[job_id].progress = 1.0
        
    except Exception as e:
        # Training failed
        training_jobs[job_id].status = PredictionStatus.FAILED
        print(f"Training failed for job {job_id}: {e}")

@router.get("/performance/{symbol}")
async def get_model_performance(symbol: str):
    """Get performance comparison for all models of a symbol"""
    
    symbol_models = [model for model in active_models.values() if model.symbol == symbol.upper()]
    
    if not symbol_models:
        raise HTTPException(status_code=404, detail=f"No models found for symbol {symbol}")
    
    performance_data = []
    for model in symbol_models:
        performance_data.append({
            "model_id": model.model_id,
            "model_type": model.model_type.value,
            "metrics": model.performance_metrics,
            "is_active": model.is_active,
            "created_at": model.created_at
        })
    
    return {
        "symbol": symbol.upper(),
        "models": performance_data,
        "best_model": max(symbol_models, key=lambda x: x.performance_metrics.get("accuracy", 0)).model_id
    } 