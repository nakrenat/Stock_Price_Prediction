"""
Model Service for ML Model Management
"""

import asyncio
from typing import Dict, List, Optional, Any
import numpy as np
from datetime import datetime
import sys
from pathlib import Path

# Proje kök dizinini ekle
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from api.core.config import settings

class ModelService:
    """ML Model management service"""
    
    def __init__(self):
        self.loaded_models: Dict[str, Any] = {}
        self.model_cache: Dict[str, Any] = {}
        self.is_initialized = False
    
    async def initialize(self):
        """Initialize model service"""
        print("🔧 Initializing Model Service...")
        
        # Load default models (mock implementation)
        await self._load_default_models()
        
        self.is_initialized = True
        print("✅ Model Service initialized!")
    
    async def cleanup(self):
        """Cleanup resources"""
        print("🧹 Cleaning up Model Service...")
        self.loaded_models.clear()
        self.model_cache.clear()
        self.is_initialized = False
    
    def is_ready(self) -> bool:
        """Check if service is ready"""
        return self.is_initialized
    
    async def _load_default_models(self):
        """Load default pre-trained models"""
        # Mock model loading
        default_models = [
            {
                "model_id": "lstm_aapl_v1",
                "symbol": "AAPL",
                "model_type": "LSTM",
                "version": "1.0.0",
                "accuracy": 0.85,
                "parameters": 65432
            },
            {
                "model_id": "lstm_googl_v1", 
                "symbol": "GOOGL",
                "model_type": "LSTM",
                "version": "1.0.0",
                "accuracy": 0.82,
                "parameters": 67891
            }
        ]
        
        for model_info in default_models:
            # Mock model object
            mock_model = {
                "info": model_info,
                "loaded_at": datetime.now(),
                "predict": self._mock_predict,
                "is_active": True
            }
            
            self.loaded_models[model_info["model_id"]] = mock_model
        
        print(f"📦 Loaded {len(default_models)} default models")
    
    def _mock_predict(self, data: np.ndarray, days: int = 7) -> np.ndarray:
        """Mock prediction function"""
        # Simple mock prediction
        base_value = 150.0
        predictions = []
        
        for i in range(days):
            # Random walk with slight upward bias
            change = np.random.normal(0.01, 0.02)  # 1% upward bias, 2% volatility
            base_value *= (1 + change)
            predictions.append(base_value)
        
        return np.array(predictions)
    
    async def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get model by ID"""
        return self.loaded_models.get(model_id)
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """List all loaded models"""
        return [model["info"] for model in self.loaded_models.values()]
    
    async def predict(
        self, 
        model_id: str, 
        input_data: np.ndarray, 
        prediction_days: int = 7
    ) -> np.ndarray:
        """Make prediction using specified model"""
        
        if model_id not in self.loaded_models:
            raise ValueError(f"Model {model_id} not found")
        
        model = self.loaded_models[model_id]
        
        # Check cache first
        cache_key = f"{model_id}_{hash(input_data.tobytes())}_{prediction_days}"
        
        if cache_key in self.model_cache:
            print(f"📋 Cache hit for {model_id}")
            return self.model_cache[cache_key]
        
        # Make prediction
        predictions = model["predict"](input_data, prediction_days)
        
        # Cache result
        self.model_cache[cache_key] = predictions
        
        print(f"🔮 Generated predictions for {model_id}: {prediction_days} days")
        
        return predictions
    
    async def load_model(
        self, 
        model_id: str, 
        model_path: str, 
        model_info: Dict[str, Any]
    ) -> bool:
        """Load a new model"""
        try:
            # Mock model loading
            mock_model = {
                "info": model_info,
                "loaded_at": datetime.now(),
                "predict": self._mock_predict,
                "is_active": True,
                "path": model_path
            }
            
            self.loaded_models[model_id] = mock_model
            
            print(f"📥 Loaded model {model_id} from {model_path}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to load model {model_id}: {e}")
            return False
    
    async def unload_model(self, model_id: str) -> bool:
        """Unload a model"""
        if model_id in self.loaded_models:
            del self.loaded_models[model_id]
            
            # Clear related cache entries
            keys_to_remove = [k for k in self.model_cache.keys() if k.startswith(model_id)]
            for key in keys_to_remove:
                del self.model_cache[key]
            
            print(f"📤 Unloaded model {model_id}")
            return True
        
        return False
    
    async def get_model_stats(self) -> Dict[str, Any]:
        """Get model service statistics"""
        return {
            "total_models": len(self.loaded_models),
            "cache_size": len(self.model_cache),
            "is_ready": self.is_ready(),
            "models": [
                {
                    "model_id": model_id,
                    "symbol": model["info"]["symbol"],
                    "type": model["info"]["model_type"],
                    "loaded_at": model["loaded_at"],
                    "is_active": model["is_active"]
                }
                for model_id, model in self.loaded_models.items()
            ]
        }
    
    async def clear_cache(self):
        """Clear prediction cache"""
        cache_size = len(self.model_cache)
        self.model_cache.clear()
        print(f"🗑️ Cleared {cache_size} cache entries")
    
    async def warm_up_models(self, symbols: List[str]):
        """Warm up models for given symbols"""
        print(f"🔥 Warming up models for symbols: {symbols}")
        
        # Mock warm-up predictions
        for symbol in symbols:
            symbol_models = [
                model_id for model_id, model in self.loaded_models.items()
                if model["info"]["symbol"] == symbol.upper()
            ]
            
            for model_id in symbol_models:
                # Mock input data
                mock_input = np.random.randn(60, 10)  # 60 days, 10 features
                
                try:
                    await self.predict(model_id, mock_input, 7)
                    print(f"  ✅ Warmed up {model_id}")
                except Exception as e:
                    print(f"  ❌ Failed to warm up {model_id}: {e}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check for model service"""
        healthy_models = 0
        total_models = len(self.loaded_models)
        
        for model_id, model in self.loaded_models.items():
            try:
                # Test prediction
                mock_input = np.random.randn(10, 5)
                await self.predict(model_id, mock_input, 1)
                healthy_models += 1
            except:
                pass
        
        return {
            "status": "healthy" if healthy_models == total_models else "degraded",
            "total_models": total_models,
            "healthy_models": healthy_models,
            "cache_size": len(self.model_cache),
            "is_initialized": self.is_initialized
        } 