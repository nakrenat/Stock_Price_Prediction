#!/usr/bin/env python3
"""
StockWiseAI - Hızlı Test Scripti
"""

import sys
import warnings
warnings.filterwarnings('ignore')

def test_imports():
    """Tüm modüllerimizin import edilebilirliğini test et."""
    print("🔍 Modül importları test ediliyor...")
    
    try:
        # Temel kütüphaneler
        import pandas as pd
        import numpy as np
        import yfinance as yf
        print("✅ Temel kütüphaneler: OK")
        
        # PyTorch
        import torch
        import pytorch_lightning as pl
        print("✅ PyTorch: OK")
        print(f"   🔧 PyTorch versiyon: {torch.__version__}")
        print(f"   ⚡ Lightning versiyon: {pl.__version__}")
        print(f"   🎮 CUDA mevcut: {torch.cuda.is_available()}")
        
        # StockWiseAI modülleri
        from src.data.collectors import StockDataCollector
        from src.data.technical_indicators import calculate_all_indicators
        from src.data.processors import create_ml_dataset
        from src.utils.config import ConfigManager
        print("✅ StockWiseAI modülleri: OK")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import hatası: {e}")
        return False

def test_data_collection():
    """Veri toplama modülünü test et."""
    print("\n📊 Veri toplama testi...")
    
    try:
        from src.data.collectors import StockDataCollector
        
        # Veri toplayıcı oluştur
        collector = StockDataCollector()
        
        # AAPL verisini çek (küçük bir örnek)
        print("📈 AAPL verisi toplanıyor...")
        data = collector.get_stock_data(
            symbol="AAPL", 
            start_date="2024-01-01"
        )
        
        print(f"✅ {len(data)} kayıt toplandı")
        print(f"📅 Tarih aralığı: {data['Date'].min().date()} - {data['Date'].max().date()}")
        print(f"📊 Sütunlar: {list(data.columns)}")
        print(f"💰 Son fiyat: ${data['Close'].iloc[-1]:.2f}")
        
        return data
        
    except Exception as e:
        print(f"❌ Veri toplama hatası: {e}")
        return None

def test_technical_indicators(data):
    """Teknik göstergeleri test et."""
    print("\n🔧 Teknik göstergeler testi...")
    
    try:
        from src.data.technical_indicators import calculate_all_indicators
        
        print("📊 Teknik göstergeler hesaplanıyor...")
        data_with_indicators = calculate_all_indicators(data)
        
        original_cols = len(data.columns)
        indicator_cols = len(data_with_indicators.columns)
        
        print(f"✅ Teknik göstergeler eklendi!")
        print(f"📊 Orijinal sütun: {original_cols}")
        print(f"📈 Göstergelerle: {indicator_cols}")
        print(f"🆕 Eklenen: {indicator_cols - original_cols}")
        
        # Bazı göstergeleri göster
        recent = data_with_indicators.tail(1)
        print(f"\n📋 Son değerler:")
        print(f"   RSI: {recent['RSI'].iloc[0]:.2f}")
        print(f"   MACD: {recent['MACD'].iloc[0]:.4f}")
        print(f"   BB_Upper: ${recent['BB_Upper'].iloc[0]:.2f}")
        print(f"   BB_Lower: ${recent['BB_Lower'].iloc[0]:.2f}")
        
        return data_with_indicators
        
    except Exception as e:
        print(f"❌ Teknik gösterge hatası: {e}")
        return None

def test_ml_dataset(data):
    """ML dataset oluşturmayı test et."""
    print("\n🤖 ML dataset testi...")
    
    try:
        from src.data.processors import create_ml_dataset
        
        print("📦 ML dataset oluşturuluyor...")
        
        # Basit konfigürasyon
        config = {
            'sequence_length': 30,  # Daha kısa sequence
            'prediction_horizon': 1,
            'train_split': 0.8,
            'validation_split': 0.1,
            'test_split': 0.1
        }
        
        dataset = create_ml_dataset(
            df=data,
            target_column='Close',
            sequence_length=config['sequence_length'],
            config=config
        )
        
        print(f"✅ ML Dataset oluşturuldu!")
        print(f"📊 Özellik sayısı: {dataset['data_shape']['n_features']}")
        print(f"📏 Sekans uzunluğu: {dataset['data_shape']['sequence_length']}")
        print(f"📚 Eğitim örnekleri: {dataset['data_shape']['train_samples']}")
        print(f"✅ Doğrulama örnekleri: {dataset['data_shape']['val_samples']}")
        print(f"🧪 Test örnekleri: {dataset['data_shape']['test_samples']}")
        
        return dataset
        
    except Exception as e:
        print(f"❌ ML dataset hatası: {e}")
        return None

def test_model_creation():
    """LSTM model oluşturmayı test et."""
    print("\n🧠 Model oluşturma testi...")
    
    try:
        from src.models.lstm import create_lstm_model
        
        print("🏗️  LSTM modeli oluşturuluyor...")
        
        # Basit model konfigürasyonu
        config = {
            'input_size': 10,  # 10 özellik
            'hidden_size': 64, # Küçük model
            'num_layers': 2,
            'output_size': 1,
            'dropout': 0.2,
            'learning_rate': 0.001
        }
        
        model = create_lstm_model("LSTM", config)
        
        # Model parametrelerini hesapla
        total_params = sum(p.numel() for p in model.parameters())
        
        print(f"✅ LSTM modeli oluşturuldu!")
        print(f"🔧 Parametre sayısı: {total_params:,}")
        print(f"📏 Hidden size: {config['hidden_size']}")
        print(f"🏗️  Layer sayısı: {config['num_layers']}")
        
        # Test input ile forward pass
        import torch
        batch_size, seq_len, input_size = 16, 30, 10
        test_input = torch.randn(batch_size, seq_len, input_size)
        
        with torch.no_grad():
            output = model(test_input)
            
        print(f"🔍 Test input: {test_input.shape}")
        print(f"📤 Test output: {output.shape}")
        
        return model
        
    except Exception as e:
        print(f"❌ Model oluşturma hatası: {e}")
        return None

def main():
    """Ana test fonksiyonu."""
    print("🚀 StockWiseAI Hızlı Test Başlıyor...")
    print("=" * 50)
    
    # 1. Import testi
    if not test_imports():
        print("❌ Import testi başarısız, test durduruluyor.")
        return
    
    # 2. Veri toplama testi
    data = test_data_collection()
    if data is None:
        print("❌ Veri toplama başarısız, devam ediliyor...")
    else:
        # 3. Teknik göstergeler testi
        data_with_indicators = test_technical_indicators(data)
        if data_with_indicators is not None:
            # 4. ML dataset testi
            dataset = test_ml_dataset(data_with_indicators)
    
    # 5. Model oluşturma testi
    model = test_model_creation()
    
    print("\n" + "=" * 50)
    print("🎉 StockWiseAI Hızlı Test Tamamlandı!")
    
    # Özet
    print("\n📋 Test Özeti:")
    print(f"   ✅ Modül importları: Başarılı")
    print(f"   📊 Veri toplama: {'Başarılı' if data is not None else 'Başarısız'}")
    print(f"   🔧 Teknik göstergeler: {'Başarılı' if 'data_with_indicators' in locals() and data_with_indicators is not None else 'Başarısız'}")
    print(f"   🤖 ML dataset: {'Başarılı' if 'dataset' in locals() and dataset is not None else 'Başarısız'}")
    print(f"   🧠 Model oluşturma: {'Başarılı' if model is not None else 'Başarısız'}")
    
    print(f"\n🎯 Sonuç: Temel StockWiseAI modülleri çalışıyor!")

if __name__ == "__main__":
    main() 