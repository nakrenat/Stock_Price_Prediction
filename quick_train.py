#!/usr/bin/env python3
"""
StockWiseAI - Hızlı Model Eğitimi Testi
"""

import warnings
warnings.filterwarnings('ignore')

def quick_training_test():
    """Hızlı model eğitimi testi."""
    print("🏋️‍♂️ StockWiseAI Hızlı Model Eğitimi Testi")
    print("=" * 50)
    
    # Import modüller
    from src.data.collectors import StockDataCollector
    from src.data.technical_indicators import calculate_all_indicators
    from src.data.processors import create_ml_dataset
    from src.training.trainer import ModelTrainer
    from datetime import datetime
    
    # 1. Veri topla
    print("📊 Veri toplama...")
    collector = StockDataCollector()
    data = collector.get_stock_data("AAPL", start_date="2023-01-01")
    print(f"✅ {len(data)} kayıt toplandı")
    
    # 2. Teknik göstergeler
    print("\n🔧 Teknik göstergeler...")
    data_with_indicators = calculate_all_indicators(data)
    print(f"✅ {len(data_with_indicators.columns)} sütun hazır")
    
    # 3. ML dataset
    print("\n🤖 ML dataset hazırlama...")
    config = {
        'sequence_length': 20,  # Kısa sequence
        'prediction_horizon': 1,
        'train_split': 0.8,
        'validation_split': 0.15,
        'test_split': 0.05
    }
    
    dataset = create_ml_dataset(
        df=data_with_indicators,
        target_column='Close',
        sequence_length=config['sequence_length'],
        config=config
    )
    print(f"✅ Dataset hazır: {dataset['data_shape']['train_samples']} train samples")
    
    # 4. Model eğitimi (çok kısa)
    print("\n🏋️‍♂️ Model eğitimi...")
    
    # Trainer'ı hazırla
    trainer = ModelTrainer()
    trainer.setup_data(
        X_train=dataset['X_train'],
        y_train=dataset['y_train'],
        X_val=dataset['X_val'],
        y_val=dataset['y_val'],
        X_test=dataset['X_test'],
        y_test=dataset['y_test']
    )
    
    # Training config (hızlı test için)
    trainer.training_config = {
        'batch_size': 16,
        'epochs': 3,  # Sadece 3 epoch
        'learning_rate': 0.001,
        'device': 'cpu',  # CPU'da hızlı
        'early_stopping': {'patience': 0}  # Early stopping devre dışı
    }
    
    # Model eğit
    experiment_name = f"quick_test_{datetime.now().strftime('%H%M%S')}"
    
    results = trainer.train(
        model_type="LSTM",
        experiment_name=experiment_name,
        hidden_size=32,  # Küçük model
        num_layers=1,    # Tek layer
        dropout=0.1
    )
    
    print(f"✅ Eğitim tamamlandı!")
    print(f"⏱️  Süre: {results['training_time']:.2f} saniye")
    print(f"📊 En iyi val loss: {results['best_val_loss']:.6f}")
    print(f"🏗️  Model parametreleri: {results['model_parameters']:,}")
    
    # 5. Test
    print("\n🧪 Model testi...")
    test_results = trainer.test()
    
    print(f"📈 Test sonuçları:")
    for metric, value in test_results.items():
        if isinstance(value, (int, float)):
            print(f"   {metric}: {value:.6f}")
    
    # 6. Hızlı tahmin
    print("\n🔮 Tahmin testi...")
    predictions = trainer.predict(dataset['X_test'][:5])  # İlk 5 örnek
    
    # Ölçekleri geri çevir
    pred_original = dataset['target_scaler'].inverse_transform(predictions.reshape(-1, 1))
    actual_original = dataset['target_scaler'].inverse_transform(dataset['y_test'][:5].reshape(-1, 1))
    
    print(f"📊 Örnek tahminler:")
    for i in range(min(3, len(predictions))):
        print(f"   Gerçek: ${actual_original[i][0]:.2f} | Tahmin: ${pred_original[i][0]:.2f}")
    
    print("\n🎉 Hızlı eğitim testi başarılı!")
    return results

if __name__ == "__main__":
    try:
        results = quick_training_test()
        print(f"\n✅ Test başarıyla tamamlandı!")
    except Exception as e:
        print(f"\n❌ Test hatası: {e}")
        import traceback
        traceback.print_exc() 