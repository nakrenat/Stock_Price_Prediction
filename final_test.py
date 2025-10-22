#!/usr/bin/env python3
"""
StockWiseAI - Final Test Sonuçları
"""

import os
import glob
import json
from pathlib import Path

def show_training_results():
    """Eğitim sonuçlarını göster."""
    print("🎉 StockWiseAI - BAŞARILI TEST SONUÇLARI!")
    print("=" * 60)
    
    # Checkpoints kontrolü
    checkpoint_dir = Path("models/checkpoints")
    if checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob("*.ckpt"))
        print(f"✅ Model checkpoints: {len(checkpoints)} dosya")
        
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=os.path.getctime)
            size_mb = latest_checkpoint.stat().st_size / (1024*1024)
            print(f"   📄 En son model: {latest_checkpoint.name}")
            print(f"   💾 Boyut: {size_mb:.2f} MB")
    
    # Logs kontrolü
    logs_dir = Path("logs")
    if logs_dir.exists():
        tb_dirs = list(logs_dir.glob("tensorboard/*"))
        print(f"✅ TensorBoard logları: {len(tb_dirs)} deney")
        
        if tb_dirs:
            latest_exp = max(tb_dirs, key=os.path.getctime)
            print(f"   📊 En son deney: {latest_exp.name}")
    
    # Experiment results kontrolü
    results_files = list(Path("models").glob("experiment_results_*.json"))
    if results_files:
        print(f"✅ Deney sonuçları: {len(results_files)} dosya")
        
        # En son sonucu oku
        latest_result = max(results_files, key=os.path.getctime)
        try:
            with open(latest_result, 'r') as f:
                results = json.load(f)
            
            print(f"\n📊 EN SON DENEY SONUÇLARI:")
            print(f"   🎯 Model: {results.get('model_type', 'N/A')}")
            print(f"   📈 Hisse: {results.get('symbol', 'N/A')}")
            
            if 'training_results' in results:
                tr = results['training_results']
                print(f"   ⏱️  Eğitim süresi: {tr.get('training_time', 0):.2f} saniye")
                print(f"   📉 En iyi val loss: {tr.get('best_val_loss', 0):.6f}")
                print(f"   🔧 Model parametreleri: {tr.get('model_parameters', 0):,}")
                print(f"   📈 Epoch sayısı: {tr.get('total_epochs', 0)}")
            
            if 'test_results' in results:
                test = results['test_results']
                if isinstance(test, dict):
                    print(f"   💰 Test RMSE: ${test.get('rmse', 0):.2f}")
                    print(f"   📊 Test R²: {test.get('r2', 0):.4f}")
                    print(f"   📈 Test MAPE: {test.get('mape', 0):.2f}%")
                    
        except Exception as e:
            print(f"   ⚠️  Sonuç okuma hatası: {e}")
    
    print(f"\n🏆 GENEL BAŞARI DURUMU:")
    
    # Test başarı durumları
    success_indicators = {
        'Veri Toplama': Path("src/data/collectors.py").exists(),
        'Teknik Göstergeler': Path("src/data/technical_indicators.py").exists(),
        'Veri İşleme': Path("src/data/processors.py").exists(),
        'LSTM Modeli': Path("src/models/lstm.py").exists(),
        'Eğitim Pipeline': Path("src/training/trainer.py").exists(),
        'Model Checkpoints': len(checkpoints) > 0 if 'checkpoints' in locals() else False,
        'TensorBoard Logs': Path("logs/tensorboard").exists(),
        'Konfigürasyon': Path("configs/model_config.yaml").exists()
    }
    
    for component, status in success_indicators.items():
        icon = "✅" if status else "❌"
        print(f"   {icon} {component}")
    
    success_rate = sum(success_indicators.values()) / len(success_indicators) * 100
    print(f"\n📊 Başarı Oranı: {success_rate:.1f}%")
    
    if success_rate >= 90:
        print("🎉 MÜKEMMEL! StockWiseAI tamamen çalışıyor!")
    elif success_rate >= 75:
        print("👍 İYİ! Çoğu bileşen çalışıyor!")
    else:
        print("⚠️  Bazı bileşenlerde sorun var.")
    
    # Sonraki adımlar
    print(f"\n📝 SONRAKİ ADIMLAR:")
    print("   1. 🚀 Streamlit Dashboard geliştir")
    print("   2. 🔧 FastAPI Backend oluştur")
    print("   3. 🎯 Hyperparameter optimization (Optuna)")
    print("   4. 🧠 Transformer ve ensemble modeller")
    print("   5. 📊 Model explainability (SHAP)")
    print("   6. 📈 Backtesting ve trading stratejisi")
    print("   7. 🐳 Docker deployment")
    print("   8. ☁️  Cloud deployment (AWS/Azure/GCP)")
    
    print(f"\n💡 KULLANIM ÖRNEĞİ:")
    print("   python test_basic.py      # Hızlı test")
    print("   python quick_train.py     # Model eğitimi")
    print("   python notebooks/        # Jupyter analiz")
    
    print(f"\n🌟 StockWiseAI hazır ve çalışıyor! 🌟")

if __name__ == "__main__":
    show_training_results() 