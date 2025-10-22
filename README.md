# 🧠 StockWiseAI

## 🔮 Proje Açıklaması
Çoklu veri kaynaklarını kullanarak hisse fiyatlarını tahmin eden, teknik göstergeleri analiz eden, haberleri dikkate alan, LSTM/Transformer tabanlı bir modelle tahmin yapan ve yatırımcıya API/görsel arayüzle bilgi sunan uçtan uca sistem.

## 📦 Proje Yapısı

```
stock_price_pytorch/
├── data/                           # Veri dosyaları
│   ├── raw/                        # Ham veri
│   ├── processed/                  # İşlenmiş veri  
│   └── external/                   # Dış kaynak verileri
├── src/                           # Ana kaynak kod
│   ├── data/                      # Veri toplama ve işleme
│   │   ├── __init__.py
│   │   ├── collectors.py          # Veri toplama (yfinance, news, etc.)
│   │   ├── processors.py          # Veri işleme ve temizleme
│   │   └── technical_indicators.py # Teknik göstergeler
│   ├── models/                    # Model mimarileri
│   │   ├── __init__.py
│   │   ├── lstm.py                # LSTM modeli
│   │   ├── transformer.py         # Transformer modeli
│   │   └── ensemble.py            # Ensemble modeli
│   ├── training/                  # Eğitim pipeline
│   │   ├── __init__.py
│   │   ├── trainer.py             # Model eğitim
│   │   └── utils.py               # Eğitim yardımcıları
│   ├── evaluation/                # Model değerlendirme
│   │   ├── __init__.py
│   │   ├── metrics.py             # Metrikler
│   │   └── visualization.py       # Görselleştirme
│   └── utils/                     # Yardımcı fonksiyonlar
│       ├── __init__.py
│       ├── config.py              # Konfigürasyon
│       └── helpers.py             # Genel yardımcılar
├── api/                           # FastAPI backend
│   ├── __init__.py
│   ├── main.py                    # API ana dosya
│   ├── routers/                   # API rotaları
│   └── schemas/                   # Pydantic şemaları
├── dashboard/                     # Streamlit frontend
│   ├── __init__.py
│   ├── app.py                     # Ana dashboard
│   └── components/                # Dashboard bileşenleri
├── notebooks/                     # Jupyter notebooks
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_data_collection.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_development.ipynb
│   └── 05_evaluation.ipynb
├── tests/                         # Test dosyaları
├── configs/                       # Konfigürasyon dosyaları
│   ├── model_config.yaml
│   └── data_config.yaml
├── requirements.txt               # Python bağımlılıkları
├── Dockerfile                     # Docker container
├── docker-compose.yml             # Multi-container setup
└── README.md                      # Bu dosya
```

## 🚀 Özellikler

### 📊 1. Veri Toplama Katmanı
- **Finansal Zaman Serisi**: yfinance, Alpha Vantage, IEX Cloud
- **Teknik Göstergeler**: RSI, MACD, EMA, Bollinger Bands
- **Haber & Duygu Analizi**: FinBERT, News API
- **Makroekonomik Veriler**: FRED API, IMF datasets

### 🧪 2. Veri Hazırlama & Özellik Mühendisliği  
- Lag'lı geçmiş fiyatlar
- Moving averages ve teknik göstergeler
- NLP ile haber skorları
- Takvim özellikleri
- Boyut indirgeme (PCA/autoencoder)

### 🔮 3. Modelleme Katmanı
- **LSTM**: Basit ve Bi-directional LSTM + Attention
- **Transformer**: TimeSeriesTransformer, Temporal Fusion Transformer
- **Ensemble**: Çoklu model birleştirme
- **Hyperparameter Tuning**: Optuna optimizasyonu

### 📏 4. Model Değerlendirme
- Metrikler: RMSE, MAPE, SMAPE, R²
- Benchmark karşılaştırmaları
- SHAP explainability
- Backtesting simülasyonları

### 🚀 5. Uygulama Katmanı
- **Backend**: FastAPI REST API
- **Frontend**: Streamlit Dashboard
- **Automation**: Günlük veri güncelleme

## 🛠️ Kurulum

### Gereksinimler
- Python 3.8+
- PyTorch 2.0+
- CUDA (opsiyonel, GPU için)

### Hızlı Başlangıç

```bash
# Projeyi klonla
git clone <repo_url>
cd stock_price_pytorch

# Sanal ortam oluştur
python -m venv venv
source venv/bin/activate  # Linux/Mac
# veya
venv\Scripts\activate     # Windows

# Bağımlılıkları yükle
pip install -r requirements.txt

# Konfigürasyonu düzenle
cp configs/model_config.yaml.example configs/model_config.yaml

# Veri toplama ve model eğitimi
python src/data/collectors.py
python src/training/trainer.py

# API başlat
cd api && uvicorn main:app --reload

# Dashboard başlat
cd dashboard && streamlit run app.py
```

## 📊 Kullanım

### Veri Toplama
```python
from src.data.collectors import StockDataCollector

collector = StockDataCollector()
data = collector.get_stock_data("AAPL", start_date="2020-01-01")
```

### Model Eğitimi
```python
from src.training.trainer import ModelTrainer

trainer = ModelTrainer(config_path="configs/model_config.yaml")
model = trainer.train()
```

### API Kullanımı
```bash
# Hisse tahmin et
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"symbol": "AAPL", "days": 7}'
```

## 📈 Performans

Model performansı ve karşılaştırmalı sonuçlar için `notebooks/05_evaluation.ipynb` dosyasına bakınız.

## 🤝 Katkıda Bulunma

1. Fork edin
2. Feature branch oluşturun (`git checkout -b feature/AmazingFeature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add some AmazingFeature'`)
4. Branch'i push edin (`git push origin feature/AmazingFeature`)
5. Pull Request açın

## 📄 Lisans

Bu proje MIT lisansı altında lisanslanmıştır.

## 📞 İletişim

Proje Link: [https://github.com/username/StockWiseAI](https://github.com/username/StockWiseAI)

---

⭐ Projeyi beğendiyseniz yıldız vermeyi unutmayın! 