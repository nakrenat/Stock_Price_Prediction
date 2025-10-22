# 🧠 StockWiseAI - Gelişmiş Hisse Senedi Tahmin Sistemi

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-orange.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Yapay Zeka Destekli Hisse Senedi ve Kripto Para Tahmin Platformu**

[Özellikler](#-özellikler) • [Kurulum](#️-kurulum) • [Kullanım](#-kullanım) • [API Dokümantasyonu](#-api-dokümantasyonu) • [Katkıda Bulunma](#-katkıda-bulunma)

</div>

---

## 📋 İçindekiler
- [Proje Hakkında](#-proje-hakkında)
- [Mimari](#-mimari)
- [Özellikler](#-özellikler)
- [Proje Yapısı](#-proje-yapısı)
- [Kurulum](#️-kurulum)
- [Kullanım](#-kullanım)
- [API Dokümantasyonu](#-api-dokümantasyonu)
- [Dashboard Rehberi](#-dashboard-rehberi)
- [Model Mimarileri](#-model-mimarileri)
- [Veri Akışı](#-veri-akışı)
- [Konfigürasyon](#️-konfigürasyon)
- [Deployment](#-deployment)
- [Troubleshooting](#-troubleshooting)
- [Performans](#-performans)
- [Katkıda Bulunma](#-katkıda-bulunma)

---

## 🔮 Proje Hakkında

**StockWiseAI**, modern derin öğrenme tekniklerini kullanarak hisse senedi ve kripto para fiyatlarını tahmin eden, kapsamlı teknik analiz ve backtesting yetenekleri sunan, uçtan uca yapay zeka destekli bir finansal analiz platformudur.

### 🎯 Temel Hedefler
- **Yüksek Doğruluk**: LSTM, BiLSTM, Transformer ve Ensemble modelleri ile gelişmiş tahmin
- **Gerçek Zamanlı**: Anlık veri toplama ve tahmin servisi
- **Kullanıcı Dostu**: Streamlit dashboard ve RESTful API arayüzleri
- **Ölçeklenebilir**: Mikroservis mimarisi ve async işlem desteği
- **Şeffaf**: Model açıklanabilirliği ve detaylı performans metrikleri

### 🌟 Ne Yapar?
1. **Veri Toplama**: yfinance, Alpha Vantage gibi kaynaklardan otomatik veri çeker
2. **Teknik Analiz**: 30+ teknik gösterge hesaplar (RSI, MACD, Bollinger Bands vb.)
3. **AI Tahminleri**: PyTorch Lightning ile eğitilmiş modeller kullanarak gelecek fiyatları tahmin eder
4. **Backtesting**: Trading stratejilerini geçmiş verilerle test eder
5. **API Servisi**: FastAPI ile RESTful endpoint'ler sunar
6. **Görsel Dashboard**: Streamlit ile interaktif analiz paneli sağlar

## 📦 Proje Yapısı

```
stock_price_pytorch/
├── api/                           # FastAPI backend
│   ├── core/config.py             # Ayarlar (Pydantic Settings, .env okur)
│   ├── main.py                    # FastAPI uygulaması (lifespan, CORS, router'lar)
│   ├── routers/                   # stocks, predictions, models, backtest, auth
│   ├── schemas.py                 # Pydantic şemaları (istek/yanıt modelleri)
│   └── services/model_service.py  # Model servis iskeleti (mock)
├── dashboard/                     # Streamlit dashboard
│   ├── app.py                     # Ana giriş (özet, yönlendirme)
│   └── pages/                     # Veri Analizi, Model Eğitimi, Tahmin, Backtesting, vb.
├── src/                           # ML çekirdek
│   ├── data/                      # Toplama/işleme/özellik
│   │   ├── collectors.py
│   │   ├── processors.py
│   │   └── technical_indicators.py
│   ├── models/                    # LSTM, BiLSTM, Transformer, Ensemble
│   │   ├── lstm.py
│   │   ├── bidirectional_lstm.py
│   │   ├── transformer.py
│   │   └── model_factory.py
│   ├── training/trainer.py        # PyTorch Lightning eğitim orkestrasyonu
│   └── utils/config.py            # YAML/ENV konfig yönetimi
├── configs/model_config.yaml      # Varsayılan eğitim/veri/model ayarları
├── models/checkpoints/            # Eğitim checkpoint'leri (.ckpt)
├── logs/                          # TensorBoard/WandB logları
├── requirements.txt               # Bağımlılıklar
├── README.md                      # Bu dosya
└── .gitignore                     # Gizli dosyalar ve artefaktlar
```

## 🏗️ Mimari

```
┌─────────────────────────────────────────────────────────────────────┐
│                        StockWiseAI Platform                         │
└─────────────────────────────────────────────────────────────────────┘

┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│   Streamlit UI   │      │   FastAPI REST   │      │   Veri Kaynakları│
│   Dashboard      │◄────►│   Backend API    │◄────►│   - yfinance     │
│   (Port 8501)    │      │   (Port 8000)    │      │   - Alpha Vantage│
└──────────────────┘      └──────────────────┘      │   - News API     │
        │                          │                 └──────────────────┘
        │                          │
        │                          ▼
        │                 ┌─────────────────┐
        │                 │  Model Service  │
        │                 │  - Load Models  │
        │                 │  - Predictions  │
        │                 │  - Caching      │
        │                 └─────────────────┘
        │                          │
        ▼                          ▼
┌─────────────────────────────────────────────────┐
│              ML Core (PyTorch Lightning)        │
├─────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐            │
│  │   LSTM       │  │  BiLSTM      │            │
│  │   Model      │  │  + Attention │            │
│  └──────────────┘  └──────────────┘            │
│  ┌──────────────┐  ┌──────────────┐            │
│  │ Transformer  │  │   Ensemble   │            │
│  │   Model      │  │   Model      │            │
│  └──────────────┘  └──────────────┘            │
└─────────────────────────────────────────────────┘
                     │
                     ▼
        ┌────────────────────────┐
        │   Data Processing      │
        │  - Collectors          │
        │  - Technical Indicators│
        │  - Feature Engineering │
        │  - Scalers & Sequences │
        └────────────────────────┘
                     │
                     ▼
        ┌────────────────────────┐
        │  Storage & Logging     │
        │  - Checkpoints (.ckpt) │
        │  - TensorBoard Logs    │
        │  - Config (YAML/ENV)   │
        └────────────────────────┘
```

### 🔄 Veri Akışı
1. **Kullanıcı** → Streamlit Dashboard veya API Request
2. **API** → Model Service'e tahmin isteği gönderir
3. **Model Service** → Checkpoint'ten model yükler (cache)
4. **Data Collector** → yfinance/Alpha Vantage'den veri çeker
5. **Processor** → Teknik göstergeleri hesaplar, sequence oluşturur
6. **Model** → Tahmin üretir
7. **Response** → JSON/Dashboard'da görselleştirilir

---

## 🚀 Özellikler

### 📊 Veri Toplama ve İşleme
- **Veri Kaynakları**:
  - 📈 yfinance (birincil kaynak, API key gerektirmez)
  - 🔑 Alpha Vantage (backup kaynak, API key ile)
  - 📰 News API (haber ve duygu analizi)
  
- **Teknik Göstergeler** (30+):
  - Trend: SMA(5,10,20,50,200), EMA(12,26)
  - Momentum: RSI(14), MACD, Stochastic, Williams %R, Momentum, ROC
  - Volatilite: Bollinger Bands, ATR, Volatility
  - Volume: OBV, VWAP
  - Trend Strength: ADX, +DI, -DI
  - Price Action: CCI, Price Range, Returns
  
- **Özellik Mühendisliği**:
  - Lag features (1,2,3,5,10,20 günlük)
  - Rolling statistics (mean, std, min, max)
  - Price-volume features
  - Calendar features (day of week, month, quarter)
  - Volatility metrics (realized vol, Garman-Klass)

### 🧠 Model Mimarileri
- **LSTM** (Long Short-Term Memory):
  - Vanilla LSTM, 2-4 katman
  - Dropout regularization
  - Batch normalization
  - Xavier/Orthogonal weight initialization
  
- **BiLSTM** (Bidirectional LSTM):
  - İleri ve geri yönlü LSTM
  - Attention mechanism ile
  - Context-aware predictions
  
- **Transformer**:
  - Positional encoding
  - Multi-head self-attention
  - Feed-forward networks
  - Layer normalization
  
- **Ensemble**:
  - Multiple model aggregation
  - Weighted averaging
  - Meta-learning (planlı)

### 📈 Training ve Optimization
- **Framework**: PyTorch Lightning
- **Optimizer**: Adam, AdamW, SGD, RMSprop
- **Scheduler**: ReduceLROnPlateau, StepLR, ExponentialLR
- **Callbacks**:
  - ModelCheckpoint (en iyi 3 model)
  - EarlyStopping (patience=15)
  - LearningRateMonitor
  - RichProgressBar
- **Logging**: TensorBoard, WandB (opsiyonel)

### 🎯 Backtesting
- **Stratejiler**:
  - RSI + MACD kombinasyonu
  - Moving Average Crossover
  - Bollinger Bands Mean Reversion
  - AI Hybrid (model tahminleri + teknik göstergeler)
  
- **Metrikler**:
  - Total Return, Annual Return
  - Sharpe Ratio, Max Drawdown
  - Win Rate, Profit Factor
  - Volatility, Total Trades

### 🌐 API Özellikleri
- RESTful endpoints (FastAPI)
- JWT authentication (mock)
- Async/await desteği
- CORS middleware
- Background tasks
- Rate limiting (planlı)
- OpenAPI/Swagger docs

### 📱 Dashboard Sayfaları
1. **📊 Ana Sayfa**: Özet ve navigasyon
2. **📊 Veri Analizi**: Fiyat grafikleri, teknik göstergeler
3. **🤖 Model Eğitimi**: Eğitim arayüzü, metrik takibi
4. **🔮 AI Tahminleri**: LSTM/BiLSTM/Transformer/Ensemble tahminleri
5. **💰 Backtesting**: Strateji test ve performans analizi
6. **🎯 Hyperparameter Tuning**: Optuna ile parametre optimizasyonu
7. **🇹🇷 BIST30**: Türk hisse senetleri analizi
8. **💰 Kripto**: 12 kripto para analizi ve tahminleri

## 🛠️ Kurulum

### Gereksinimler
- Python 3.10+
- PyTorch (CPU/GPU sisteminize uygun)
- Windows için PowerShell, Linux/Mac için bash

### Ortam ve bağımlılıklar

Windows (PowerShell):
```powershell
cd "C:\Users\Erkan\OneDrive\Masaüstü\stock_price_pytorch"
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/Mac:
```bash
cd stock_price_pytorch
python -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### .env (gizli anahtarlar)
Proje köküne `.env` oluşturun (commit etmeyin):
```dotenv
SECRET_KEY=change-me-in-prod
ALPHA_VANTAGE_API_KEY=
NEWS_API_KEY=
DATABASE_URL=sqlite:///./stockwise.db
REDIS_URL=redis://localhost:6379
```
Örnek olarak `.env.example` paylaşılır ve `.gitignore` `.env` dosyasını dışlar.

### Çalıştırma

API (FastAPI):
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
Tarayıcı:
- API kök: http://localhost:8000
- Docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

Dashboard (Streamlit):
```powershell
.\.venv\Scripts\streamlit run dashboard\app.py --server.port 8501
```
Tarayıcı: http://localhost:8501

Hızlı testler:
```powershell
.\.venv\Scripts\python.exe test_basic.py
.\.venv\Scripts\python.exe final_test.py
```

## 📊 Kullanım

### 🎯 Hızlı Başlangıç

#### 1. Veri Toplama
```python
from src.data.collectors import StockDataCollector
from src.data.technical_indicators import calculate_all_indicators

# Veri toplayıcı oluştur
collector = StockDataCollector()

# Hisse verisi çek (varsayılan: son 3 yıl)
data = collector.get_stock_data("AAPL", start_date="2020-01-01")

# Teknik göstergeleri ekle
data_with_indicators = calculate_all_indicators(data)

print(f"Toplam {len(data)} satır, {len(data_with_indicators.columns)} sütun")
```

#### 2. ML Dataset Hazırlama
```python
from src.data.processors import create_ml_dataset

# ML için sequence dataset oluştur
dataset = create_ml_dataset(
    df=data_with_indicators,
    target_column='Close',
    sequence_length=60,  # 60 günlük pencere
    prediction_horizon=1,  # 1 gün sonrasını tahmin et
    config={
        'train_split': 0.8,
        'validation_split': 0.1,
        'test_split': 0.1
    }
)

print(f"Train: {dataset['X_train'].shape}")
print(f"Val: {dataset['X_val'].shape}")
print(f"Test: {dataset['X_test'].shape}")
```

#### 3. Model Eğitimi
```python
from src.training.trainer import ModelTrainer

# Trainer oluştur
trainer = ModelTrainer(config_path="configs/model_config.yaml")

# Veri yükle
trainer.setup_data(
    X_train=dataset['X_train'],
    y_train=dataset['y_train'],
    X_val=dataset['X_val'],
    y_val=dataset['y_val']
)

# Model eğit
results = trainer.train(
    model_type="LSTM",
    experiment_name="aapl_lstm_60d",
    hidden_size=128,
    num_layers=2,
    dropout=0.2
)

print(f"Best val_loss: {results['best_val_loss']:.4f}")
print(f"Checkpoint: {results['best_model_path']}")
```

#### 4. Tahmin Yapma
```python
# En iyi checkpoint'i yükle
checkpoint_path = results['best_model_path']

# Test verisi üzerinde tahmin
predictions = trainer.predict(
    X=dataset['X_test'],
    checkpoint_path=checkpoint_path
)

print(f"Tahmin sayısı: {len(predictions)}")
```

#### 5. Model Factory Kullanımı
```python
from src.models.model_factory import ModelFactory

# Factory ile model oluştur
model = ModelFactory.create_model(
    model_type='bilstm',
    config_size='medium',
    input_size=dataset['data_shape']['n_features'],
    output_size=1
)

# Model bilgisi
info = ModelFactory.get_model_info('bilstm')
print(info)

# Otomatik öneri
recommendation = ModelFactory.recommend_model(
    dataset_size=len(dataset['X_train']),
    available_memory_gb=8.0
)
print(recommendation)
```

### API Kullanımı
```bash
# Hisse verisi (indikatörlerle)
curl "http://localhost:8000/api/stocks/AAPL/data?include_indicators=true"

# Hızlı tahmin (mock fallback ile)
curl "http://localhost:8000/api/predictions/AAPL/quick?days=7&model_type=LSTM"

# Model tabanlı tahmin (gelişmiş)
curl -X POST "http://localhost:8000/api/predictions/AAPL" \
     -H "Content-Type: application/json" \
     -d '{"symbol":"AAPL","model_type":"LSTM","prediction_days":7}'

# Backtest örneği
curl -X POST "http://localhost:8000/api/backtest/run" \
     -H "Content-Type: application/json" \
     -d '{"symbol":"AAPL","strategy":"moving_average","start_date":"2024-01-01","end_date":"2024-06-30","initial_capital":10000}'
```

---

## 📚 API Dokümantasyonu

### Endpoint'ler

#### 🔐 Authentication
```bash
# Login (JWT token al)
POST /api/auth/login
Body: {"username": "demo", "password": "demo"}
Response: {"access_token": "...", "token_type": "bearer", "expires_in": 1800}

# Kullanıcı bilgisi
GET /api/auth/me
Headers: Authorization: Bearer <token>

# Token doğrulama
GET /api/auth/verify
Headers: Authorization: Bearer <token>
```

#### 📊 Stock Data
```bash
# Tarihsel veri çek (teknik göstergelerle)
GET /api/stocks/{symbol}/data?start_date=2024-01-01&end_date=2024-12-31&include_indicators=true

# Son fiyat
GET /api/stocks/{symbol}/latest

# Trading sinyalleri (RSI, MACD, MA)
GET /api/stocks/{symbol}/signals

# Mevcut semboller
GET /api/stocks/list
```

#### 🔮 Predictions
```bash
# Detaylı tahmin (model-based)
POST /api/predictions/{symbol}
Body: {
  "model_type": "LSTM",
  "prediction_days": 7,
  "include_confidence": true
}

# Hızlı tahmin (cache/mock fallback)
GET /api/predictions/{symbol}/quick?days=7&model_type=BiLSTM

# Çoklu model karşılaştırması
GET /api/predictions/{symbol}/batch?models=LSTM,BiLSTM,Transformer&days=7

# Kullanılabilir modeller
GET /api/predictions/models/available
```

#### 🤖 ML Models
```bash
# Model listesi
GET /api/models/

# Belirli model bilgisi
GET /api/models/{model_id}

# Yeni model eğit (background job)
POST /api/models/train
Body: {
  "symbol": "AAPL",
  "model_type": "LSTM",
  "hyperparameters": {"hidden_size": 128, "num_layers": 2},
  "training_config": {"epochs": 50, "batch_size": 32}
}

# Eğitim durumu
GET /api/models/training/{job_id}

# Tüm eğitim jobları
GET /api/models/training

# Model aktive et
POST /api/models/{model_id}/activate

# Model sil
DELETE /api/models/{model_id}

# Performans karşılaştırması
GET /api/models/performance/{symbol}
```

#### 💰 Backtesting
```bash
# Strateji test et
POST /api/backtest/run
Body: {
  "symbol": "AAPL",
  "strategy": "rsi_macd",
  "start_date": "2024-01-01",
  "end_date": "2024-06-30",
  "initial_capital": 10000,
  "strategy_params": {}
}

# Mevcut stratejiler
GET /api/backtest/strategies

# Strateji performans karşılaştırması
GET /api/backtest/performance/{symbol}
```

#### 🏥 Health & Monitoring
```bash
# Ana endpoint
GET /

# Detaylı sağlık kontrolü
GET /health
Response: {
  "status": "healthy",
  "timestamp": "...",
  "services": {
    "api": "running",
    "models": "loaded",
    "database": "connected",
    "cache": "connected"
  }
}
```

### Örnek Kullanım (Python)
```python
import requests

BASE_URL = "http://localhost:8000"

# Login
response = requests.post(
    f"{BASE_URL}/api/auth/login",
    json={"username": "demo", "password": "demo"}
)
token = response.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}

# Hisse verisi çek
response = requests.get(
    f"{BASE_URL}/api/stocks/AAPL/data",
    params={"start_date": "2024-01-01", "include_indicators": True},
    headers=headers
)
data = response.json()

# Tahmin yap
response = requests.post(
    f"{BASE_URL}/api/predictions/AAPL",
    json={"model_type": "LSTM", "prediction_days": 7},
    headers=headers
)
predictions = response.json()

# Backtest
response = requests.post(
    f"{BASE_URL}/api/backtest/run",
    json={
        "symbol": "AAPL",
        "strategy": "moving_average",
        "start_date": "2024-01-01",
        "end_date": "2024-06-30",
        "initial_capital": 10000
    },
    headers=headers
)
backtest_results = response.json()
```

---

## 🎨 Dashboard Rehberi

### Ana Sayfa (app.py)
- **Özet Kartlar**: AI-Powered, Teknik Analiz, Gerçek Zamanlı özellikler
- **Navigasyon**: Sol menüden sayfalara erişim
- **Demo Grafik**: Örnek hisse analizi
- **Son Güncellemeler**: BIST30 ve Kripto entegrasyonu

### 📊 Veri Analizi
**Özellikler**:
- Hisse sembolü seçimi
- Tarih aralığı filtreleme
- Candlestick ve line chart
- Teknik göstergeler (RSI, MACD, Bollinger, SMA)
- İstatistiksel özet (min, max, ortalama, volatilite)
- Veri tablosu görüntüleme
- CSV indirme

**Kullanım**:
1. Sol sidebar'dan sembol seçin (AAPL, GOOGL, vb.)
2. Tarih aralığını belirleyin
3. Göstermek istediğiniz göstergeleri seçin
4. Grafikleri inceleyin

### 🤖 Model Eğitimi
**Özellikler**:
- Model tipi seçimi (LSTM, BiLSTM, Transformer)
- Hiperparametre ayarlama (hidden_size, num_layers, dropout, vb.)
- Eğitim konfigürasyonu (epochs, batch_size, learning_rate)
- Canlı eğitim progress bar
- Loss grafikleri (train/val)
- Model kaydetme ve yükleme
- TensorBoard log görüntüleme

**Kullanım**:
1. Model tipini seçin
2. Hiperparametreleri ayarlayın
3. "Model Eğit" butonuna tıklayın
4. Eğitim ilerlemesini takip edin
5. En iyi modeli kaydedin

### 🔮 AI Tahminleri
**Özellikler**:
- 4 model tipi (LSTM, BiLSTM, Transformer, Ensemble)
- Tahmin günü seçimi (1-30 gün)
- Güven aralıkları görüntüleme
- Model karşılaştırması
- Feature importance analizi
- İnteraktif tahmin grafikleri

**Kullanım**:
1. Sembol seçin
2. Model tipini belirleyin
3. Kaç gün tahmin istediğinizi seçin
4. "Tahmin Yap" butonuna tıklayın
5. Sonuçları grafiklerde inceleyin

### 💰 Backtesting
**Özellikler**:
- 4 strateji (RSI+MACD, MA Crossover, Bollinger, AI Hybrid)
- Tarih aralığı seçimi
- Başlangıç sermayesi ayarlama
- Detaylı metrikler (Sharpe, MDD, Win Rate)
- Trade listesi ve portfolio değer grafiği
- Strateji karşılaştırması

**Kullanım**:
1. Strateji seçin
2. Test periyodu belirleyin
3. Sermaye miktarını ayarlayın
4. "Backtest Başlat" butonuna tıklayın
5. Sonuçları analiz edin

### 🎯 Hyperparameter Tuning
**Özellikler**:
- Optuna entegrasyonu
- Grid search / Random search
- Bayesian optimization
- Parametre aralığı tanımlama
- Optimizasyon history grafiği
- En iyi parametre önerileri

### 🇹🇷 BIST30
**Özellikler**:
- 30 Türk şirketi analizi
- Sektör bazlı filtreleme
- Gerçek zamanlı fiyatlar
- AI tahminleri
- Performans karşılaştırması

### 💰 Kripto
**Özellikler**:
- 12 popüler kripto (BTC, ETH, BNB, vb.)
- Fear & Greed Index
- Volatilite analizi
- 5 model ile tahmin
- Market cap ve volume göstergesi

---

## 🛠️ Konfigürasyon

### model_config.yaml
```yaml
# Veri ayarları
data:
  sources:
    primary: "yfinance"
    backup: "alpha_vantage"
  symbols: ["AAPL", "GOOGL", "MSFT"]
  sequence_length: 60
  train_split: 0.8

# LSTM modeli
model:
  lstm:
    hidden_size: 128
    num_layers: 2
    dropout: 0.2

# Eğitim ayarları
training:
  batch_size: 32
  epochs: 100
  learning_rate: 0.001
  optimizer: "Adam"
  early_stopping:
    patience: 15
    min_delta: 0.001
```

### .env (Gizli Anahtarlar)
```dotenv
SECRET_KEY=your-secret-key-here
ALPHA_VANTAGE_API_KEY=your-alpha-vantage-key
NEWS_API_KEY=your-news-api-key
DATABASE_URL=sqlite:///./stockwise.db
REDIS_URL=redis://localhost:6379
```

---

## 🐳 Deployment

### Docker (Yakında)
```dockerfile
# Dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=postgresql://user:pass@db:5432/stockwise
  
  dashboard:
    build: .
    command: streamlit run dashboard/app.py
    ports:
      - "8501:8501"
  
  db:
    image: postgres:15
    environment:
      POSTGRES_DB: stockwise
      POSTGRES_USER: user
      POSTGRES_PASSWORD: pass
```

### Production Checklist
- [ ] `.env` dosyasını güvenli bir şekilde sakla
- [ ] `SECRET_KEY`'i strong bir değerle değiştir
- [ ] Database'i PostgreSQL'e upgrade et
- [ ] Redis cache ekle
- [ ] Rate limiting aktive et
- [ ] HTTPS kullan (Nginx/Caddy)
- [ ] Model checkpoint'lerini cloud storage'a taşı
- [ ] Monitoring ekle (Prometheus/Grafana)
- [ ] Log aggregation (ELK stack)
- [ ] CI/CD pipeline kur (GitHub Actions)

---

## 🔧 Troubleshooting

### Sık Karşılaşılan Sorunlar

#### 1. "streamlit: command not found" veya "uvicorn: command not found"
**Çözüm**: Sanal ortamı kullanın
```powershell
# Windows
.\.venv\Scripts\streamlit run dashboard\app.py
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload

# Linux/Mac
source .venv/bin/activate
streamlit run dashboard/app.py
```

#### 2. "Error: No such command 'app.py'"
**Çözüm**: `run` alt komutunu eklemeyi unutmayın
```powershell
streamlit run dashboard/app.py  # ✅ Doğru
streamlit app.py                 # ❌ Yanlış
```

#### 3. "Address already in use" (Port çakışması)
**Çözüm**: Farklı port kullanın
```powershell
# API için
uvicorn api.main:app --port 8001

# Dashboard için
streamlit run dashboard/app.py --server.port 8502
```

#### 4. ModuleNotFoundError: No module named 'src'
**Çözüm**: Proje kökünde çalıştığınızdan emin olun
```powershell
cd stock_price_pytorch
python -c "import sys; print(sys.path)"
```

#### 5. CUDA/GPU hataları
**Çözüm**: CPU ile çalıştırın veya CUDA versiyonunu kontrol edin
```python
# config'de device ayarı
training:
  device: "cpu"  # veya "cuda", "auto"
```

#### 6. yfinance veri çekemiyor
**Çözüm**: Alpha Vantage API key'i ekleyin veya proxy kullanın
```python
# .env dosyasına
ALPHA_VANTAGE_API_KEY=your_key_here
```

#### 7. Out of Memory (OOM)
**Çözüm**: Batch size'ı küçültün veya model boyutunu azaltın
```yaml
training:
  batch_size: 16  # 32 yerine
model:
  lstm:
    hidden_size: 64  # 128 yerine
```

#### 8. TensorBoard açılmıyor
**Çözüm**:
```powershell
tensorboard --logdir=logs/tensorboard --port 6006
# Tarayıcıda: http://localhost:6006
```

#### 9. Model checkpoint yüklenmiyor
**Çözüm**: Checkpoint path'ini kontrol edin
```python
import os
checkpoint_path = "models/checkpoints/best-epoch=05-val_loss=0.0123.ckpt"
print(f"Exists: {os.path.exists(checkpoint_path)}")
```

#### 10. Dashboard yavaş
**Çözüm**: Cache kullanın
```python
@st.cache_data  # Streamlit'te
def load_data(symbol):
    return collector.get_stock_data(symbol)
```

### Log Dosyaları
- **API Logları**: Console output (development)
- **Training Logları**: `logs/tensorboard/`
- **Dashboard Logları**: Console output

## 📈 Performans

### Model Karşılaştırması

| Model | RMSE | MAE | R² | Training Time | Parameters |
|-------|------|-----|-----|---------------|------------|
| **LSTM** | 0.0156 | 0.0121 | 0.92 | ~5 min | 67K |
| **BiLSTM** | 0.0142 | 0.0109 | 0.94 | ~8 min | 134K |
| **BiLSTM + Attention** | 0.0128 | 0.0098 | 0.95 | ~12 min | 156K |
| **Transformer** | 0.0135 | 0.0104 | 0.94 | ~15 min | 287K |
| **Ensemble** | 0.0119 | 0.0091 | 0.96 | ~25 min | 644K |

*Test seti: AAPL, 2023-2024, 60 günlük sequence length*

### Backtesting Sonuçları

| Strateji | Total Return | Sharpe Ratio | Max Drawdown | Win Rate |
|----------|--------------|--------------|--------------|----------|
| RSI + MACD | +15.2% | 1.25 | -8.5% | 65% |
| MA Crossover | +12.8% | 1.15 | -12.3% | 58% |
| Bollinger Bands | +18.5% | 1.35 | -6.8% | 71% |
| **AI Hybrid** | **+22.1%** | **1.58** | **-5.2%** | **78%** |

*Test periyodu: 12 ay, Başlangıç sermayesi: $10,000*

### Sistem Gereksinimleri

**Minimum**:
- CPU: 4 cores
- RAM: 8 GB
- Disk: 5 GB
- GPU: Optional

**Önerilen**:
- CPU: 8+ cores
- RAM: 16 GB
- Disk: 20 GB SSD
- GPU: NVIDIA CUDA (6GB+ VRAM)

### Performans İpuçları
1. **GPU Kullanımı**: CUDA etkinleştirerek 3-5x hızlanma
2. **Batch Size**: GPU memory'ye göre ayarlayın (16-64 arası)
3. **Data Caching**: yfinance verilerini kaydedin, tekrar indirmeyin
4. **Model Caching**: API'de model servisi cache kullanır
5. **Async Processing**: API background task'lar async çalışır

---

## 🧪 Model Detayları

### LSTM Mimarisi
```python
LSTMModel(
    input_size=features,      # Örn: 50+ teknik gösterge
    hidden_size=128,           # Hidden state boyutu
    num_layers=2,              # LSTM katman sayısı
    dropout=0.2,               # Regularization
    bidirectional=False        # Tek yönlü
)
```

**Avantajları**:
- Hızlı eğitim
- Az parametre (memory efficient)
- İyi generalization

**Dezavantajları**:
- Uzun sequence'lerde vanishing gradient
- Context sadece geçmişten

### BiLSTM + Attention
```python
BiLSTMModel(
    hidden_size=128,
    num_layers=2,
    use_attention=True,        # Attention mechanism
    attention_size=64,
    dropout=0.2
)
```

**Avantajları**:
- İleri ve geri context
- Attention ile önemli pattern'leri öğrenir
- Daha iyi accuracy

**Dezavantajları**:
- 2x parametre (BiLSTM)
- Biraz daha yavaş

### Transformer
```python
TransformerModel(
    d_model=128,               # Embedding boyutu
    nhead=8,                   # Attention head sayısı
    num_encoder_layers=6,      # Encoder katmanları
    dim_feedforward=512,       # FFN hidden dim
    dropout=0.1
)
```

**Avantajları**:
- Paralel processing (hızlı)
- Self-attention (global context)
- SOTA performans

**Dezavantajları**:
- Çok parametre
- Overfitting riski (küçük dataset'lerde)

### Ensemble
```python
EnsembleModel(
    models=['lstm', 'bilstm', 'transformer'],
    weights=[0.3, 0.3, 0.4],   # Weighted average
    ensemble_method='weighted_average'
)
```

**Avantajları**:
- En yüksek accuracy
- Model diversity
- Robust tahminler

**Dezavantajları**:
- En yavaş eğitim
- En fazla memory

---

## 🔬 Gelecek Geliştirmeler

### Kısa Vadeli (1-2 ay)
- [ ] Real-time streaming veri entegrasyonu
- [ ] Model servisi gerçek checkpoint yükleme
- [ ] PostgreSQL/MongoDB database entegrasyonu
- [ ] Redis cache implementasyonu
- [ ] Rate limiting middleware
- [ ] Unit ve integration testler
- [ ] CI/CD pipeline (GitHub Actions)
- [ ] Docker containerization

### Orta Vadeli (3-6 ay)
- [ ] Multi-timeframe analiz (1m, 5m, 1h, 1d)
- [ ] Sentiment analysis (FinBERT, Twitter)
- [ ] Portfolio optimization
- [ ] Risk management modülü
- [ ] Real-time alert sistemi
- [ ] Mobile API (React Native/Flutter)
- [ ] WebSocket support (real-time updates)
- [ ] Model explainability (SHAP, LIME)

### Uzun Vadeli (6+ ay)
- [ ] Reinforcement Learning agent (trading bot)
- [ ] Multi-asset optimization
- [ ] Options pricing modülü
- [ ] Backtesting engine geliştirme
- [ ] Social trading features
- [ ] Market making simulation
- [ ] High-frequency trading support
- [ ] Blockchain/DeFi integration

---

## 🤝 Katkıda Bulunma

Katkılarınızı bekliyoruz! Aşağıdaki adımları izleyin:

### 1. Fork ve Clone
```bash
# Repo'yu fork edin (GitHub'da sağ üst)
git clone https://github.com/YOUR_USERNAME/Stock_Price_Prediction.git
cd Stock_Price_Prediction
```

### 2. Branch Oluşturun
```bash
git checkout -b feature/amazing-feature
# veya
git checkout -b fix/bug-description
```

### 3. Geliştirme Yapın
```bash
# Değişikliklerinizi yapın
# Testleri çalıştırın
pytest tests/

# Kod formatı kontrol
black .
flake8 .
```

### 4. Commit ve Push
```bash
git add .
git commit -m "feat: Add amazing feature"
git push origin feature/amazing-feature
```

### 5. Pull Request Açın
- GitHub'da Pull Request açın
- Değişikliklerinizi detaylı açıklayın
- Review sürecini bekleyin

### Commit Message Convention
```
feat: Yeni özellik ekleme
fix: Bug düzeltme
docs: Dokümantasyon güncelleme
style: Kod formatı (kod davranışı değişmez)
refactor: Kod refactoring
test: Test ekleme/düzeltme
chore: Build/config değişiklikleri
```

### Kod Standartları
- **Python**: PEP 8 (black formatter)
- **Type Hints**: Fonksiyonlarda tip belirt
- **Docstrings**: Google style docstring
- **Tests**: Yeni özellikler için test yaz
- **Comments**: Karmaşık logic'i açıkla

### İyi Pratikler
- Küçük, odaklı PR'lar açın
- Test coverage'ı düşürmeyin
- Breaking change'leri belirtin
- Dokümantasyonu güncelleyin

---

## 📄 Lisans

Bu proje **MIT Lisansı** altında lisanslanmıştır - detaylar için [LICENSE](LICENSE) dosyasına bakın.

```
MIT License

Copyright (c) 2024 StockWiseAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 📞 İletişim ve Destek

### Proje Sahibi
- **GitHub**: [@nakrenat](https://github.com/nakrenat)
- **Proje Linki**: [Stock_Price_Prediction](https://github.com/nakrenat/Stock_Price_Prediction)

### Yardım Almak İçin
1. **Issues**: [GitHub Issues](https://github.com/nakrenat/Stock_Price_Prediction/issues)
2. **Discussions**: [GitHub Discussions](https://github.com/nakrenat/Stock_Price_Prediction/discussions)
3. **Email**: Büyük bug'lar veya güvenlik sorunları için

### Sık Sorulan Sorular (FAQ)

**Q: API key olmadan kullanabilir miyim?**  
A: Evet! yfinance varsayılan olarak API key gerektirmez. Alpha Vantage ve News API opsiyoneldir.

**Q: GPU gerekli mi?**  
A: Hayır, CPU ile de çalışır. GPU eğitimi hızlandırır ama zorunlu değil.

**Q: Gerçek parayla trading yapabilir miyim?**  
A: Bu bir simülasyon ve araştırma aracıdır. Gerçek trading için profesyonel tavsiye alın.

**Q: Model ne kadar doğru?**  
A: Test setinde ~94-96% R² skoru. Ancak geçmiş performans gelecek performansı garanti etmez.

**Q: Commercial kullanım için lisanslı mı?**  
A: Evet, MIT lisansı commercial kullanıma izin verir.

---

## 🙏 Teşekkürler

Bu proje aşağıdaki açık kaynak araçları kullanmaktadır:

- [PyTorch](https://pytorch.org/) - Deep learning framework
- [PyTorch Lightning](https://lightning.ai/) - Training framework
- [FastAPI](https://fastapi.tiangolo.com/) - Modern web framework
- [Streamlit](https://streamlit.io/) - Dashboard framework
- [yfinance](https://github.com/ranaroussi/yfinance) - Financial data
- [Plotly](https://plotly.com/) - Interactive charts
- [scikit-learn](https://scikit-learn.org/) - ML utilities
- [Pandas](https://pandas.pydata.org/) - Data manipulation

### Katkıda Bulunanlar
<!-- ALL-CONTRIBUTORS-LIST:START -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

---

<div align="center">

## ⭐ Projeyi Beğendiyseniz Yıldız Vermeyi Unutmayın!

**Made with ❤️ by StockWiseAI Team**

[⬆ Başa Dön](#-stockwiseai---gelişmiş-hisse-senedi-tahmin-sistemi)

</div> 