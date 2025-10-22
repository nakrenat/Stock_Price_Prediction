"""
StockWiseAI - Model Eğitimi Sayfası
Canlı model eğitimi ve performans takibi
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import sys
from pathlib import Path
from datetime import datetime
import json

# Proje kök dizinini ekle
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.data.collectors import StockDataCollector
from src.data.technical_indicators import calculate_all_indicators
from src.data.processors import create_ml_dataset
from src.training.trainer import ModelTrainer

# Sayfa konfigürasyonu - pages klasöründe set_page_config kullanılmaz

def display_training_config():
    """Eğitim konfigürasyon paneli"""
    st.sidebar.markdown("## 🎛️ Eğitim Parametreleri")
    
    # Model seçimi
    model_type = st.sidebar.selectbox(
        "Model Tipi",
        ["LSTM", "BiLSTM", "LSTMAttention"],
        help="Eğitilecek model mimarisi"
    )
    
    # Model hiperparametreleri
    st.sidebar.markdown("### 🧠 Model Hiperparametreleri")
    hidden_size = st.sidebar.slider("Hidden Size", 32, 512, 128, step=32)
    num_layers = st.sidebar.slider("Layer Sayısı", 1, 4, 2)
    dropout = st.sidebar.slider("Dropout", 0.0, 0.5, 0.2, step=0.1)
    
    # Eğitim parametreleri
    st.sidebar.markdown("### 📚 Eğitim Parametreleri")
    epochs = st.sidebar.slider("Epoch Sayısı", 5, 100, 20, step=5)
    batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64, 128], index=1)
    learning_rate = st.sidebar.select_slider(
        "Learning Rate",
        options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
        value=0.001
    )
    
    # Veri parametreleri
    st.sidebar.markdown("### 📊 Veri Parametreleri")
    sequence_length = st.sidebar.slider("Sekans Uzunluğu", 10, 120, 60, step=10)
    train_split = st.sidebar.slider("Eğitim Oranı", 0.6, 0.9, 0.8, step=0.05)
    
    return {
        'model_type': model_type,
        'hidden_size': hidden_size,
        'num_layers': num_layers,
        'dropout': dropout,
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'sequence_length': sequence_length,
        'train_split': train_split
    }

def create_training_progress_chart():
    """Eğitim ilerleme grafiği"""
    if 'training_history' not in st.session_state:
        st.session_state.training_history = {
            'epoch': [],
            'train_loss': [],
            'val_loss': [],
            'train_mae': [],
            'val_mae': []
        }
    
    history = st.session_state.training_history
    
    if len(history['epoch']) == 0:
        return None
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=['Loss', 'MAE'],
        vertical_spacing=0.1
    )
    
    # Loss grafiği
    fig.add_trace(
        go.Scatter(
            x=history['epoch'],
            y=history['train_loss'],
            mode='lines+markers',
            name='Train Loss',
            line=dict(color='blue')
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=history['epoch'],
            y=history['val_loss'],
            mode='lines+markers',
            name='Validation Loss',
            line=dict(color='red')
        ),
        row=1, col=1
    )
    
    # MAE grafiği
    if len(history['train_mae']) > 0:
        fig.add_trace(
            go.Scatter(
                x=history['epoch'],
                y=history['train_mae'],
                mode='lines+markers',
                name='Train MAE',
                line=dict(color='green')
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=history['epoch'],
                y=history['val_mae'],
                mode='lines+markers',
                name='Validation MAE',
                line=dict(color='orange')
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        title='Model Eğitimi İlerlemesi',
        height=500,
        showlegend=True
    )
    
    return fig

def simulate_training_step(epoch, total_epochs):
    """Eğitim adımı simülasyonu (demo amaçlı)"""
    # Gerçek eğitimde bu PyTorch Lightning callback'lerinden gelecek
    train_loss = 0.1 * np.exp(-epoch/10) + 0.02 + np.random.normal(0, 0.005)
    val_loss = 0.12 * np.exp(-epoch/8) + 0.025 + np.random.normal(0, 0.008)
    train_mae = 0.08 * np.exp(-epoch/12) + 0.015 + np.random.normal(0, 0.003)
    val_mae = 0.09 * np.exp(-epoch/10) + 0.018 + np.random.normal(0, 0.004)
    
    return max(0, train_loss), max(0, val_loss), max(0, train_mae), max(0, val_mae)

def real_training_session(config, data):
    """Gerçek model eğitimi"""
    st.info("🚀 Model eğitimi başlatılıyor...")
    
    try:
        # ML dataset oluştur
        with st.spinner("📦 ML dataset hazırlanıyor..."):
            ml_config = {
                'sequence_length': config['sequence_length'],
                'prediction_horizon': 1,
                'train_split': config['train_split'],
                'validation_split': 0.15,
                'test_split': 0.05
            }
            
            dataset = create_ml_dataset(
                df=data,
                target_column='Close',
                sequence_length=config['sequence_length'],
                config=ml_config
            )
        
        st.success("✅ Dataset hazırlandı!")
        
        # Dataset bilgilerini göster
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Eğitim Örnekleri", dataset['data_shape']['train_samples'])
        with col2:
            st.metric("Doğrulama Örnekleri", dataset['data_shape']['val_samples'])
        with col3:
            st.metric("Özellik Sayısı", dataset['data_shape']['n_features'])
        
        # Model trainer oluştur
        with st.spinner("🧠 Model hazırlanıyor..."):
            trainer = ModelTrainer()
            trainer.setup_data(
                X_train=dataset['X_train'],
                y_train=dataset['y_train'],
                X_val=dataset['X_val'],
                y_val=dataset['y_val'],
                X_test=dataset['X_test'],
                y_test=dataset['y_test']
            )
            
            # Eğitim konfigürasyonu güncelle
            trainer.training_config = {
                'batch_size': config['batch_size'],
                'epochs': config['epochs'],
                'learning_rate': config['learning_rate'],
                'device': 'cpu',  # CPU'da hızlı test
                'early_stopping': {'patience': 5}
            }
        
        st.success("✅ Model hazırlandı!")
        
        # Eğitimi başlat
        with st.spinner("🏋️‍♂️ Model eğitiliyor..."):
            experiment_name = f"dashboard_{datetime.now().strftime('%H%M%S')}"
            
            results = trainer.train(
                model_type=config['model_type'],
                experiment_name=experiment_name,
                hidden_size=config['hidden_size'],
                num_layers=config['num_layers'],
                dropout=config['dropout']
            )
        
        st.success("🎉 Eğitim tamamlandı!")
        
        # Sonuçları göster
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Eğitim Süresi", f"{results['training_time']:.2f}s")
        with col2:
            st.metric("En İyi Val Loss", f"{results['best_val_loss']:.6f}")
        with col3:
            st.metric("Model Parametreleri", f"{results['model_parameters']:,}")
        
        # Test sonuçları
        st.subheader("🧪 Test Sonuçları")
        test_results = trainer.test()
        
        col1, col2, col3, col4 = st.columns(4)
        for i, (metric, value) in enumerate(test_results.items()):
            if isinstance(value, (int, float)):
                col_idx = i % 4
                if col_idx == 0:
                    col1.metric(metric, f"{value:.6f}")
                elif col_idx == 1:
                    col2.metric(metric, f"{value:.6f}")
                elif col_idx == 2:
                    col3.metric(metric, f"{value:.6f}")
                else:
                    col4.metric(metric, f"{value:.6f}")
        
        return results, dataset, trainer
        
    except Exception as e:
        st.error(f"❌ Eğitim hatası: {e}")
        return None, None, None

def main():
    st.title("🤖 Model Eğitimi & Performans Takibi")
    
    # Eğitim konfigürasyonu
    config = display_training_config()
    
    # Ana içerik
    tab1, tab2, tab3 = st.tabs(["🏋️‍♂️ Eğitim", "📊 Performans", "⚙️ Model Bilgileri"])
    
    with tab1:
        st.subheader("Model Eğitimi")
        
        # Hisse seçimi
        col1, col2 = st.columns([1, 3])
        
        with col1:
            symbol = st.selectbox(
                "Hisse:",
                ["AAPL", "GOOGL", "MSFT", "TSLA"]
            )
            
            if st.button("📊 Veri Hazırla", type="secondary"):
                with st.spinner("Veri yükleniyor..."):
                    collector = StockDataCollector()
                    data = collector.get_stock_data(symbol, start_date="2023-01-01")
                    data_with_indicators = calculate_all_indicators(data)
                    st.session_state.training_data = data_with_indicators
                    st.session_state.current_symbol = symbol
                    st.success("✅ Veri hazırlandı!")
        
        with col2:
            if 'training_data' in st.session_state:
                st.info(f"📈 {st.session_state.current_symbol} verisi hazır: {len(st.session_state.training_data)} kayıt")
        
        # Eğitim başlat
        if st.button("🚀 Eğitimi Başlat", type="primary", use_container_width=True):
            if 'training_data' not in st.session_state:
                st.error("❌ Önce veri hazırlayın!")
            else:
                # Gerçek eğitim
                results, dataset, trainer = real_training_session(
                    config, st.session_state.training_data
                )
                
                if results:
                    st.session_state.last_training_results = results
                    st.session_state.last_dataset = dataset
                    st.session_state.last_trainer = trainer
        
        # Demo eğitim (hızlı test için)
        st.markdown("---")
        st.subheader("🎮 Demo Eğitim")
        
        if st.button("▶️ Demo Eğitim Başlat", help="Hızlı demo amaçlı"):
            # Demo eğitim ilerleme gösterimi
            progress_bar = st.progress(0)
            status_text = st.empty()
            chart_placeholder = st.empty()
            
            # Eğitim geçmişini sıfırla
            st.session_state.training_history = {
                'epoch': [],
                'train_loss': [],
                'val_loss': [],
                'train_mae': [],
                'val_mae': []
            }
            
            for epoch in range(config['epochs']):
                # Eğitim adımı simülasyonu
                train_loss, val_loss, train_mae, val_mae = simulate_training_step(epoch, config['epochs'])
                
                # Geçmişe ekle
                st.session_state.training_history['epoch'].append(epoch + 1)
                st.session_state.training_history['train_loss'].append(train_loss)
                st.session_state.training_history['val_loss'].append(val_loss)
                st.session_state.training_history['train_mae'].append(train_mae)
                st.session_state.training_history['val_mae'].append(val_mae)
                
                # UI güncelle
                progress = (epoch + 1) / config['epochs']
                progress_bar.progress(progress)
                status_text.text(f"Epoch {epoch + 1}/{config['epochs']} - Loss: {val_loss:.4f}")
                
                # Grafik güncelle
                fig = create_training_progress_chart()
                if fig:
                    chart_placeholder.plotly_chart(fig, use_container_width=True)
                
                time.sleep(0.1)  # Animasyon için
            
            st.success("🎉 Demo eğitim tamamlandı!")
    
    with tab2:
        st.subheader("📊 Performans Analizi")
        
        # Eğitim geçmişi grafiği
        if 'training_history' in st.session_state and len(st.session_state.training_history['epoch']) > 0:
            fig = create_training_progress_chart()
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("📈 Eğitim başlatıldıktan sonra performans grafikleri burada görünecek")
        
        # Son eğitim sonuçları
        if 'last_training_results' in st.session_state:
            st.subheader("📋 Son Eğitim Sonuçları")
            results = st.session_state.last_training_results
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Model Tipi", results.get('model_type', 'N/A'))
            with col2:
                st.metric("Eğitim Süresi", f"{results.get('training_time', 0):.2f}s")
            with col3:
                st.metric("En İyi Val Loss", f"{results.get('best_val_loss', 0):.6f}")
            with col4:
                st.metric("Total Epochs", results.get('total_epochs', 0))
    
    with tab3:
        st.subheader("⚙️ Model Mimarisi Bilgileri")
        
        # Seçili model konfigürasyonu
        st.json(config)
        
        # Model karşılaştırması tablosu
        st.subheader("📊 Model Karşılaştırması")
        
        model_comparison = pd.DataFrame({
            'Model': ['LSTM', 'BiLSTM', 'LSTMAttention'],
            'Parametreler': ['~100K', '~200K', '~150K'],
            'Eğitim Süresi': ['Hızlı', 'Orta', 'Yavaş'],
            'Performans': ['İyi', 'Çok İyi', 'En İyi'],
            'Kullanım': ['Genel', 'Kompleks', 'Attention']
        })
        
        st.dataframe(model_comparison, use_container_width=True)
        
        # Model mimarisi diyagramı
        st.subheader("🏗️ LSTM Mimarisi")
        
        # Basit mimari gösterim
        st.markdown("""
        ```
        Input Layer (Features x Sequence Length)
                    ↓
        LSTM Layer 1 (Hidden Size: {})
                    ↓
        Dropout ({})
                    ↓
        LSTM Layer 2 (Hidden Size: {})
                    ↓
        Dropout ({})
                    ↓
        Dense Layer (Hidden → 1)
                    ↓
        Output (Price Prediction)
        ```
        """.format(
            config['hidden_size'],
            config['dropout'],
            config['hidden_size'],
            config['dropout']
        ))

if __name__ == "__main__":
    main() 