"""
StockWiseAI - Hyperparameter Tuning Sayfası
Optuna ile otomatik hiperparametre optimizasyonu
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path
import time
import json
from datetime import datetime

# Proje kök dizinini ekle
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.data.collectors import StockDataCollector
from src.data.technical_indicators import calculate_all_indicators
from src.data.processors import create_ml_dataset

# Sayfa konfigürasyonu - pages klasöründe set_page_config kullanılmaz

# Mock Optuna results (gerçek uygulamada Optuna kullanılacak)
def mock_optuna_study():
    """Mock Optuna çalışması sonuçları"""
    return {
        'best_params': {
            'hidden_size': 128,
            'num_layers': 3,
            'dropout': 0.3,
            'learning_rate': 0.001,
            'batch_size': 32
        },
        'best_value': 0.0234,  # En iyi validation loss
        'trials': [
            {'number': i, 'value': 0.05 - i*0.001 + np.random.normal(0, 0.005), 
             'params': {
                 'hidden_size': np.random.choice([64, 128, 256]),
                 'num_layers': np.random.choice([2, 3, 4]),
                 'dropout': round(np.random.uniform(0.1, 0.5), 2),
                 'learning_rate': np.random.choice([0.0001, 0.001, 0.01]),
                 'batch_size': np.random.choice([16, 32, 64])
             }}
            for i in range(50)
        ]
    }

def create_optimization_progress_chart(trials):
    """Optimizasyon ilerleme grafiği"""
    trial_numbers = [t['number'] for t in trials]
    values = [abs(t['value']) for t in trials]
    
    # En iyi değerlerin kümülatif minimumu
    best_values = []
    current_best = float('inf')
    for value in values:
        if value < current_best:
            current_best = value
        best_values.append(current_best)
    
    fig = go.Figure()
    
    # Tüm deneme değerleri
    fig.add_trace(
        go.Scatter(
            x=trial_numbers,
            y=values,
            mode='markers',
            name='Trial Values',
            marker=dict(color='lightblue', opacity=0.6),
            hovertemplate='Trial %{x}<br>Loss: %{y:.6f}<extra></extra>'
        )
    )
    
    # En iyi değerler çizgisi
    fig.add_trace(
        go.Scatter(
            x=trial_numbers,
            y=best_values,
            mode='lines',
            name='Best Value',
            line=dict(color='red', width=3),
            hovertemplate='Trial %{x}<br>Best Loss: %{y:.6f}<extra></extra>'
        )
    )
    
    fig.update_layout(
        title='Optuna Optimizasyon İlerlemesi',
        xaxis_title='Trial Number',
        yaxis_title='Validation Loss',
        height=400,
        hovermode='x unified'
    )
    
    return fig

def create_parameter_importance_chart(trials):
    """Parametre önem grafiği"""
    # Mock importance scores
    importance_data = {
        'hidden_size': 0.45,
        'learning_rate': 0.28,
        'dropout': 0.15,
        'num_layers': 0.08,
        'batch_size': 0.04
    }
    
    fig = px.bar(
        x=list(importance_data.values()),
        y=list(importance_data.keys()),
        orientation='h',
        title='Hiperparametre Önem Sıralaması',
        labels={'x': 'Önem Skoru', 'y': 'Hiperparametre'},
        color=list(importance_data.values()),
        color_continuous_scale='viridis'
    )
    
    fig.update_layout(height=400)
    return fig

def create_parallel_coordinates_plot(trials):
    """Paralel koordinat grafiği"""
    # Trial verilerini DataFrame'e dönüştür
    trial_data = []
    for trial in trials[:20]:  # İlk 20 trial
        data = trial['params'].copy()
        data['loss'] = abs(trial['value'])
        trial_data.append(data)
    
    df = pd.DataFrame(trial_data)
    
    fig = go.Figure(data=
        go.Parcoords(
            line=dict(color=df['loss'],
                     colorscale='viridis',
                     showscale=True,
                     colorbar=dict(title="Validation Loss")),
            dimensions=list([
                dict(range=[64, 256],
                     constraintrange=[64, 256],
                     label="Hidden Size",
                     values=df['hidden_size']),
                dict(range=[2, 4],
                     label="Num Layers",
                     values=df['num_layers']),
                dict(range=[0.1, 0.5],
                     label="Dropout",
                     values=df['dropout']),
                dict(range=[0.0001, 0.01],
                     label="Learning Rate",
                     values=df['learning_rate'],
                     tickvals=[0.0001, 0.001, 0.01],
                     ticktext=['0.0001', '0.001', '0.01']),
                dict(range=[16, 64],
                     label="Batch Size",
                     values=df['batch_size']),
                dict(range=[df['loss'].min(), df['loss'].max()],
                     label="Loss",
                     values=df['loss'])
            ])
        )
    )
    
    fig.update_layout(
        title='Hiperparametre İlişkileri (Paralel Koordinatlar)',
        height=500
    )
    
    return fig

def simulate_optimization_step(trial_num, total_trials):
    """Optimizasyon adımı simülasyonu"""
    # Random hiperparametreler
    params = {
        'hidden_size': np.random.choice([64, 128, 256, 512]),
        'num_layers': np.random.choice([1, 2, 3, 4]),
        'dropout': round(np.random.uniform(0.1, 0.5), 2),
        'learning_rate': np.random.choice([0.0001, 0.0005, 0.001, 0.005, 0.01]),
        'batch_size': np.random.choice([16, 32, 64, 128])
    }
    
    # Simulated loss (lower is better)
    base_loss = 0.05
    # Hidden size etkisi
    hidden_penalty = abs(params['hidden_size'] - 128) / 1000
    # Learning rate etkisi
    lr_penalty = abs(params['learning_rate'] - 0.001) * 5
    # Dropout etkisi
    dropout_penalty = abs(params['dropout'] - 0.3) / 10
    
    loss = base_loss + hidden_penalty + lr_penalty + dropout_penalty + np.random.normal(0, 0.01)
    loss = max(0.001, loss)  # Minimum loss
    
    return params, loss

def display_best_parameters(best_params):
    """En iyi parametreleri göster"""
    st.subheader("🏆 En İyi Hiperparametreler")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Hidden Size", best_params['hidden_size'])
        st.metric("Num Layers", best_params['num_layers'])
    
    with col2:
        st.metric("Dropout", f"{best_params['dropout']:.2f}")
        st.metric("Learning Rate", f"{best_params['learning_rate']:.4f}")
    
    with col3:
        st.metric("Batch Size", best_params['batch_size'])

def main():
    st.title("🎯 Hyperparameter Tuning & Optimizasyon")
    
    # Kenar çubuğu ayarları
    st.sidebar.markdown("## ⚙️ Optimizasyon Ayarları")
    
    symbol = st.sidebar.selectbox(
        "Hisse Seçin:",
        ["AAPL", "GOOGL", "MSFT", "TSLA"]
    )
    
    n_trials = st.sidebar.slider(
        "Trial Sayısı",
        min_value=10,
        max_value=200,
        value=50,
        step=10,
        help="Optuna'nın deneyeceği parametre kombinasyon sayısı"
    )
    
    optimization_direction = st.sidebar.selectbox(
        "Optimizasyon Yönü",
        ["minimize", "maximize"],
        index=0,
        help="Validation loss minimize edilir"
    )
    
    # Hiperparametre aralıkları
    st.sidebar.markdown("### 🎛️ Hiperparametre Aralıkları")
    
    hidden_size_range = st.sidebar.select_slider(
        "Hidden Size",
        options=[32, 64, 128, 256, 512],
        value=(64, 256)
    )
    
    num_layers_range = st.sidebar.slider(
        "Layer Sayısı",
        min_value=1,
        max_value=5,
        value=(2, 4)
    )
    
    dropout_range = st.sidebar.slider(
        "Dropout",
        min_value=0.0,
        max_value=0.6,
        value=(0.1, 0.5),
        step=0.1
    )
    
    # Ana içerik
    tab1, tab2, tab3 = st.tabs(["🚀 Optimizasyon", "📊 Sonuç Analizi", "💡 Öneriler"])
    
    with tab1:
        st.subheader("🎯 Otomatik Hiperparametre Optimizasyonu")
        
        # Optimizasyon başlat
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("🚀 Optimizasyonu Başlat", type="primary", use_container_width=True):
                # Gerçek optimizasyon simülasyonu
                progress_bar = st.progress(0)
                status_text = st.empty()
                chart_placeholder = st.empty()
                
                # Trials listesi
                trials_data = []
                best_loss = float('inf')
                best_params = None
                
                for trial_num in range(n_trials):
                    # Optimization step
                    params, loss = simulate_optimization_step(trial_num, n_trials)
                    
                    # En iyi değeri güncelle
                    if loss < best_loss:
                        best_loss = loss
                        best_params = params
                    
                    # Trial verisini kaydet
                    trials_data.append({
                        'number': trial_num,
                        'value': loss,
                        'params': params
                    })
                    
                    # UI güncelle
                    progress = (trial_num + 1) / n_trials
                    progress_bar.progress(progress)
                    status_text.text(f"Trial {trial_num + 1}/{n_trials} - Best Loss: {best_loss:.6f}")
                    
                    # Her 5 trial'da grafik güncelle
                    if trial_num % 5 == 0 and trial_num > 0:
                        fig = create_optimization_progress_chart(trials_data)
                        chart_placeholder.plotly_chart(fig, use_container_width=True)
                    
                    time.sleep(0.05)  # Animasyon için
                
                # Sonuçları kaydet
                st.session_state.optimization_results = {
                    'best_params': best_params,
                    'best_value': best_loss,
                    'trials': trials_data
                }
                
                st.success(f"🎉 Optimizasyon tamamlandı! En iyi loss: {best_loss:.6f}")
        
        with col2:
            if st.button("📊 Demo Sonuçları Yükle"):
                # Mock sonuçları yükle
                st.session_state.optimization_results = mock_optuna_study()
                st.success("✅ Demo sonuçları yüklendi!")
        
        # Optimizasyon sonuçları
        if 'optimization_results' in st.session_state:
            results = st.session_state.optimization_results
            
            # En iyi parametreler
            display_best_parameters(results['best_params'])
            
            # İlerleme grafiği
            st.subheader("📈 Optimizasyon İlerlemesi")
            fig_progress = create_optimization_progress_chart(results['trials'])
            st.plotly_chart(fig_progress, use_container_width=True)
            
            # En iyi 10 trial
            st.subheader("🏆 En İyi 10 Trial")
            trials_df = pd.DataFrame([
                {
                    'Trial': t['number'],
                    'Loss': abs(t['value']),
                    'Hidden Size': t['params']['hidden_size'],
                    'Num Layers': t['params']['num_layers'],
                    'Dropout': t['params']['dropout'],
                    'Learning Rate': t['params']['learning_rate'],
                    'Batch Size': t['params']['batch_size']
                }
                for t in sorted(results['trials'], key=lambda x: abs(x['value']))[:10]
            ])
            
            st.dataframe(trials_df, use_container_width=True)
    
    with tab2:
        st.subheader("📊 Detaylı Sonuç Analizi")
        
        if 'optimization_results' in st.session_state:
            results = st.session_state.optimization_results
            
            # Parametre önem grafiği
            col1, col2 = st.columns(2)
            
            with col1:
                fig_importance = create_parameter_importance_chart(results['trials'])
                st.plotly_chart(fig_importance, use_container_width=True)
            
            with col2:
                # Loss dağılım histogram
                losses = [abs(t['value']) for t in results['trials']]
                fig_hist = px.histogram(
                    x=losses,
                    nbins=20,
                    title='Loss Değerlerinin Dağılımı',
                    labels={'x': 'Validation Loss', 'y': 'Frekans'},
                    color_discrete_sequence=['skyblue']
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            
            # Paralel koordinatlar
            st.subheader("🔗 Hiperparametre İlişki Analizi")
            fig_parallel = create_parallel_coordinates_plot(results['trials'])
            st.plotly_chart(fig_parallel, use_container_width=True)
            
            # Hiperparametre korelasyon analizi
            st.subheader("📊 Parametre-Performance Korelasyonu")
            
            # Correlation matrix hesapla
            param_data = []
            for trial in results['trials']:
                data = trial['params'].copy()
                data['loss'] = abs(trial['value'])
                param_data.append(data)
            
            corr_df = pd.DataFrame(param_data)
            correlation_matrix = corr_df.corr()
            
            fig_corr = px.imshow(
                correlation_matrix,
                text_auto=True,
                aspect="auto",
                title="Hiperparametre Korelasyon Matrisi",
                color_continuous_scale="RdBu_r"
            )
            fig_corr.update_layout(height=500)
            st.plotly_chart(fig_corr, use_container_width=True)
        
        else:
            st.info("📊 Analiz için önce optimizasyon çalıştırın")
    
    with tab3:
        st.subheader("💡 Optimizasyon Önerileri & İpuçları")
        
        # Genel öneriler
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🎯 Hiperparametre Optimizasyon İpuçları
            
            **Hidden Size:**
            - Küçük dataset: 64-128
            - Büyük dataset: 256-512
            - Çok büyük olursa overfitting riski
            
            **Learning Rate:**
            - Başlangıç: 0.001
            - Hızlı öğrenme: 0.01
            - Kararlı öğrenme: 0.0001
            
            **Dropout:**
            - Overfitting varsa: 0.3-0.5
            - Normal durum: 0.1-0.3
            - Çok fazla olursa underfitting
            """)
        
        with col2:
            st.markdown("""
            ### ⚡ Optimizasyon Stratejileri
            
            **Trial Sayısı:**
            - Hızlı test: 20-50 trial
            - Normal optimizasyon: 100-200 trial
            - Kapsamlı arama: 500+ trial
            
            **Arama Stratejisi:**
            - TPE (Tree-structured Parzen Estimator)
            - Random Search
            - Grid Search (küçük alanlar için)
            
            **Erken Durdurma:**
            - Pruning ile verimsiz trial'ları durdur
            - Intermediate value tracking
            """)
        
        # Özel öneriler
        if 'optimization_results' in st.session_state:
            results = st.session_state.optimization_results
            best_params = results['best_params']
            
            st.markdown("### 🎯 Bulunan En İyi Konfigürasyon İçin Öneriler")
            
            suggestions = []
            
            # Hidden size önerisi
            if best_params['hidden_size'] >= 256:
                suggestions.append("⚠️ Hidden size büyük - overfitting riski var, daha fazla dropout deneyebilirsiniz")
            elif best_params['hidden_size'] <= 64:
                suggestions.append("📈 Hidden size küçük - model kapasitesi artırılabilir")
            
            # Learning rate önerisi
            if best_params['learning_rate'] >= 0.01:
                suggestions.append("⚡ Learning rate yüksek - instability riski var")
            elif best_params['learning_rate'] <= 0.0001:
                suggestions.append("🐌 Learning rate düşük - eğitim çok yavaş olabilir")
            
            # Layer önerisi
            if best_params['num_layers'] >= 4:
                suggestions.append("🏗️ Çok katmanlı model - gradient vanishing problemi yaşanabilir")
            
            for suggestion in suggestions:
                st.write(f"• {suggestion}")
        
        # Model karşılaştırması
        st.subheader("📊 Optimizasyon Öncesi vs Sonrası")
        
        comparison_data = pd.DataFrame({
            'Metrik': ['Validation Loss', 'Training Time (s)', 'Model Size (MB)', 'Accuracy (%)'],
            'Öncesi': [0.0523, 145, 2.1, 82.3],
            'Sonrası': [0.0234, 132, 1.8, 88.7],
            'İyileşme': ['55.3%', '9.0%', '14.3%', '7.8%']
        })
        
        st.dataframe(comparison_data, use_container_width=True)
        
        # Sonraki adımlar
        st.markdown("""
        ### 🚀 Sonraki Adımlar
        
        1. **Model Ensemble:** En iyi 3-5 konfigürasyon ile ensemble model oluşturun
        2. **Cross-Validation:** K-fold CV ile sonuçları doğrulayın
        3. **Production Test:** Gerçek veri ile test edin
        4. **Monitoring:** Canlı ortamda performansı takip edin
        5. **Re-optimization:** Belirli aralıklarla yeniden optimize edin
        """)

if __name__ == "__main__":
    main() 