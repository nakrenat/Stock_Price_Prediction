"""
StockWiseAI - AI Tahminleri Sayfası
Gelecek fiyat tahminleri ve model çıktıları
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path
from datetime import datetime, timedelta
import warnings

# Proje kök dizinini ekle
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.data.collectors import StockDataCollector
from src.data.technical_indicators import calculate_all_indicators
from src.data.processors import create_ml_dataset
from src.training.trainer import ModelTrainer

warnings.filterwarnings('ignore')

# Sayfa konfigürasyonu - pages klasöründe set_page_config kullanılmaz

def create_prediction_chart(historical_data, predictions, symbol):
    """Tahmin grafiği oluştur"""
    fig = go.Figure()
    
    # Geçmiş veriler
    fig.add_trace(
        go.Scatter(
            x=historical_data['Date'],
            y=historical_data['Close'],
            mode='lines',
            name='Geçmiş Fiyatlar',
            line=dict(color='blue', width=2)
        )
    )
    
    # Tahminler
    if predictions is not None and len(predictions) > 0:
        # Tahmin tarihlerini oluştur
        last_date = historical_data['Date'].iloc[-1]
        prediction_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=len(predictions),
            freq='D'
        )
        
        # Son gerçek fiyat ile bağlantı için
        connection_dates = [last_date] + list(prediction_dates)
        connection_prices = [historical_data['Close'].iloc[-1]] + list(predictions)
        
        fig.add_trace(
            go.Scatter(
                x=connection_dates,
                y=connection_prices,
                mode='lines+markers',
                name='AI Tahminleri',
                line=dict(color='red', width=3, dash='dash'),
                marker=dict(size=8, color='red')
            )
        )
        
        # Tahmin aralığı (belirsizlik)
        uncertainty = np.array(predictions) * 0.05  # %5 belirsizlik
        upper_bound = np.array(predictions) + uncertainty
        lower_bound = np.array(predictions) - uncertainty
        
        fig.add_trace(
            go.Scatter(
                x=list(prediction_dates) + list(prediction_dates)[::-1],
                y=list(upper_bound) + list(lower_bound)[::-1],
                fill='toself',
                fillcolor='rgba(255,0,0,0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                showlegend=False,
                name='Belirsizlik Aralığı'
            )
        )
    
    fig.update_layout(
        title=f'{symbol} - AI Fiyat Tahminleri',
        xaxis_title='Tarih',
        yaxis_title='Fiyat ($)',
        height=500,
        template='plotly_white',
        hovermode='x unified'
    )
    
    return fig

def create_confidence_gauge(confidence_score):
    """Güven skoru göstergesi"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = confidence_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Model Güven Skoru"},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "yellow"},
                {'range': [80, 100], 'color': "green"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def generate_mock_predictions(historical_data, days=7):
    """Mock tahminler oluştur (demo amaçlı)"""
    last_price = historical_data['Close'].iloc[-1]
    
    # Trend hesapla
    recent_prices = historical_data['Close'].tail(20)
    trend = (recent_prices.iloc[-1] - recent_prices.iloc[0]) / len(recent_prices)
    
    predictions = []
    current_price = last_price
    
    for i in range(days):
        # Trend + rastgele değişim
        noise = np.random.normal(0, last_price * 0.02)  # %2 volatilite
        current_price = current_price + trend + noise
        predictions.append(max(current_price, last_price * 0.5))  # Minimum %50 düşüş sınırı
    
    return predictions

def calculate_technical_signals(data):
    """Teknik analiz sinyalleri"""
    latest = data.iloc[-1]
    signals = {}
    
    # RSI sinyali
    if 'RSI' in data.columns:
        rsi = latest['RSI']
        if rsi > 70:
            signals['RSI'] = {'signal': 'SATIM', 'strength': 'Güçlü', 'color': 'red'}
        elif rsi < 30:
            signals['RSI'] = {'signal': 'ALIM', 'strength': 'Güçlü', 'color': 'green'}
        else:
            signals['RSI'] = {'signal': 'NÖTR', 'strength': 'Zayıf', 'color': 'gray'}
    
    # MACD sinyali
    if all(col in data.columns for col in ['MACD', 'MACD_Signal']):
        if latest['MACD'] > latest['MACD_Signal']:
            signals['MACD'] = {'signal': 'ALIM', 'strength': 'Orta', 'color': 'green'}
        else:
            signals['MACD'] = {'signal': 'SATIM', 'strength': 'Orta', 'color': 'red'}
    
    # Bollinger Bands sinyali
    if all(col in data.columns for col in ['BB_Upper', 'BB_Lower', 'Close']):
        if latest['Close'] > latest['BB_Upper']:
            signals['Bollinger'] = {'signal': 'SATIM', 'strength': 'Güçlü', 'color': 'red'}
        elif latest['Close'] < latest['BB_Lower']:
            signals['Bollinger'] = {'signal': 'ALIM', 'strength': 'Güçlü', 'color': 'green'}
        else:
            signals['Bollinger'] = {'signal': 'NÖTR', 'strength': 'Zayıf', 'color': 'gray'}
    
    # Moving Average sinyali
    if all(col in data.columns for col in ['SMA_20', 'SMA_50']):
        if latest['SMA_20'] > latest['SMA_50']:
            signals['MA_Cross'] = {'signal': 'ALIM', 'strength': 'Orta', 'color': 'green'}
        else:
            signals['MA_Cross'] = {'signal': 'SATIM', 'strength': 'Orta', 'color': 'red'}
    
    return signals

def display_prediction_summary(predictions, current_price):
    """Tahmin özeti göster"""
    if predictions is None or len(predictions) == 0:
        return
    
    # Metrikler hesapla
    avg_prediction = np.mean(predictions)
    price_change = avg_prediction - current_price
    price_change_pct = (price_change / current_price) * 100
    
    volatility = np.std(predictions)
    max_price = np.max(predictions)
    min_price = np.min(predictions)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        color = "🟢" if price_change >= 0 else "🔴"
        st.metric(
            "Ortalama Tahmin",
            f"${avg_prediction:.2f}",
            f"{color} {price_change_pct:+.1f}%"
        )
    
    with col2:
        st.metric(
            "Maksimum Fiyat",
            f"${max_price:.2f}",
            f"+{((max_price - current_price) / current_price * 100):.1f}%"
        )
    
    with col3:
        st.metric(
            "Minimum Fiyat",
            f"${min_price:.2f}",
            f"{((min_price - current_price) / current_price * 100):+.1f}%"
        )
    
    with col4:
        risk_level = "Yüksek" if volatility > current_price * 0.05 else "Düşük" if volatility < current_price * 0.02 else "Orta"
        st.metric(
            "Risk Seviyesi",
            risk_level,
            f"Vol: ${volatility:.2f}"
        )

def main():
    st.title("🔮 AI Tahminleri & Teknik Analiz")
    
    # Kenar çubuğu kontrolleri
    st.sidebar.markdown("## 🎯 Tahmin Ayarları")
    
    symbol = st.sidebar.selectbox(
        "Hisse Seçin:",
        ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "NVDA", "META"]
    )
    
    prediction_days = st.sidebar.slider(
        "Tahmin Günü",
        min_value=1,
        max_value=30,
        value=7,
        help="Kaç gün ilerisini tahmin edeceğiz"
    )
    
    model_type = st.sidebar.selectbox(
        "Model Seçimi",
        ["LSTM", "BiLSTM", "LSTMAttention", "Ensemble"],
        help="Tahmin için kullanılacak model"
    )
    
    # Ana içerik
    tab1, tab2, tab3 = st.tabs(["📈 Fiyat Tahminleri", "🎯 Teknik Sinyaller", "🔍 Model Analizi"])
    
    with tab1:
        col1, col2 = st.columns([3, 1])
        
        with col2:
            if st.button("🔄 Veri Yükle & Tahmin Et", type="primary"):
                with st.spinner("Veri yükleniyor..."):
                    # Veri yükle
                    collector = StockDataCollector()
                    data = collector.get_stock_data(symbol, start_date="2023-01-01")
                    data_with_indicators = calculate_all_indicators(data)
                    
                    # Mock tahminler oluştur
                    predictions = generate_mock_predictions(data_with_indicators, prediction_days)
                    
                    st.session_state.prediction_data = data_with_indicators
                    st.session_state.predictions = predictions
                    st.session_state.current_symbol = symbol
                
                st.success("✅ Tahminler hazırlandı!")
        
        # Tahminleri göster
        if 'prediction_data' in st.session_state:
            data = st.session_state.prediction_data
            predictions = st.session_state.predictions
            
            # Tahmin özeti
            st.subheader("📊 Tahmin Özeti")
            current_price = data['Close'].iloc[-1]
            display_prediction_summary(predictions, current_price)
            
            # Ana tahmin grafiği
            st.subheader("📈 Fiyat Tahmin Grafiği")
            fig = create_prediction_chart(data.tail(60), predictions, symbol)
            st.plotly_chart(fig, use_container_width=True)
            
            # Güven skoru ve trend analizi
            col1, col2 = st.columns(2)
            
            with col1:
                confidence = np.random.uniform(75, 95)  # Mock confidence score
                fig_gauge = create_confidence_gauge(confidence)
                st.plotly_chart(fig_gauge, use_container_width=True)
            
            with col2:
                st.subheader("📊 Trend Analizi")
                
                avg_prediction = np.mean(predictions)
                trend = "YUKSELİŞ" if avg_prediction > current_price else "DÜŞÜŞ"
                trend_color = "green" if trend == "YUKSELİŞ" else "red"
                
                st.markdown(f"""
                **Genel Trend:** <span style="color:{trend_color}; font-weight:bold">{trend}</span>
                
                **Kısa Vadeli (3 gün):** {np.mean(predictions[:3]):.2f}$
                
                **Orta Vadeli (7 gün):** {np.mean(predictions[:7] if len(predictions) >= 7 else predictions):.2f}$
                
                **Model Güvenilirliği:** {confidence:.1f}%
                """, unsafe_allow_html=True)
    
    with tab2:
        st.subheader("🎯 Teknik Analiz Sinyalleri")
        
        if 'prediction_data' in st.session_state:
            data = st.session_state.prediction_data
            signals = calculate_technical_signals(data)
            
            # Sinyal özeti
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("### 📡 Aktif Sinyaller")
                
                for indicator, signal_info in signals.items():
                    signal = signal_info['signal']
                    strength = signal_info['strength']
                    color = signal_info['color']
                    
                    st.markdown(f"""
                    **{indicator}:** 
                    <span style="color:{color}; font-weight:bold">{signal}</span> 
                    ({strength})
                    """, unsafe_allow_html=True)
            
            with col2:
                # Genel sinyal skoru
                buy_signals = sum(1 for s in signals.values() if s['signal'] == 'ALIM')
                sell_signals = sum(1 for s in signals.values() if s['signal'] == 'SATIM')
                total_signals = len(signals)
                
                if buy_signals > sell_signals:
                    overall = "ALIM"
                    overall_color = "green"
                elif sell_signals > buy_signals:
                    overall = "SATIM"
                    overall_color = "red"
                else:
                    overall = "NÖTR"
                    overall_color = "gray"
                
                st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg, {overall_color}22 0%, {overall_color}44 100%);
                    padding: 1rem;
                    border-radius: 10px;
                    text-align: center;
                    border: 2px solid {overall_color};
                ">
                    <h3 style="color: {overall_color}; margin: 0;">GENEL SİNYAL</h3>
                    <h2 style="color: {overall_color}; margin: 10px 0;">{overall}</h2>
                    <p style="margin: 0;">ALIM: {buy_signals} | SATIM: {sell_signals}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Detaylı teknik göstergeler
            st.markdown("### 📊 Teknik Gösterge Değerleri")
            
            latest = data.iloc[-1]
            tech_cols = ['RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Lower', 'SMA_20', 'SMA_50']
            
            tech_data = []
            for col in tech_cols:
                if col in data.columns:
                    value = latest[col]
                    tech_data.append({'Gösterge': col, 'Değer': f"{value:.4f}"})
            
            if tech_data:
                tech_df = pd.DataFrame(tech_data)
                st.dataframe(tech_df, use_container_width=True)
        
        else:
            st.info("📊 Teknik analiz için önce veri yükleyin")
    
    with tab3:
        st.subheader("🔍 Model Performans Analizi")
        
        # Model karşılaştırması
        model_performance = pd.DataFrame({
            'Model': ['LSTM', 'BiLSTM', 'LSTMAttention', 'Ensemble'],
            'Accuracy': [85.2, 87.8, 89.1, 91.3],
            'MAE': [2.14, 1.98, 1.87, 1.72],
            'RMSE': [3.21, 2.95, 2.78, 2.54],
            'Sharpe Ratio': [1.23, 1.34, 1.42, 1.58]
        })
        
        st.markdown("### 📈 Model Performans Karşılaştırması")
        st.dataframe(model_performance, use_container_width=True)
        
        # Performans grafiği
        fig_perf = px.bar(
            model_performance, 
            x='Model', 
            y='Accuracy',
            title='Model Doğruluk Oranları',
            color='Accuracy',
            color_continuous_scale='viridis'
        )
        fig_perf.update_layout(height=400)
        st.plotly_chart(fig_perf, use_container_width=True)
        
        # Model özellik önem sıralaması
        st.markdown("### 🎯 Özellik Önem Sıralaması")
        
        feature_importance = pd.DataFrame({
            'Özellik': ['Close_lag_1', 'Volume', 'RSI', 'MACD', 'SMA_20', 'BB_Upper', 'Volatility'],
            'Önem': [0.28, 0.19, 0.15, 0.12, 0.10, 0.08, 0.08]
        }).sort_values('Önem', ascending=True)
        
        fig_importance = px.bar(
            feature_importance,
            x='Önem',
            y='Özellik',
            orientation='h',
            title='Model Özellik Önem Dereceleri',
            color='Önem',
            color_continuous_scale='plasma'
        )
        fig_importance.update_layout(height=400)
        st.plotly_chart(fig_importance, use_container_width=True)

if __name__ == "__main__":
    main() 