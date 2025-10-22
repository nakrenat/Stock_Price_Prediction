"""
StockWiseAI - Streamlit Dashboard
Görsel açıdan zengin, interaktif hisse analizi dashboard'u
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

warnings.filterwarnings('ignore')

# Sayfa konfigürasyonu
st.set_page_config(
    page_title="StockWiseAI Dashboard", 
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS stilleri
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 0;
    }
    
    .metric-label {
        font-size: 1rem;
        margin: 0;
        opacity: 0.8;
    }
    
    .success-box {
        background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .info-box {
        background: linear-gradient(135deg, #2196F3 0%, #1976D2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .feature-box {
        background: linear-gradient(135deg, #FF6B6B 0%, #4ECDC4 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

def main_header():
    """Ana başlık"""
    st.markdown('<h1 class="main-header">🧠 StockWiseAI Dashboard</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="info-box">
            <h3>🚀 AI-Powered</h3>
            <p>LSTM & Transformer modelleri ile gelişmiş tahminleme</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-box">
            <h3>📊 Teknik Analiz</h3>
            <p>30+ teknik gösterge ile profesyonel analiz</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-box">
            <h3>⚡ Gerçek Zamanlı</h3>
            <p>Canlı veri ve anlık tahminler</p>
        </div>
        """, unsafe_allow_html=True)

def show_dashboard_features():
    """Dashboard özelliklerini göster"""
    st.markdown("## 🎯 Dashboard Özellikleri")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-box">
            <h3>📊 Veri Analizi</h3>
            <p>Hisse senedi fiyat analizi ve teknik göstergeler</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h3>🤖 Model Eğitimi</h3>
            <p>AI model eğitim sistemi ve performans takibi</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h3>🔮 AI Tahminleri</h3>
            <p>LSTM, BiLSTM, Transformer ve Ensemble modelleri</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h3>💰 Backtesting</h3>
            <p>Trading stratejileri test sistemi</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-box">
            <h3>🎯 Hyperparameter Tuning</h3>
            <p>Model optimizasyonu ve parametre ayarları</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h3>🇹🇷 BIST30</h3>
            <p>Türk hisse senetleri analizi ve tahminleri</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h3>💰 Kripto</h3>
            <p>12 popüler kripto para analizi ve AI tahminleri</p>
        </div>
        """, unsafe_allow_html=True)

def show_navigation_guide():
    """Navigasyon rehberi"""
    st.markdown("## 🧭 Navigasyon Rehberi")
    
    st.markdown("""
    ### 📱 Sol menüden aşağıdaki sayfalara erişebilirsiniz:
    
    1. **📊 Veri Analizi** - Hisse senedi veri analizi ve grafikler
    2. **🤖 Model Eğitimi** - AI model eğitim ve test sistemi  
    3. **🔮 AI Tahminleri** - Gelişmiş tahmin modelleri
    4. **💰 Backtesting** - Trading stratejileri test sistemi
    5. **🎯 Hyperparameter Tuning** - Model optimizasyonu
    6. **🇹🇷 BIST30** - Türk hisse senetleri analizi ⭐
    7. **💰 Kripto** - Kripto para analiz ve tahminleri ⭐ **YENİ!**
    """)
    
    st.info("💡 **İpucu**: Sol menüden istediğiniz sayfaya tıklayarak detaylı analizlere ulaşabilirsiniz!")

def show_recent_updates():
    """Son güncellemeler"""
    st.markdown("## 🆕 Son Güncellemeler")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🇹🇷 BIST30 Entegrasyonu
        - ✅ 30 Türk şirketi real-time analizi
        - ✅ AI tabanlı hisse tahminleri  
        - ✅ Sektör karşılaştırması
        - ✅ Performance metrikleri
        """)
    
    with col2:
        st.markdown("""
        ### 💰 Kripto Para Entegrasyonu
        - ✅ 12 popüler kripto para analizi
        - ✅ 5 farklı AI tahmin modeli
        - ✅ Fear & Greed Index
        - ✅ Teknik analiz göstergeleri
        """)

def create_demo_chart():
    """Demo grafik oluştur"""
    st.markdown("## 📈 Demo Analiz Grafiği")
    
    # Demo veri oluştur
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
    base_price = 100
    prices = []
    
    for i in range(len(dates)):
        if i == 0:
            prices.append(base_price)
        else:
            change = np.random.normal(0, 2)  # Ortalama 0, standart sapma 2
            new_price = prices[-1] * (1 + change/100)
            prices.append(max(new_price, 10))  # Minimum 10$ fiyat
    
    # Grafik oluştur
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=prices,
        mode='lines',
        name='Demo Hisse Fiyatı',
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Hareketli ortalama ekle
    ma_20 = pd.Series(prices).rolling(window=20).mean()
    fig.add_trace(go.Scatter(
        x=dates,
        y=ma_20,
        mode='lines',
        name='20-günlük Ortalama',
        line=dict(color='orange', width=1)
    ))
    
    fig.update_layout(
        title='Demo Hisse Senedi Fiyat Analizi',
        xaxis_title='Tarih',
        yaxis_title='Fiyat ($)',
        template='plotly_white',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

def main():
    """Ana uygulama"""
    main_header()
    
    # Dashboard özellikleri
    show_dashboard_features()
    
    # Navigasyon rehberi
    show_navigation_guide()
    
    # Son güncellemeler
    show_recent_updates()
    
    # Demo grafik
    create_demo_chart()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: gray;">
        🧠 StockWiseAI Dashboard | Yapay Zeka Destekli Hisse Analizi<br>
        ⚡ Gerçek zamanlı veri | 🤖 AI tahminleri | 📊 Profesyonel analiz
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main() 