"""
StockWiseAI - Veri Analizi Sayfası
Detaylı hisse senedi veri analizi ve görselleştirme
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Proje kök dizinini ekle
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.data.collectors import StockDataCollector
from src.data.technical_indicators import calculate_all_indicators

# Sayfa konfigürasyonu - pages klasöründe set_page_config kullanılmaz

def correlation_heatmap(data):
    """Korelasyon ısı haritası"""
    # Sayısal sütunları seç
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    corr_data = data[numeric_cols].corr()
    
    fig = px.imshow(
        corr_data,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Teknik Göstergeler Korelasyon Matrisi"
    )
    
    fig.update_layout(height=600)
    return fig

def volume_analysis(data):
    """Hacim analizi"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            'Günlük Hacim Trendi',
            'Fiyat-Hacim İlişkisi', 
            'Hacim Dağılımı',
            'Ortalama Hacim Karşılaştırması'
        ]
    )
    
    # Hacim trendi
    fig.add_trace(
        go.Scatter(
            x=data['Date'],
            y=data['Volume'],
            mode='lines',
            name='Hacim',
            line=dict(color='orange')
        ),
        row=1, col=1
    )
    
    # Fiyat-Hacim scatter
    fig.add_trace(
        go.Scatter(
            x=data['Volume'],
            y=data['Close'],
            mode='markers',
            name='Fiyat vs Hacim',
            marker=dict(color='blue', size=5, opacity=0.6)
        ),
        row=1, col=2
    )
    
    # Hacim dağılımı
    fig.add_trace(
        go.Histogram(
            x=data['Volume'],
            nbinsx=30,
            name='Hacim Dağılımı',
            marker_color='green',
            opacity=0.7
        ),
        row=2, col=1
    )
    
    # Moving average hacim
    data['Volume_MA_20'] = data['Volume'].rolling(20).mean()
    fig.add_trace(
        go.Scatter(
            x=data['Date'],
            y=data['Volume'],
            mode='lines',
            name='Günlük Hacim',
            line=dict(color='lightblue', width=1)
        ),
        row=2, col=2
    )
    
    fig.add_trace(
        go.Scatter(
            x=data['Date'],
            y=data['Volume_MA_20'],
            mode='lines',
            name='20-Günlük Ortalama',
            line=dict(color='red', width=2)
        ),
        row=2, col=2
    )
    
    fig.update_layout(height=800, showlegend=True)
    return fig

def volatility_analysis(data):
    """Volatilite analizi"""
    # Volatiliteyi hesapla
    data['Returns'] = data['Close'].pct_change()
    data['Volatility_20'] = data['Returns'].rolling(20).std() * np.sqrt(252) * 100
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=['Fiyat ve Volatilite', 'Günlük Getiri Dağılımı'],
        vertical_spacing=0.1
    )
    
    # Fiyat ve volatilite
    fig.add_trace(
        go.Scatter(
            x=data['Date'],
            y=data['Close'],
            mode='lines',
            name='Fiyat',
            yaxis='y',
            line=dict(color='blue')
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=data['Date'],
            y=data['Volatility_20'],
            mode='lines',
            name='Volatilite (%)',
            yaxis='y2',
            line=dict(color='red')
        ),
        row=1, col=1
    )
    
    # Getiri dağılımı
    fig.add_trace(
        go.Histogram(
            x=data['Returns'].dropna() * 100,
            nbinsx=50,
            name='Günlük Getiri (%)',
            marker_color='purple',
            opacity=0.7
        ),
        row=2, col=1
    )
    
    # İkinci y ekseni ekle
    fig.update_layout(
        yaxis2=dict(
            title='Volatilite (%)',
            overlaying='y',
            side='right',
            color='red'
        ),
        height=600
    )
    
    return fig

def main():
    st.title("📊 Detaylı Veri Analizi")
    
    # Hisse seçimi
    col1, col2 = st.columns([1, 3])
    
    with col1:
        symbol = st.selectbox(
            "Hisse Seçin:",
            ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "NVDA"]
        )
        
        if st.button("🔄 Veri Yükle", type="primary"):
            with st.spinner("Veri yükleniyor..."):
                collector = StockDataCollector()
                data = collector.get_stock_data(symbol, start_date="2023-01-01")
                data_with_indicators = calculate_all_indicators(data)
                st.session_state.analysis_data = data_with_indicators
                st.success("Veri yüklendi!")
    
    if 'analysis_data' in st.session_state:
        data = st.session_state.analysis_data
        
        # Özet istatistikler
        st.subheader("📈 Özet İstatistikler")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Toplam Gün", len(data))
        with col2:
            returns = data['Close'].pct_change().dropna()
            st.metric("Ortalama Getiri", f"{returns.mean()*100:.2f}%")
        with col3:
            st.metric("Volatilite", f"{returns.std()*np.sqrt(252)*100:.1f}%")
        with col4:
            sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
            st.metric("Sharpe Ratio", f"{sharpe:.2f}")
        
        # Tabs için analiz
        tab1, tab2, tab3 = st.tabs(["🔗 Korelasyon", "📊 Hacim Analizi", "📈 Volatilite"])
        
        with tab1:
            st.subheader("Teknik Göstergeler Korelasyonu")
            corr_fig = correlation_heatmap(data)
            st.plotly_chart(corr_fig, use_container_width=True)
            
            # En yüksek korelasyonlar
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            corr_matrix = data[numeric_cols].corr()
            
            # Close ile en yüksek korelasyonlu göstergeler
            close_corr = corr_matrix['Close'].abs().sort_values(ascending=False)
            
            st.write("**Close fiyatı ile en yüksek korelasyonlu göstergeler:**")
            for indicator, corr_val in close_corr.head(10).items():
                if indicator != 'Close':
                    st.write(f"• {indicator}: {corr_val:.3f}")
        
        with tab2:
            st.subheader("Hacim Analizi")
            vol_fig = volume_analysis(data)
            st.plotly_chart(vol_fig, use_container_width=True)
            
            # Hacim istatistikleri
            st.write("**Hacim İstatistikleri:**")
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"• Ortalama günlük hacim: {data['Volume'].mean():,.0f}")
                st.write(f"• Maksimum hacim: {data['Volume'].max():,.0f}")
            with col2:
                st.write(f"• Minimum hacim: {data['Volume'].min():,.0f}")
                st.write(f"• Standart sapma: {data['Volume'].std():,.0f}")
        
        with tab3:
            st.subheader("Volatilite Analizi")
            vol_fig = volatility_analysis(data)
            st.plotly_chart(vol_fig, use_container_width=True)
            
            # Risk metrikleri
            returns = data['Close'].pct_change().dropna()
            st.write("**Risk Metrikleri:**")
            col1, col2 = st.columns(2)
            with col1:
                var_95 = np.percentile(returns, 5)
                st.write(f"• VaR (95%): {var_95*100:.2f}%")
                st.write(f"• Maksimum kayıp: {returns.min()*100:.2f}%")
            with col2:
                st.write(f"• Maksimum kazanç: {returns.max()*100:.2f}%")
                skewness = returns.skew()
                st.write(f"• Skewness: {skewness:.3f}")

if __name__ == "__main__":
    main() 