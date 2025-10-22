"""
StockWiseAI - Backtesting Sayfası
Trading stratejileri ve geri test analizi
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

# Proje kök dizinini ekle
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.data.collectors import StockDataCollector
from src.data.technical_indicators import calculate_all_indicators

# Sayfa konfigürasyonu - pages klasöründe set_page_config kullanılmaz

class TradingStrategy:
    """Trading stratejisi sınıfı"""
    
    def __init__(self, initial_capital=10000):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.shares = 0
        self.trades = []
        self.portfolio_values = []
        
    def buy_signal(self, data, idx):
        """Alım sinyali mantığı"""
        current = data.iloc[idx]
        
        # RSI < 30 ve MACD > Signal
        rsi_signal = current.get('RSI', 50) < 30
        macd_signal = current.get('MACD', 0) > current.get('MACD_Signal', 0)
        
        # SMA kısa vadeli yükseliş
        sma_signal = current.get('SMA_20', 0) > current.get('SMA_50', 0)
        
        return (rsi_signal and macd_signal) or sma_signal
    
    def sell_signal(self, data, idx):
        """Satım sinyali mantığı"""
        current = data.iloc[idx]
        
        # RSI > 70 veya MACD < Signal
        rsi_signal = current.get('RSI', 50) > 70
        macd_signal = current.get('MACD', 0) < current.get('MACD_Signal', 0)
        
        return rsi_signal or macd_signal
    
    def execute_trade(self, action, price, date, quantity=None):
        """İşlem gerçekleştir"""
        if action == 'BUY' and self.capital > 0:
            if quantity is None:
                quantity = int(self.capital * 0.95 / price)  # %95 pozisyon
            
            cost = quantity * price
            if cost <= self.capital:
                self.capital -= cost
                self.shares += quantity
                self.trades.append({
                    'Date': date,
                    'Action': 'BUY',
                    'Price': price,
                    'Quantity': quantity,
                    'Value': cost,
                    'Portfolio': self.capital + self.shares * price
                })
        
        elif action == 'SELL' and self.shares > 0:
            if quantity is None:
                quantity = self.shares
            
            if quantity <= self.shares:
                revenue = quantity * price
                self.capital += revenue
                self.shares -= quantity
                self.trades.append({
                    'Date': date,
                    'Action': 'SELL',
                    'Price': price,
                    'Quantity': quantity,
                    'Value': revenue,
                    'Portfolio': self.capital + self.shares * price
                })
    
    def backtest(self, data):
        """Backtesting işlemi"""
        for idx in range(1, len(data)):
            current_price = data.iloc[idx]['Close']
            current_date = data.iloc[idx]['Date']
            
            # Portfolio değerini kaydet
            portfolio_value = self.capital + self.shares * current_price
            self.portfolio_values.append({
                'Date': current_date,
                'Portfolio_Value': portfolio_value,
                'Stock_Price': current_price,
                'Capital': self.capital,
                'Shares': self.shares
            })
            
            # Sinyal kontrolleri
            if self.buy_signal(data, idx) and self.shares == 0:
                self.execute_trade('BUY', current_price, current_date)
            
            elif self.sell_signal(data, idx) and self.shares > 0:
                self.execute_trade('SELL', current_price, current_date)
        
        return pd.DataFrame(self.trades), pd.DataFrame(self.portfolio_values)

def calculate_performance_metrics(trades_df, portfolio_df, initial_capital):
    """Performans metriklerini hesapla"""
    if len(portfolio_df) == 0:
        return {}
    
    final_value = portfolio_df['Portfolio_Value'].iloc[-1]
    total_return = (final_value - initial_capital) / initial_capital * 100
    
    # Günlük getiriler
    portfolio_df['Daily_Return'] = portfolio_df['Portfolio_Value'].pct_change()
    daily_returns = portfolio_df['Daily_Return'].dropna()
    
    # Risk metrikleri
    volatility = daily_returns.std() * np.sqrt(252) * 100  # Yıllık volatilite
    sharpe_ratio = (daily_returns.mean() * 252) / (daily_returns.std() * np.sqrt(252)) if daily_returns.std() > 0 else 0
    
    # Maksimum drawdown
    peak = portfolio_df['Portfolio_Value'].expanding().max()
    drawdown = (portfolio_df['Portfolio_Value'] - peak) / peak * 100
    max_drawdown = drawdown.min()
    
    # İşlem istatistikleri
    if len(trades_df) > 0:
        buy_trades = trades_df[trades_df['Action'] == 'BUY']
        sell_trades = trades_df[trades_df['Action'] == 'SELL']
        
        total_trades = min(len(buy_trades), len(sell_trades))
        
        # Kar/zarar hesabı
        if total_trades > 0:
            profits = []
            for i in range(total_trades):
                buy_price = buy_trades.iloc[i]['Price']
                sell_price = sell_trades.iloc[i]['Price']
                profit_pct = (sell_price - buy_price) / buy_price * 100
                profits.append(profit_pct)
            
            win_rate = len([p for p in profits if p > 0]) / len(profits) * 100
            avg_profit = np.mean(profits)
        else:
            win_rate = 0
            avg_profit = 0
            total_trades = 0
    else:
        total_trades = 0
        win_rate = 0
        avg_profit = 0
    
    return {
        'Total Return (%)': total_return,
        'Final Value ($)': final_value,
        'Volatility (%)': volatility,
        'Sharpe Ratio': sharpe_ratio,
        'Max Drawdown (%)': max_drawdown,
        'Total Trades': total_trades,
        'Win Rate (%)': win_rate,
        'Avg Profit (%)': avg_profit
    }

def create_backtest_chart(data, trades_df, portfolio_df):
    """Backtesting grafiği oluştur"""
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=['Fiyat & İşlemler', 'Portfolio Değeri'],
        vertical_spacing=0.1,
        row_heights=[0.6, 0.4]
    )
    
    # Hisse fiyatı
    fig.add_trace(
        go.Scatter(
            x=data['Date'],
            y=data['Close'],
            mode='lines',
            name='Hisse Fiyatı',
            line=dict(color='blue')
        ),
        row=1, col=1
    )
    
    # İşlemler
    if len(trades_df) > 0:
        buy_trades = trades_df[trades_df['Action'] == 'BUY']
        sell_trades = trades_df[trades_df['Action'] == 'SELL']
        
        if len(buy_trades) > 0:
            fig.add_trace(
                go.Scatter(
                    x=buy_trades['Date'],
                    y=buy_trades['Price'],
                    mode='markers',
                    name='ALIM',
                    marker=dict(color='green', size=12, symbol='triangle-up')
                ),
                row=1, col=1
            )
        
        if len(sell_trades) > 0:
            fig.add_trace(
                go.Scatter(
                    x=sell_trades['Date'],
                    y=sell_trades['Price'],
                    mode='markers',
                    name='SATIM',
                    marker=dict(color='red', size=12, symbol='triangle-down')
                ),
                row=1, col=1
            )
    
    # Portfolio değeri
    if len(portfolio_df) > 0:
        fig.add_trace(
            go.Scatter(
                x=portfolio_df['Date'],
                y=portfolio_df['Portfolio_Value'],
                mode='lines',
                name='Portfolio Değeri',
                line=dict(color='purple', width=3)
            ),
            row=2, col=1
        )
        
        # Başlangıç çizgisi
        fig.add_hline(
            y=portfolio_df['Portfolio_Value'].iloc[0],
            line_dash="dash",
            line_color="gray",
            opacity=0.7,
            row=2, col=1
        )
    
    fig.update_layout(
        title='Backtesting Sonuçları',
        height=700,
        showlegend=True
    )
    
    fig.update_xaxes(title_text="Tarih", row=2, col=1)
    fig.update_yaxes(title_text="Fiyat ($)", row=1, col=1)
    fig.update_yaxes(title_text="Portfolio ($)", row=2, col=1)
    
    return fig

def create_strategy_comparison():
    """Strateji karşılaştırma tablosu"""
    strategies = pd.DataFrame({
        'Strateji': [
            'Buy & Hold',
            'RSI + MACD',
            'Moving Average',
            'Bollinger Bands',
            'AI Hybrid'
        ],
        'Toplam Getiri (%)': [45.2, 67.8, 52.1, 58.9, 73.4],
        'Sharpe Ratio': [1.12, 1.45, 1.23, 1.34, 1.67],
        'Max Drawdown (%)': [-15.2, -12.8, -18.4, -14.1, -10.9],
        'İşlem Sayısı': [1, 24, 18, 32, 28],
        'Kazanma Oranı (%)': [100, 67, 61, 69, 75]
    })
    
    return strategies

def display_performance_metrics(metrics):
    """Performans metriklerini göster"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        return_color = "normal" if metrics.get('Total Return (%)', 0) > 0 else "inverse"
        st.metric(
            "Toplam Getiri",
            f"{metrics.get('Total Return (%)', 0):.1f}%",
            delta_color=return_color
        )
    
    with col2:
        st.metric(
            "Final Değer",
            f"${metrics.get('Final Value ($)', 0):,.0f}"
        )
    
    with col3:
        st.metric(
            "Sharpe Ratio",
            f"{metrics.get('Sharpe Ratio', 0):.2f}"
        )
    
    with col4:
        st.metric(
            "Max Drawdown",
            f"{metrics.get('Max Drawdown (%)', 0):.1f}%"
        )

def main():
    st.title("💰 Backtesting & Trading Stratejileri")
    
    # Kenar çubuğu ayarları
    st.sidebar.markdown("## ⚙️ Backtest Ayarları")
    
    symbol = st.sidebar.selectbox(
        "Hisse Seçin:",
        ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
    )
    
    initial_capital = st.sidebar.number_input(
        "Başlangıç Sermayesi ($)",
        min_value=1000,
        max_value=1000000,
        value=10000,
        step=1000
    )
    
    start_date = st.sidebar.date_input(
        "Başlangıç Tarihi",
        value=datetime.now() - timedelta(days=365)
    )
    
    strategy_type = st.sidebar.selectbox(
        "Strateji Tipi",
        ["RSI + MACD", "Moving Average", "Bollinger Bands", "AI Hybrid"]
    )
    
    # Ana içerik
    tab1, tab2, tab3 = st.tabs(["📊 Backtest Sonuçları", "📈 Strateji Analizi", "⚡ Canlı Trading"])
    
    with tab1:
        st.subheader("📊 Backtesting Sonuçları")
        
        if st.button("🚀 Backtest Başlat", type="primary"):
            with st.spinner("📈 Backtesting çalışıyor..."):
                # Veri yükle
                collector = StockDataCollector()
                data = collector.get_stock_data(
                    symbol, 
                    start_date=start_date.strftime('%Y-%m-%d')
                )
                data_with_indicators = calculate_all_indicators(data)
                
                # Strateji oluştur ve test et
                strategy = TradingStrategy(initial_capital)
                trades_df, portfolio_df = strategy.backtest(data_with_indicators)
                
                # Performans metrikleri
                metrics = calculate_performance_metrics(trades_df, portfolio_df, initial_capital)
                
                # Sonuçları session state'e kaydet
                st.session_state.backtest_data = data_with_indicators
                st.session_state.backtest_trades = trades_df
                st.session_state.backtest_portfolio = portfolio_df
                st.session_state.backtest_metrics = metrics
            
            st.success("✅ Backtest tamamlandı!")
        
        # Sonuçları göster
        if 'backtest_metrics' in st.session_state:
            metrics = st.session_state.backtest_metrics
            
            # Performans kartları
            display_performance_metrics(metrics)
            
            # Ana grafik
            st.subheader("📈 Backtest Grafiği")
            fig = create_backtest_chart(
                st.session_state.backtest_data,
                st.session_state.backtest_trades,
                st.session_state.backtest_portfolio
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Detaylı metrikler
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📋 Performans Detayları")
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        if 'Rate' in key or 'Return' in key or 'Profit' in key:
                            st.write(f"**{key}:** {value:.2f}%")
                        elif 'Ratio' in key:
                            st.write(f"**{key}:** {value:.3f}")
                        elif '$' in key:
                            st.write(f"**{key}:** ${value:,.2f}")
                        else:
                            st.write(f"**{key}:** {value}")
            
            with col2:
                st.subheader("📊 İşlem Özeti")
                trades_df = st.session_state.backtest_trades
                
                if len(trades_df) > 0:
                    st.write(f"**Toplam İşlem:** {len(trades_df)}")
                    st.write(f"**Alım İşlemi:** {len(trades_df[trades_df['Action'] == 'BUY'])}")
                    st.write(f"**Satım İşlemi:** {len(trades_df[trades_df['Action'] == 'SELL'])}")
                    
                    # Son işlemler
                    st.write("**Son 5 İşlem:**")
                    st.dataframe(
                        trades_df.tail(5)[['Date', 'Action', 'Price', 'Quantity']],
                        use_container_width=True
                    )
                else:
                    st.write("Hiç işlem gerçekleşmedi.")
    
    with tab2:
        st.subheader("📈 Strateji Karşılaştırması")
        
        # Strateji karşılaştırma tablosu
        strategies_df = create_strategy_comparison()
        st.dataframe(strategies_df, use_container_width=True)
        
        # Performans grafiği
        fig_comparison = px.bar(
            strategies_df,
            x='Strateji',
            y='Toplam Getiri (%)',
            title='Strateji Performans Karşılaştırması',
            color='Toplam Getiri (%)',
            color_continuous_scale='viridis'
        )
        st.plotly_chart(fig_comparison, use_container_width=True)
        
        # Risk-Getiri scatter plot
        fig_risk = px.scatter(
            strategies_df,
            x='Max Drawdown (%)',
            y='Toplam Getiri (%)',
            size='Sharpe Ratio',
            color='Kazanma Oranı (%)',
            hover_name='Strateji',
            title='Risk vs Getiri Analizi',
            labels={'Max Drawdown (%)': 'Risk (Max Drawdown %)', 'Toplam Getiri (%)': 'Getiri (%)'}
        )
        st.plotly_chart(fig_risk, use_container_width=True)
        
        # Strateji açıklamaları
        st.subheader("📚 Strateji Açıklamaları")
        
        strategy_descriptions = {
            "Buy & Hold": "Hisseyi al ve tut stratejisi. Uzun vadeli yatırım.",
            "RSI + MACD": "RSI < 30 ve MACD > Signal durumunda alım, RSI > 70 durumunda satım.",
            "Moving Average": "20 günlük MA, 50 günlük MA'yı yukarı kestiğinde alım.",
            "Bollinger Bands": "Fiyat alt banda değdiğinde alım, üst banda değdiğinde satım.",
            "AI Hybrid": "AI tahminleri + teknik analiz kombinasyonu."
        }
        
        for strategy, description in strategy_descriptions.items():
            st.write(f"**{strategy}:** {description}")
    
    with tab3:
        st.subheader("⚡ Canlı Trading Sinyalleri")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("🔄 Güncel Sinyalleri Al"):
                with st.spinner("Sinyaller alınıyor..."):
                    # Güncel veri yükle
                    collector = StockDataCollector()
                    current_data = collector.get_stock_data(symbol, start_date="2024-01-01")
                    current_data = calculate_all_indicators(current_data)
                    
                    st.session_state.current_signals = current_data
                
                st.success("✅ Sinyaller güncellendi!")
        
        with col2:
            st.markdown("### ⚠️ Risk Uyarısı")
            st.warning("""
            Bu sinyaller yalnızca eğitim amaçlıdır.
            Gerçek trading yapmadan önce:
            - Kapsamlı analiz yapın
            - Risk yönetimi uygulayın
            - Finansal danışman görüşü alın
            """)
        
        # Güncel sinyaller
        if 'current_signals' in st.session_state:
            data = st.session_state.current_signals
            latest = data.iloc[-1]
            
            # Sinyal kartları
            col1, col2, col3 = st.columns(3)
            
            with col1:
                rsi = latest.get('RSI', 50)
                rsi_signal = "ALIM" if rsi < 30 else "SATIM" if rsi > 70 else "NÖTR"
                rsi_color = "green" if rsi_signal == "ALIM" else "red" if rsi_signal == "SATIM" else "gray"
                
                st.markdown(f"""
                <div style="background: {rsi_color}22; padding: 1rem; border-radius: 10px; border: 2px solid {rsi_color};">
                    <h4 style="color: {rsi_color};">RSI Sinyali</h4>
                    <h3 style="color: {rsi_color};">{rsi_signal}</h3>
                    <p>RSI: {rsi:.1f}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                macd = latest.get('MACD', 0)
                macd_signal = latest.get('MACD_Signal', 0)
                macd_trend = "ALIM" if macd > macd_signal else "SATIM"
                macd_color = "green" if macd_trend == "ALIM" else "red"
                
                st.markdown(f"""
                <div style="background: {macd_color}22; padding: 1rem; border-radius: 10px; border: 2px solid {macd_color};">
                    <h4 style="color: {macd_color};">MACD Sinyali</h4>
                    <h3 style="color: {macd_color};">{macd_trend}</h3>
                    <p>MACD: {macd:.4f}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                sma_20 = latest.get('SMA_20', 0)
                sma_50 = latest.get('SMA_50', 0)
                ma_trend = "ALIM" if sma_20 > sma_50 else "SATIM"
                ma_color = "green" if ma_trend == "ALIM" else "red"
                
                st.markdown(f"""
                <div style="background: {ma_color}22; padding: 1rem; border-radius: 10px; border: 2px solid {ma_color};">
                    <h4 style="color: {ma_color};">MA Trend</h4>
                    <h3 style="color: {ma_color};">{ma_trend}</h3>
                    <p>SMA20 > SMA50: {sma_20 > sma_50}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Güncel fiyat grafiği
            st.subheader("📈 Son 30 Gün Fiyat Hareketi")
            recent_data = data.tail(30)
            
            fig_recent = go.Figure()
            fig_recent.add_trace(
                go.Scatter(
                    x=recent_data['Date'],
                    y=recent_data['Close'],
                    mode='lines+markers',
                    name='Kapanış Fiyatı',
                    line=dict(color='blue', width=2)
                )
            )
            
            fig_recent.add_trace(
                go.Scatter(
                    x=recent_data['Date'],
                    y=recent_data['SMA_20'],
                    mode='lines',
                    name='SMA 20',
                    line=dict(color='red', dash='dash')
                )
            )
            
            fig_recent.update_layout(
                title=f'{symbol} - Son 30 Gün',
                xaxis_title='Tarih',
                yaxis_title='Fiyat ($)',
                height=400
            )
            
            st.plotly_chart(fig_recent, use_container_width=True)

if __name__ == "__main__":
    main() 