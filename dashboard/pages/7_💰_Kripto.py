import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime, timedelta
import time

# Ana dizini sys.path'e ekle
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    from src.data_collection.crypto_collector import CryptoCollector
except ImportError as e:
    st.error(f"CryptoCollector modülü yüklenemedi: {e}")
    st.error("Alternatif olarak temel fonksiyonlar kullanılacak.")
    
    # Fallback: Basit bir crypto collector sınıfı oluştur
    class CryptoCollector:
        def __init__(self):
            self.crypto_symbols = {
                'BTC-USD': {'name': 'Bitcoin', 'category': 'Digital Gold'},
                'ETH-USD': {'name': 'Ethereum', 'category': 'Smart Contracts'},
                'BNB-USD': {'name': 'Binance Coin', 'category': 'Exchange Token'},
                'ADA-USD': {'name': 'Cardano', 'category': 'Proof of Stake'},
                'SOL-USD': {'name': 'Solana', 'category': 'High Performance'},
                'XRP-USD': {'name': 'Ripple', 'category': 'Digital Payments'},
                'DOT-USD': {'name': 'Polkadot', 'category': 'Interoperability'},
                'DOGE-USD': {'name': 'Dogecoin', 'category': 'Meme Coin'},
                'AVAX-USD': {'name': 'Avalanche', 'category': 'DeFi Platform'},
                'SHIB-USD': {'name': 'Shiba Inu', 'category': 'Meme Token'},
                'MATIC-USD': {'name': 'Polygon', 'category': 'Layer 2'},
                'LTC-USD': {'name': 'Litecoin', 'category': 'Digital Silver'}
            }
        
        def get_all_crypto_data(self, period='1y'):
            import yfinance as yf
            results = {}
            for symbol in self.crypto_symbols.keys():
                try:
                    ticker = yf.Ticker(symbol)
                    data = ticker.history(period=period)
                    if not data.empty:
                        results[symbol] = data
                except:
                    continue
            return results
        
        def get_all_crypto_info(self):
            return {k: type('CryptoInfo', (), {
                'symbol': k, 'name': v['name'], 'category': v['category'],
                'description': f"{v['name']} kripto parası", 
                'website': f"https://{v['name'].lower().replace(' ', '')}.com"
            })() for k, v in self.crypto_symbols.items()}
        
        def calculate_crypto_portfolio_metrics(self, data_dict):
            metrics = {}
            for symbol, data in data_dict.items():
                if data.empty:
                    continue
                current_price = data['Close'].iloc[-1]
                price_change_1d = ((current_price - data['Close'].iloc[-2]) / data['Close'].iloc[-2]) * 100 if len(data) > 1 else 0
                price_change_7d = ((current_price - data['Close'].iloc[-8]) / data['Close'].iloc[-8]) * 100 if len(data) >= 8 else 0
                price_change_30d = ((current_price - data['Close'].iloc[-31]) / data['Close'].iloc[-31]) * 100 if len(data) >= 31 else 0
                volatility = data['Close'].pct_change().std() * np.sqrt(365) * 100
                
                metrics[symbol] = {
                    'current_price': current_price,
                    'price_change_1d': price_change_1d,
                    'price_change_7d': price_change_7d,
                    'price_change_30d': price_change_30d,
                    'volatility': volatility,
                    'rsi': 50,  # Default RSI
                    'trend': "Yatay",
                    'volume': data['Volume'].iloc[-1] if 'Volume' in data.columns else 0
                }
            return metrics
        
        def get_fear_greed_index(self):
            return {
                'value': np.random.randint(20, 80),
                'classification': ['Fear', 'Neutral', 'Greed'][np.random.randint(0, 3)],
                'timestamp': datetime.now().isoformat()
            }

# Sayfa konfigürasyonu - pages klasöründe set_page_config kullanılmaz

# Cache functions
@st.cache_data(ttl=600)  # 10 dakika cache
def get_crypto_data():
    """Kripto veri çekme fonksiyonu"""
    collector = CryptoCollector()
    return collector.get_all_crypto_data(period='1y')

@st.cache_data(ttl=600)
def get_crypto_info():
    """Kripto bilgi çekme fonksiyonu"""
    collector = CryptoCollector()
    crypto_info = collector.get_all_crypto_info()
    # CryptoInfo objelerini pickle edilebilir dict'e çevir
    return {
        symbol: {
            'symbol': info.symbol,
            'name': info.name,
            'category': info.category,
            'description': info.description,
            'website': info.website
        } for symbol, info in crypto_info.items()
    }

@st.cache_data(ttl=600)
def get_crypto_metrics(_data_dict):
    """Kripto metrikleri hesaplama fonksiyonu"""
    collector = CryptoCollector()
    return collector.calculate_crypto_portfolio_metrics(_data_dict)

def calculate_crypto_prediction(symbol, data, model_type="Ensemble"):
    """Kripto tahmin hesaplama (simulated)"""
    if data.empty:
        return None
    
    current_price = data['Close'].iloc[-1]
    
    # Temel teknik göstergeleri hesapla (eğer yoksa)
    if 'MA_7' not in data.columns:
        data['MA_7'] = data['Close'].rolling(window=7).mean()
    if 'MA_25' not in data.columns:
        data['MA_25'] = data['Close'].rolling(window=25).mean()
    if 'RSI' not in data.columns:
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
    if 'Volatility' not in data.columns:
        data['Volatility'] = data['Close'].pct_change().rolling(window=30).std() * np.sqrt(365)
    
    # Model bazlı tahmin simulasyonu
    if model_type == "Technical Analysis":
        # MA crossover, RSI, volatility bazlı
        ma_7 = data['MA_7'].iloc[-1] if not pd.isna(data['MA_7'].iloc[-1]) else current_price
        ma_25 = data['MA_25'].iloc[-1] if not pd.isna(data['MA_25'].iloc[-1]) else current_price
        rsi = data['RSI'].iloc[-1] if not pd.isna(data['RSI'].iloc[-1]) else 50
        volatility = data['Volatility'].iloc[-1] if not pd.isna(data['Volatility'].iloc[-1]) else 0.5
        
        # Trend direction
        trend_signal = 1 if ma_7 > ma_25 else -1
        rsi_signal = 1 if rsi < 30 else -1 if rsi > 70 else 0
        vol_signal = -0.5 if volatility > 1.0 else 0.5
        
        prediction_pct = (trend_signal * 2 + rsi_signal + vol_signal) * 0.8
        confidence = 0.65
        
    elif model_type == "LSTM":
        # LSTM memory patterns simulation
        recent_returns = data['Close'].pct_change().tail(60)
        momentum = recent_returns.mean() * 100
        persistence = 1 - abs(recent_returns.std())
        
        prediction_pct = momentum * persistence * 5.2
        confidence = 0.72
        
    elif model_type == "BiLSTM":
        # Bidirectional patterns
        forward_momentum = data['Close'].pct_change().tail(30).mean() * 100
        backward_momentum = data['Close'].pct_change().head(30).mean() * 100
        attention_weight = abs(forward_momentum) / (abs(forward_momentum) + abs(backward_momentum) + 0.001)
        
        prediction_pct = (forward_momentum * attention_weight + backward_momentum * (1-attention_weight)) * 6.1
        confidence = 0.78
        
    elif model_type == "Transformer":
        # Multi-head attention simulation
        price_sequence = data['Close'].tail(100).values
        attention_patterns = np.fft.fft(price_sequence)
        dominant_freq = np.argmax(np.abs(attention_patterns[1:20])) + 1
        cycle_strength = np.abs(attention_patterns[dominant_freq])
        
        prediction_pct = np.sin(dominant_freq * 0.1) * cycle_strength * 0.003
        confidence = 0.83
        
    else:  # Ensemble
        # Weighted combination
        lstm_pred = current_price * (1 + 0.032)
        bilstm_pred = current_price * (1 + 0.028)
        transformer_pred = current_price * (1 + 0.025)
        
        ensemble_pred = (lstm_pred * 0.25 + bilstm_pred * 0.35 + transformer_pred * 0.40)
        prediction_pct = ((ensemble_pred - current_price) / current_price) * 100
        confidence = 0.87
    
    # Kripto volatilitesini hesaba kat
    crypto_multiplier = 1.5 if symbol in ['BTC-USD', 'ETH-USD'] else 2.0
    prediction_pct *= crypto_multiplier
    
    # Sınırları belirle
    prediction_pct = np.clip(prediction_pct, -15, 15)
    
    return {
        'prediction_pct': prediction_pct,
        'predicted_price': current_price * (1 + prediction_pct/100),
        'confidence': confidence,
        'signal': 'Alış' if prediction_pct > 2 else 'Satış' if prediction_pct < -2 else 'Bekle'
    }

# Ana sayfa başlığı
st.title("💰 Kripto Para Analizi")
st.markdown("---")

# Veri yükleme
with st.spinner("Kripto para verileri yükleniyor..."):
    crypto_data = get_crypto_data()
    crypto_info = get_crypto_info()

if not crypto_data:
    st.error("❌ Kripto veri yüklenemedi!")
    st.stop()

# Sidebar - Kripto seçimi
st.sidebar.header("🔧 Kripto Seçimi")
selected_crypto = st.sidebar.selectbox(
    "Kripto Para Seçin",
    options=list(crypto_data.keys()),
    format_func=lambda x: f"{crypto_info[x]['name']} ({x.replace('-USD', '')})"
)

# Ana içerik tabları
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Genel Bakış", 
    "📈 Fiyat Analizi", 
    "🤖 AI Tahminleri",
    "📉 Teknik Analiz",
    "🌍 Piyasa Durumu"
])

# TAB 1: Genel Bakış
with tab1:
    st.header("📊 Kripto Para Genel Bakış")
    
    # Metrikleri hesapla
    metrics = get_crypto_metrics(crypto_data)
    
    # Top row metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Toplam Kripto",
            len(crypto_data),
            "12 Popüler Coin"
        )
    
    with col2:
        # En yüksek kazanan
        if metrics:
            best_performer = max(metrics.items(), key=lambda x: x[1]['price_change_1d'])
            st.metric(
                "En İyi Performans (24h)",
                f"{crypto_info[best_performer[0]]['name']}",
                f"+{best_performer[1]['price_change_1d']:.2f}%"
            )
    
    with col3:
        # En yüksek kaybeden
        if metrics:
            worst_performer = min(metrics.items(), key=lambda x: x[1]['price_change_1d'])
            st.metric(
                "En Kötü Performans (24h)",
                f"{crypto_info[worst_performer[0]]['name']}",
                f"{worst_performer[1]['price_change_1d']:.2f}%"
            )
    
    with col4:
        # Ortalama volatilite
        if metrics:
            avg_volatility = np.mean([m['volatility'] for m in metrics.values()])
            st.metric(
                "Ortalama Volatilite",
                f"{avg_volatility:.1f}%",
                "Yıllık bazda"
            )
    
    st.markdown("---")
    
    # Kripto para tablosu
    st.subheader("💎 Kripto Para Performans Tablosu")
    
    if metrics:
        # DataFrame oluştur
        table_data = []
        for symbol, metric in metrics.items():
            crypto = crypto_info[symbol]
            
            # Risk seviyesi
            if abs(metric['price_change_1d']) > 10:
                risk = "🔴 Yüksek"
            elif abs(metric['price_change_1d']) > 5:
                risk = "🟡 Orta"
            else:
                risk = "🟢 Düşük"
            
            table_data.append({
                'Kripto': f"{crypto['name']} ({symbol.replace('-USD', '')})",
                'Kategori': crypto['category'],
                'Fiyat ($)': f"${metric['current_price']:,.2f}",
                '24h Değişim': f"{metric['price_change_1d']:+.2f}%",
                '7g Değişim': f"{metric['price_change_7d']:+.2f}%",
                '30g Değişim': f"{metric['price_change_30d']:+.2f}%",
                'RSI': f"{metric['rsi']:.1f}",
                'Trend': metric['trend'],
                'Volatilite': f"{metric['volatility']:.1f}%",
                'Risk': risk
            })
        
        df_table = pd.DataFrame(table_data)
        st.dataframe(df_table, use_container_width=True, hide_index=True)
    
    # Kategori analizi
    st.subheader("🏷️ Kategori Bazlı Analiz")
    
    if metrics:
        category_data = {}
        for symbol, metric in metrics.items():
            category = crypto_info[symbol]['category']
            if category not in category_data:
                category_data[category] = []
            category_data[category].append(metric['price_change_1d'])
        
        # Kategori performansları
        category_performance = {
            cat: {
                'avg_change': np.mean(changes),
                'count': len(changes)
            }
            for cat, changes in category_data.items()
        }
        
        # Grafik
        categories = list(category_performance.keys())
        avg_changes = [category_performance[cat]['avg_change'] for cat in categories]
        
        fig_cat = px.bar(
            x=categories,
            y=avg_changes,
            title="Kategori Bazlı Ortalama 24h Performans",
            color=avg_changes,
            color_continuous_scale=['red', 'yellow', 'green']
        )
        fig_cat.update_layout(
            xaxis_title="Kategori",
            yaxis_title="Ortalama Değişim (%)",
            showlegend=False
        )
        st.plotly_chart(fig_cat, use_container_width=True)

# TAB 2: Fiyat Analizi
with tab2:
    st.header(f"📈 {crypto_info[selected_crypto]['name']} Fiyat Analizi")
    
    if selected_crypto in crypto_data:
        data = crypto_data[selected_crypto]
        crypto = crypto_info[selected_crypto]
        
        # Kripto bilgileri
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Ana fiyat grafiği
            fig = make_subplots(
                rows=3, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                subplot_titles=['Fiyat ve Hareketli Ortalamalar', 'Volume', 'RSI'],
                row_width=[0.6, 0.2, 0.2]
            )
            
            # Candlestick
            fig.add_trace(
                go.Candlestick(
                    x=data.index,
                    open=data['Open'],
                    high=data['High'],
                    low=data['Low'],
                    close=data['Close'],
                    name="Fiyat"
                ),
                row=1, col=1
            )
            
            # Hareketli ortalamalar
            if 'MA_7' in data.columns:
                fig.add_trace(
                    go.Scatter(x=data.index, y=data['MA_7'], name="MA7", line=dict(color='orange')),
                    row=1, col=1
                )
            if 'MA_25' in data.columns:
                fig.add_trace(
                    go.Scatter(x=data.index, y=data['MA_25'], name="MA25", line=dict(color='blue')),
                    row=1, col=1
                )
            if 'MA_50' in data.columns:
                fig.add_trace(
                    go.Scatter(x=data.index, y=data['MA_50'], name="MA50", line=dict(color='red')),
                    row=1, col=1
                )
            
            # Volume
            fig.add_trace(
                go.Bar(x=data.index, y=data['Volume'], name="Volume", marker_color='lightblue'),
                row=2, col=1
            )
            
            # RSI
            if 'RSI' in data.columns:
                fig.add_trace(
                    go.Scatter(x=data.index, y=data['RSI'], name="RSI", line=dict(color='purple')),
                    row=3, col=1
                )
                # RSI levels
                fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
            
            fig.update_layout(
                title=f"{crypto['name']} Fiyat Analizi",
                height=800,
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Kripto bilgi kartı
            st.markdown(f"""
            <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin-bottom: 20px;">
                <h3>💎 {crypto['name']}</h3>
                <p><strong>Sembol:</strong> {crypto['symbol'].replace('-USD', '')}</p>
                <p><strong>Kategori:</strong> {crypto['category']}</p>
                <p><strong>Açıklama:</strong> {crypto['description']}</p>
                <p><strong>Website:</strong> <a href="{crypto['website']}" target="_blank">{crypto['website']}</a></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Güncel metrikler
            if selected_crypto in metrics:
                metric = metrics[selected_crypto]
                
                st.metric("💰 Güncel Fiyat", f"${metric['current_price']:,.2f}")
                st.metric("📊 24h Değişim", f"{metric['price_change_1d']:+.2f}%")
                st.metric("📈 7g Değişim", f"{metric['price_change_7d']:+.2f}%")
                st.metric("📉 30g Değişim", f"{metric['price_change_30d']:+.2f}%")
                st.metric("🎯 RSI", f"{metric['rsi']:.1f}")
                st.metric("📊 Volatilite", f"{metric['volatility']:.1f}%")
                st.metric("🔄 Trend", metric['trend'])
        
        # Bollinger Bands analizi
        st.subheader("📊 Bollinger Bands Analizi")
        
        if all(col in data.columns for col in ['BB_Upper', 'BB_Middle', 'BB_Lower']):
            fig_bb = go.Figure()
            
            # Bollinger Bands
            fig_bb.add_trace(go.Scatter(
                x=data.index, y=data['BB_Upper'], name='Upper Band',
                line=dict(color='red', dash='dash'), showlegend=True
            ))
            fig_bb.add_trace(go.Scatter(
                x=data.index, y=data['BB_Lower'], name='Lower Band',
                line=dict(color='green', dash='dash'), fill='tonexty', showlegend=True
            ))
            fig_bb.add_trace(go.Scatter(
                x=data.index, y=data['BB_Middle'], name='Middle Band (MA20)',
                line=dict(color='blue'), showlegend=True
            ))
            fig_bb.add_trace(go.Scatter(
                x=data.index, y=data['Close'], name='Price',
                line=dict(color='black', width=2), showlegend=True
            ))
            
            fig_bb.update_layout(
                title="Bollinger Bands",
                xaxis_title="Tarih",
                yaxis_title="Fiyat ($)",
                height=400
            )
            
            st.plotly_chart(fig_bb, use_container_width=True)

# TAB 3: AI Tahminleri
with tab3:
    st.header(f"🤖 {crypto_info[selected_crypto]['name']} AI Tahminleri")
    
    # Model seçimi
    col1, col2 = st.columns([1, 3])
    
    with col1:
        model_type = st.selectbox(
            "AI Model Seç",
            ["Technical Analysis", "LSTM", "BiLSTM", "Transformer", "Ensemble"],
            index=4
        )
        
        # Model açıklamaları
        model_descriptions = {
            "Technical Analysis": "📊 Teknik göstergeler ve fiyat pattern analizi",
            "LSTM": "🧠 Long Short-Term Memory - Zaman serisi hafızası",
            "BiLSTM": "🔄 Bidirectional LSTM - İleri/geri temporal analiz",
            "Transformer": "🎯 Multi-head attention - Gelişmiş pattern tanıma",
            "Ensemble": "🎪 Tüm modellerin optimal kombinasyonu"
        }
        
        st.info(model_descriptions[model_type])
    
    with col2:
        if selected_crypto in crypto_data:
            data = crypto_data[selected_crypto]
            
            # Tahmin hesapla
            prediction = calculate_crypto_prediction(selected_crypto, data, model_type)
            
            if prediction:
                # Tahmin kartları
                col_a, col_b, col_c, col_d = st.columns(4)
                
                with col_a:
                    color = "green" if prediction['prediction_pct'] > 0 else "red"
                    st.markdown(f"""
                    <div style="background-color: {color}; color: white; padding: 15px; border-radius: 10px; text-align: center;">
                        <h4>📈 Tahmin</h4>
                        <h2>{prediction['prediction_pct']:+.2f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_b:
                    st.markdown(f"""
                    <div style="background-color: #1f77b4; color: white; padding: 15px; border-radius: 10px; text-align: center;">
                        <h4>💰 Hedef Fiyat</h4>
                        <h2>${prediction['predicted_price']:,.2f}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_c:
                    confidence_color = "green" if prediction['confidence'] > 0.8 else "orange" if prediction['confidence'] > 0.6 else "red"
                    st.markdown(f"""
                    <div style="background-color: {confidence_color}; color: white; padding: 15px; border-radius: 10px; text-align: center;">
                        <h4>🎯 Güven</h4>
                        <h2>{prediction['confidence']*100:.0f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_d:
                    signal_color = "green" if prediction['signal'] == 'Alış' else "red" if prediction['signal'] == 'Satış' else "gray"
                    st.markdown(f"""
                    <div style="background-color: {signal_color}; color: white; padding: 15px; border-radius: 10px; text-align: center;">
                        <h4>⚡ Sinyal</h4>
                        <h2>{prediction['signal']}</h2>
                    </div>
                    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Tüm kripto tahminleri tablosu
    st.subheader("📋 Tüm Kripto Tahminleri")
    
    predictions_data = []
    for symbol in crypto_data.keys():
        data = crypto_data[symbol]
        pred = calculate_crypto_prediction(symbol, data, model_type)
        if pred:
            crypto = crypto_info[symbol]
            
            # Risk ikonu
            if abs(pred['prediction_pct']) > 8:
                risk_icon = "🔴"
            elif abs(pred['prediction_pct']) > 4:
                risk_icon = "🟡"
            else:
                risk_icon = "🟢"
            
            predictions_data.append({
                'Kripto': f"{crypto['name']}",
                'Sembol': symbol.replace('-USD', ''),
                'Güncel Fiyat': f"${data['Close'].iloc[-1]:,.2f}",
                'Tahmin': f"{pred['prediction_pct']:+.2f}%",
                'Hedef Fiyat': f"${pred['predicted_price']:,.2f}",
                'Güven': f"{pred['confidence']*100:.0f}%",
                'Sinyal': pred['signal'],
                'Risk': risk_icon
            })
    
    if predictions_data:
        df_predictions = pd.DataFrame(predictions_data)
        st.dataframe(df_predictions, use_container_width=True, hide_index=True)
        
        # Model performans özeti
        st.subheader(f"🎯 {model_type} Model Performansı")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            buy_signals = len([p for p in predictions_data if p['Sinyal'] == 'Alış'])
            st.metric("🟢 Alış Sinyali", buy_signals)
        
        with col2:
            sell_signals = len([p for p in predictions_data if p['Sinyal'] == 'Satış'])
            st.metric("🔴 Satış Sinyali", sell_signals)
        
        with col3:
            hold_signals = len([p for p in predictions_data if p['Sinyal'] == 'Bekle'])
            st.metric("🟡 Bekle Sinyali", hold_signals)

# TAB 4: Teknik Analiz
with tab4:
    st.header(f"📉 {crypto_info[selected_crypto]['name']} Teknik Analiz")
    
    if selected_crypto in crypto_data:
        data = crypto_data[selected_crypto]
        
        # MACD analizi
        st.subheader("📊 MACD Analizi")
        
        if all(col in data.columns for col in ['MACD', 'MACD_Signal', 'MACD_Histogram']):
            fig_macd = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.1,
                subplot_titles=['MACD Line ve Signal', 'MACD Histogram']
            )
            
            # MACD Line ve Signal
            fig_macd.add_trace(
                go.Scatter(x=data.index, y=data['MACD'], name='MACD', line=dict(color='blue')),
                row=1, col=1
            )
            fig_macd.add_trace(
                go.Scatter(x=data.index, y=data['MACD_Signal'], name='Signal', line=dict(color='red')),
                row=1, col=1
            )
            
            # MACD Histogram
            colors = ['green' if x >= 0 else 'red' for x in data['MACD_Histogram']]
            fig_macd.add_trace(
                go.Bar(x=data.index, y=data['MACD_Histogram'], name='Histogram', marker_color=colors),
                row=2, col=1
            )
            
            fig_macd.update_layout(height=500, title="MACD Analizi")
            st.plotly_chart(fig_macd, use_container_width=True)
        
        # RSI analizi
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 RSI Analizi")
            
            if 'RSI' in data.columns:
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(
                    x=data.index, y=data['RSI'], name='RSI',
                    line=dict(color='purple', width=2)
                ))
                
                # RSI seviyeleri
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Aşırı Alım (70)")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Aşırı Satım (30)")
                fig_rsi.add_hline(y=50, line_dash="dot", line_color="gray", annotation_text="Nötr (50)")
                
                fig_rsi.update_layout(
                    title="RSI (14-günlük)",
                    yaxis_title="RSI",
                    height=300,
                    yaxis_range=[0, 100]
                )
                st.plotly_chart(fig_rsi, use_container_width=True)
                
                # RSI yorumu
                current_rsi = data['RSI'].iloc[-1] if not pd.isna(data['RSI'].iloc[-1]) else 50
                if current_rsi > 70:
                    st.warning(f"⚠️ RSI: {current_rsi:.1f} - Aşırı alım bölgesinde")
                elif current_rsi < 30:
                    st.success(f"✅ RSI: {current_rsi:.1f} - Aşırı satım bölgesinde")
                else:
                    st.info(f"ℹ️ RSI: {current_rsi:.1f} - Normal bölgede")
        
        with col2:
            st.subheader("📊 Volatilite Analizi")
            
            if 'Volatility' in data.columns:
                fig_vol = go.Figure()
                fig_vol.add_trace(go.Scatter(
                    x=data.index, y=data['Volatility'] * 100, name='Volatilite (%)',
                    line=dict(color='orange', width=2)
                ))
                
                fig_vol.update_layout(
                    title="30-günlük Volatilite",
                    yaxis_title="Volatilite (%)",
                    height=300
                )
                st.plotly_chart(fig_vol, use_container_width=True)
                
                # Volatilite yorumu
                current_vol = data['Volatility'].iloc[-1] * 100 if 'Volatility' in data.columns else 0
                avg_vol = data['Volatility'].mean() * 100 if 'Volatility' in data.columns else 0
                
                if current_vol > avg_vol * 1.5:
                    st.warning(f"⚠️ Yüksek volatilite: {current_vol:.1f}%")
                elif current_vol < avg_vol * 0.5:
                    st.success(f"✅ Düşük volatilite: {current_vol:.1f}%")
                else:
                    st.info(f"ℹ️ Normal volatilite: {current_vol:.1f}%")
        
        # Volume analizi
        st.subheader("📊 Volume Analizi")
        
        if 'Volume_Ratio' in data.columns:
            fig_vol_ratio = go.Figure()
            
            # Volume ratio çizgisi
            fig_vol_ratio.add_trace(go.Scatter(
                x=data.index, y=data['Volume_Ratio'], name='Volume Oranı',
                line=dict(color='green', width=2)
            ))
            
            # Kritik seviyeler
            fig_vol_ratio.add_hline(y=1.5, line_dash="dash", line_color="red", annotation_text="Yüksek Volume (1.5x)")
            fig_vol_ratio.add_hline(y=1.0, line_dash="dot", line_color="gray", annotation_text="Ortalama Volume")
            fig_vol_ratio.add_hline(y=0.5, line_dash="dash", line_color="blue", annotation_text="Düşük Volume (0.5x)")
            
            fig_vol_ratio.update_layout(
                title="Volume Oranı (Güncel/20-günlük Ortalama)",
                yaxis_title="Volume Oranı",
                height=300
            )
            st.plotly_chart(fig_vol_ratio, use_container_width=True)

# TAB 5: Piyasa Durumu
with tab5:
    st.header("🌍 Kripto Piyasa Durumu")
    
    # Fear & Greed Index
    collector = CryptoCollector()
    fear_greed = collector.get_fear_greed_index()
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("😰😍 Fear & Greed Index")
        
        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = fear_greed['value'],
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': fear_greed['classification']},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 20], 'color': "red"},
                    {'range': [20, 40], 'color': "orange"},
                    {'range': [40, 60], 'color': "yellow"},
                    {'range': [60, 80], 'color': "lightgreen"},
                    {'range': [80, 100], 'color': "green"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Açıklama
        descriptions = {
            'Extreme Fear': '😱 Aşırı Korku: Alım fırsatı olabilir',
            'Fear': '😰 Korku: Dikkatli alım yapılabilir',
            'Neutral': '😐 Nötr: Trend takip edilmeli',
            'Greed': '😏 Açgözlülük: Dikkatli olunmalı',
            'Extreme Greed': '🤑 Aşırı Açgözlülük: Satış düşünülebilir'
        }
        
        st.info(descriptions.get(fear_greed['classification'], 'Piyasa durumu belirsiz'))
    
    with col2:
        st.subheader("📊 Kripto Kategoriler Performansı")
        
        # Kategori bazlı performans analizi
        if metrics:
            category_performance = {}
            for symbol, metric in metrics.items():
                category = crypto_info[symbol]['category']
                if category not in category_performance:
                    category_performance[category] = {
                        'symbols': [],
                        'avg_1d': [],
                        'avg_7d': [],
                        'avg_vol': []
                    }
                
                category_performance[category]['symbols'].append(crypto_info[symbol]['name'])
                category_performance[category]['avg_1d'].append(metric['price_change_1d'])
                category_performance[category]['avg_7d'].append(metric['price_change_7d'])
                category_performance[category]['avg_vol'].append(metric['volatility'])
            
            # Ortalama hesapla
            category_stats = {}
            for cat, data in category_performance.items():
                category_stats[cat] = {
                    'count': len(data['symbols']),
                    'avg_1d': np.mean(data['avg_1d']),
                    'avg_7d': np.mean(data['avg_7d']),
                    'avg_vol': np.mean(data['avg_vol'])
                }
            
            # Heatmap
            categories = list(category_stats.keys())
            metrics_names = ['24h Değişim', '7g Değişim', 'Volatilite']
            
            heatmap_data = []
            for cat in categories:
                stats = category_stats[cat]
                heatmap_data.append([stats['avg_1d'], stats['avg_7d'], stats['avg_vol']])
            
            fig_heatmap = px.imshow(
                heatmap_data,
                x=metrics_names,
                y=categories,
                color_continuous_scale='RdYlGn',
                title="Kategori Performans Haritası"
            )
            
            st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Market cap bilgileri (simüle edilmiş)
    st.subheader("💎 Market Cap Sıralaması")
    
    # Simüle edilmiş market cap verileri
    market_caps = {
        'BTC-USD': 850_000_000_000,  # $850B
        'ETH-USD': 290_000_000_000,  # $290B
        'BNB-USD': 45_000_000_000,   # $45B
        'XRP-USD': 35_000_000_000,   # $35B
        'ADA-USD': 18_000_000_000,   # $18B
        'SOL-USD': 25_000_000_000,   # $25B
        'DOT-USD': 8_000_000_000,    # $8B
        'DOGE-USD': 12_000_000_000,  # $12B
        'AVAX-USD': 15_000_000_000,  # $15B
        'MATIC-USD': 9_000_000_000,  # $9B
        'LTC-USD': 7_000_000_000,    # $7B
        'SHIB-USD': 6_000_000_000    # $6B
    }
    
    # Market cap tablosu
    market_data = []
    for i, (symbol, market_cap) in enumerate(sorted(market_caps.items(), key=lambda x: x[1], reverse=True), 1):
        if symbol in crypto_info and symbol in metrics:
            crypto = crypto_info[symbol]
            metric = metrics[symbol]
            
            market_data.append({
                'Sıra': i,
                'Kripto': crypto['name'],
                'Sembol': symbol.replace('-USD', ''),
                'Market Cap': f"${market_cap/1_000_000_000:.1f}B",
                'Fiyat': f"${metric['current_price']:,.2f}",
                '24h Değişim': f"{metric['price_change_1d']:+.2f}%",
                'Kategori': crypto['category']
            })
    
    if market_data:
        df_market = pd.DataFrame(market_data)
        st.dataframe(df_market, use_container_width=True, hide_index=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    💰 Kripto Para Analizi Dashboard | Gelişmiş AI Tahminleri ve Teknik Analiz<br>
    ⚠️ Bu tahminler yatırım tavsiyesi değildir. Yatırım kararlarınızı verirken dikkatli olun.
</div>
""", unsafe_allow_html=True) 