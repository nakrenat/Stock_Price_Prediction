"""
Kripto para veri toplama modülü
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass

@dataclass
class CryptoInfo:
    """Kripto para bilgi sınıfı"""
    symbol: str
    name: str
    category: str
    description: str
    website: str

class CryptoCollector:
    """Kripto para veri toplama sınıfı"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Popüler kripto paralar
        self.crypto_symbols = {
            'BTC-USD': CryptoInfo(
                'BTC-USD', 'Bitcoin', 'Digital Gold',
                'İlk ve en büyük kripto para birimi', 'https://bitcoin.org'
            ),
            'ETH-USD': CryptoInfo(
                'ETH-USD', 'Ethereum', 'Smart Contracts',
                'Akıllı kontratlar ve DeFi platformu', 'https://ethereum.org'
            ),
            'BNB-USD': CryptoInfo(
                'BNB-USD', 'Binance Coin', 'Exchange Token',
                'Binance exchange token', 'https://binance.com'
            ),
            'ADA-USD': CryptoInfo(
                'ADA-USD', 'Cardano', 'Proof of Stake',
                'Sürdürülebilir blockchain platformu', 'https://cardano.org'
            ),
            'SOL-USD': CryptoInfo(
                'SOL-USD', 'Solana', 'High Performance',
                'Yüksek performanslı blockchain', 'https://solana.com'
            ),
            'XRP-USD': CryptoInfo(
                'XRP-USD', 'Ripple', 'Digital Payments',
                'Küresel ödeme ağı', 'https://ripple.com'
            ),
            'DOT-USD': CryptoInfo(
                'DOT-USD', 'Polkadot', 'Interoperability',
                'Blockchain interoperability', 'https://polkadot.network'
            ),
            'DOGE-USD': CryptoInfo(
                'DOGE-USD', 'Dogecoin', 'Meme Coin',
                'Topluluk odaklı kripto para', 'https://dogecoin.com'
            ),
            'AVAX-USD': CryptoInfo(
                'AVAX-USD', 'Avalanche', 'DeFi Platform',
                'Hızlı ve düşük maliyetli DeFi', 'https://avax.network'
            ),
            'SHIB-USD': CryptoInfo(
                'SHIB-USD', 'Shiba Inu', 'Meme Token',
                'Dogecoin alternatifi', 'https://shibainu.com'
            ),
            'MATIC-USD': CryptoInfo(
                'MATIC-USD', 'Polygon', 'Layer 2',
                'Ethereum Layer 2 scaling', 'https://polygon.technology'
            ),
            'LTC-USD': CryptoInfo(
                'LTC-USD', 'Litecoin', 'Digital Silver',
                'Bitcoin alternatifi', 'https://litecoin.org'
            )
        }
    
    def get_crypto_data(self, symbol: str, period: str = '1y') -> Optional[pd.DataFrame]:
        """Belirli bir kripto para için veri çek"""
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            
            if data.empty:
                self.logger.warning(f"No data found for {symbol}")
                return None
                
            # Temel teknik göstergeleri ekle
            data = self._add_technical_indicators(data)
            return data
            
        except Exception as e:
            self.logger.error(f"Error fetching data for {symbol}: {e}")
            return None
    
    def get_multiple_crypto_data(self, symbols: List[str], period: str = '1y') -> Dict[str, pd.DataFrame]:
        """Birden fazla kripto para için veri çek"""
        results = {}
        for symbol in symbols:
            data = self.get_crypto_data(symbol, period)
            if data is not None:
                results[symbol] = data
        return results
    
    def get_all_crypto_data(self, period: str = '1y') -> Dict[str, pd.DataFrame]:
        """Tüm desteklenen kripto paralar için veri çek"""
        return self.get_multiple_crypto_data(list(self.crypto_symbols.keys()), period)
    
    def _add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Teknik göstergeleri ekle"""
        try:
            # RSI (14-day)
            data['RSI'] = self._calculate_rsi(data['Close'], 14)
            
            # Moving Averages
            data['MA_7'] = data['Close'].rolling(window=7).mean()
            data['MA_25'] = data['Close'].rolling(window=25).mean()
            data['MA_50'] = data['Close'].rolling(window=50).mean()
            
            # MACD
            exp1 = data['Close'].ewm(span=12).mean()
            exp2 = data['Close'].ewm(span=26).mean()
            data['MACD'] = exp1 - exp2
            data['MACD_Signal'] = data['MACD'].ewm(span=9).mean()
            data['MACD_Histogram'] = data['MACD'] - data['MACD_Signal']
            
            # Bollinger Bands
            data['BB_Middle'] = data['Close'].rolling(window=20).mean()
            bb_std = data['Close'].rolling(window=20).std()
            data['BB_Upper'] = data['BB_Middle'] + (bb_std * 2)
            data['BB_Lower'] = data['BB_Middle'] - (bb_std * 2)
            
            # Volatility
            data['Volatility'] = data['Close'].pct_change().rolling(window=30).std() * np.sqrt(365)
            
            # Volume indicators
            data['Volume_MA'] = data['Volume'].rolling(window=20).mean()
            data['Volume_Ratio'] = data['Volume'] / data['Volume_MA']
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error adding technical indicators: {e}")
            return data
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """RSI hesapla"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def get_crypto_info(self, symbol: str) -> Optional[CryptoInfo]:
        """Kripto para bilgilerini al"""
        return self.crypto_symbols.get(symbol)
    
    def get_all_crypto_info(self) -> Dict[str, CryptoInfo]:
        """Tüm kripto para bilgilerini al"""
        return self.crypto_symbols
    
    def get_market_cap_data(self, symbols: List[str]) -> Dict[str, Dict]:
        """Market cap ve diğer istatistikleri al"""
        results = {}
        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                info = ticker.info
                
                results[symbol] = {
                    'market_cap': info.get('marketCap', 0),
                    'volume_24h': info.get('volume24Hr', 0),
                    'circulating_supply': info.get('circulatingSupply', 0),
                    'total_supply': info.get('totalSupply', 0),
                    'price_change_24h': info.get('regularMarketChangePercent', 0)
                }
            except Exception as e:
                self.logger.error(f"Error fetching market data for {symbol}: {e}")
                results[symbol] = {}
        
        return results
    
    def calculate_crypto_portfolio_metrics(self, data_dict: Dict[str, pd.DataFrame]) -> Dict:
        """Kripto portföy metriklerini hesapla"""
        try:
            metrics = {}
            
            for symbol, data in data_dict.items():
                if data.empty:
                    continue
                    
                # Son fiyat ve değişim
                current_price = data['Close'].iloc[-1]
                price_change_1d = ((current_price - data['Close'].iloc[-2]) / data['Close'].iloc[-2]) * 100
                price_change_7d = ((current_price - data['Close'].iloc[-8]) / data['Close'].iloc[-8]) * 100 if len(data) >= 8 else 0
                price_change_30d = ((current_price - data['Close'].iloc[-31]) / data['Close'].iloc[-31]) * 100 if len(data) >= 31 else 0
                
                # Volatilite
                volatility = data['Close'].pct_change().std() * np.sqrt(365) * 100
                
                # RSI durumu
                current_rsi = data['RSI'].iloc[-1] if 'RSI' in data.columns and not pd.isna(data['RSI'].iloc[-1]) else 50
                
                # Trend analizi
                ma_7 = data['MA_7'].iloc[-1] if 'MA_7' in data.columns and not pd.isna(data['MA_7'].iloc[-1]) else current_price
                ma_25 = data['MA_25'].iloc[-1] if 'MA_25' in data.columns and not pd.isna(data['MA_25'].iloc[-1]) else current_price
                
                trend = "Yükseliş" if current_price > ma_7 > ma_25 else "Düşüş" if current_price < ma_7 < ma_25 else "Yatay"
                
                metrics[symbol] = {
                    'current_price': current_price,
                    'price_change_1d': price_change_1d,
                    'price_change_7d': price_change_7d,
                    'price_change_30d': price_change_30d,
                    'volatility': volatility,
                    'rsi': current_rsi,
                    'trend': trend,
                    'volume': data['Volume'].iloc[-1] if 'Volume' in data.columns else 0
                }
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error calculating portfolio metrics: {e}")
            return {}
    
    def get_fear_greed_index(self) -> Dict:
        """Crypto Fear & Greed Index simülasyonu"""
        # Gerçek API entegrasyonu için alternative.me kullanılabilir
        # Şimdilik simulated data
        return {
            'value': np.random.randint(20, 80),
            'classification': ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'][np.random.randint(0, 5)],
            'timestamp': datetime.now().isoformat()
        } 