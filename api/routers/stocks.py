"""
Stock Data API Endpoints
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from typing import Optional, List
from datetime import date, datetime, timedelta
import sys
from pathlib import Path

# Proje kök dizinini ekle
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Mevcut modülleri kullan (hiçbirini değiştirmeden)
from src.data.collectors import StockDataCollector
from src.data.technical_indicators import calculate_all_indicators

# API schemas
from api.schemas import (
    StockDataResponse, StockDataPoint, StockPrice, TechnicalIndicators,
    SignalResponse, TradingSignal, SignalType, ErrorResponse
)
from api.core.config import settings

router = APIRouter()

# Stock data collector instance (mevcut kodu kullanır)
stock_collector = StockDataCollector()

@router.get("/{symbol}/data", response_model=StockDataResponse)
async def get_stock_data(
    symbol: str,
    start_date: Optional[date] = Query(None, description="Start date (YYYY-MM-DD)"),
    end_date: Optional[date] = Query(None, description="End date (YYYY-MM-DD)"),
    include_indicators: bool = Query(True, description="Include technical indicators")
):
    """
    Get historical stock data with technical indicators
    
    - **symbol**: Stock symbol (e.g., AAPL, GOOGL)
    - **start_date**: Start date for historical data
    - **end_date**: End date for historical data  
    - **include_indicators**: Whether to include technical indicators
    """
    try:
        # Varsayılan tarih aralığı
        if not start_date:
            start_date = datetime.now().date() - timedelta(days=365)
        if not end_date:
            end_date = datetime.now().date()
        
        # Mevcut veri toplama modülünü kullan
        raw_data = stock_collector.get_stock_data(
            symbol=symbol.upper(),
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        if raw_data.empty:
            raise HTTPException(status_code=404, detail=f"No data found for symbol {symbol}")
        
        # Teknik göstergeleri hesapla
        if include_indicators:
            data_with_indicators = calculate_all_indicators(raw_data)
        else:
            data_with_indicators = raw_data
        
        # API formatına dönüştür
        data_points = []
        for _, row in data_with_indicators.iterrows():
            # Fiyat verisi
            price = StockPrice(
                date=row['Date'].date() if hasattr(row['Date'], 'date') else row['Date'],
                open=float(row['Open']),
                high=float(row['High']),
                low=float(row['Low']),
                close=float(row['Close']),
                volume=int(row['Volume'])
            )
            
            # Teknik göstergeler (varsa)
            indicators = None
            if include_indicators:
                indicators = TechnicalIndicators(
                    rsi=float(row.get('RSI', 0)) if row.get('RSI') and not pd.isna(row.get('RSI')) else None,
                    macd=float(row.get('MACD', 0)) if row.get('MACD') and not pd.isna(row.get('MACD')) else None,
                    macd_signal=float(row.get('MACD_Signal', 0)) if row.get('MACD_Signal') and not pd.isna(row.get('MACD_Signal')) else None,
                    bb_upper=float(row.get('BB_Upper', 0)) if row.get('BB_Upper') and not pd.isna(row.get('BB_Upper')) else None,
                    bb_lower=float(row.get('BB_Lower', 0)) if row.get('BB_Lower') and not pd.isna(row.get('BB_Lower')) else None,
                    sma_20=float(row.get('SMA_20', 0)) if row.get('SMA_20') and not pd.isna(row.get('SMA_20')) else None,
                    sma_50=float(row.get('SMA_50', 0)) if row.get('SMA_50') and not pd.isna(row.get('SMA_50')) else None
                )
            
            data_point = StockDataPoint(price=price, indicators=indicators)
            data_points.append(data_point)
        
        return StockDataResponse(
            symbol=symbol.upper(),
            data_points=data_points,
            total_points=len(data_points),
            date_range={
                "start": start_date,
                "end": end_date
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching stock data: {str(e)}")

@router.get("/{symbol}/latest", response_model=StockDataPoint)
async def get_latest_price(symbol: str):
    """
    Get the latest stock price and indicators
    
    - **symbol**: Stock symbol (e.g., AAPL, GOOGL)
    """
    try:
        # Son 5 günlük veri al (hafta sonu vs için)
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=5)
        
        raw_data = stock_collector.get_stock_data(
            symbol=symbol.upper(),
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        if raw_data.empty:
            raise HTTPException(status_code=404, detail=f"No data found for symbol {symbol}")
        
        # Teknik göstergeleri hesapla
        data_with_indicators = calculate_all_indicators(raw_data)
        latest_row = data_with_indicators.iloc[-1]
        
        # API formatına dönüştür
        price = StockPrice(
            date=latest_row['Date'].date() if hasattr(latest_row['Date'], 'date') else latest_row['Date'],
            open=float(latest_row['Open']),
            high=float(latest_row['High']),
            low=float(latest_row['Low']),
            close=float(latest_row['Close']),
            volume=int(latest_row['Volume'])
        )
        
        indicators = TechnicalIndicators(
            rsi=float(latest_row.get('RSI', 0)) if latest_row.get('RSI') and not pd.isna(latest_row.get('RSI')) else None,
            macd=float(latest_row.get('MACD', 0)) if latest_row.get('MACD') and not pd.isna(latest_row.get('MACD')) else None,
            macd_signal=float(latest_row.get('MACD_Signal', 0)) if latest_row.get('MACD_Signal') and not pd.isna(latest_row.get('MACD_Signal')) else None,
            bb_upper=float(latest_row.get('BB_Upper', 0)) if latest_row.get('BB_Upper') and not pd.isna(latest_row.get('BB_Upper')) else None,
            bb_lower=float(latest_row.get('BB_Lower', 0)) if latest_row.get('BB_Lower') and not pd.isna(latest_row.get('BB_Lower')) else None,
            sma_20=float(latest_row.get('SMA_20', 0)) if latest_row.get('SMA_20') and not pd.isna(latest_row.get('SMA_20')) else None,
            sma_50=float(latest_row.get('SMA_50', 0)) if latest_row.get('SMA_50') and not pd.isna(latest_row.get('SMA_50')) else None
        )
        
        return StockDataPoint(price=price, indicators=indicators)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching latest price: {str(e)}")

@router.get("/{symbol}/signals", response_model=SignalResponse)
async def get_trading_signals(symbol: str):
    """
    Get current trading signals based on technical indicators
    
    - **symbol**: Stock symbol (e.g., AAPL, GOOGL)
    """
    try:
        # Son 50 günlük veri al (teknik analiz için)
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=50)
        
        raw_data = stock_collector.get_stock_data(
            symbol=symbol.upper(),
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        if raw_data.empty:
            raise HTTPException(status_code=404, detail=f"No data found for symbol {symbol}")
        
        # Teknik göstergeleri hesapla
        data_with_indicators = calculate_all_indicators(raw_data)
        latest = data_with_indicators.iloc[-1]
        
        signals = []
        
        # RSI sinyali
        rsi = latest.get('RSI')
        if rsi is not None and not pd.isna(rsi):
            if rsi < 30:
                rsi_signal = SignalType.BUY
                rsi_strength = (30 - rsi) / 30
            elif rsi > 70:
                rsi_signal = SignalType.SELL
                rsi_strength = (rsi - 70) / 30
            else:
                rsi_signal = SignalType.HOLD
                rsi_strength = 0.3
            
            signals.append(TradingSignal(
                symbol=symbol.upper(),
                signal=rsi_signal,
                strength=min(rsi_strength, 1.0),
                price=float(latest['Close']),
                indicators={"RSI": float(rsi)},
                generated_at=datetime.now(),
                confidence=0.75
            ))
        
        # MACD sinyali
        macd = latest.get('MACD')
        macd_signal = latest.get('MACD_Signal')
        if macd is not None and macd_signal is not None and not pd.isna(macd) and not pd.isna(macd_signal):
            if macd > macd_signal:
                macd_trend = SignalType.BUY
                macd_strength = min(abs(macd - macd_signal) * 100, 1.0)
            else:
                macd_trend = SignalType.SELL
                macd_strength = min(abs(macd - macd_signal) * 100, 1.0)
            
            signals.append(TradingSignal(
                symbol=symbol.upper(),
                signal=macd_trend,
                strength=macd_strength,
                price=float(latest['Close']),
                indicators={"MACD": float(macd), "MACD_Signal": float(macd_signal)},
                generated_at=datetime.now(),
                confidence=0.65
            ))
        
        # Moving Average sinyali
        sma_20 = latest.get('SMA_20')
        sma_50 = latest.get('SMA_50')
        if sma_20 is not None and sma_50 is not None and not pd.isna(sma_20) and not pd.isna(sma_50):
            if sma_20 > sma_50:
                ma_signal = SignalType.BUY
            else:
                ma_signal = SignalType.SELL
            
            ma_strength = min(abs(sma_20 - sma_50) / sma_50, 0.1) * 10
            
            signals.append(TradingSignal(
                symbol=symbol.upper(),
                signal=ma_signal,
                strength=ma_strength,
                price=float(latest['Close']),
                indicators={"SMA_20": float(sma_20), "SMA_50": float(sma_50)},
                generated_at=datetime.now(),
                confidence=0.55
            ))
        
        return SignalResponse(signals=signals)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating signals: {str(e)}")

@router.get("/list", response_model=List[str])
async def get_available_symbols():
    """
    Get list of available stock symbols
    """
    return settings.DEFAULT_SYMBOLS

# pandas import (global olarak tanımlanması gerekiyor)
import pandas as pd 