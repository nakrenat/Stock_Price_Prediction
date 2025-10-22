"""
Backtesting API Endpoints
"""

from fastapi import APIRouter, HTTPException
from datetime import date, datetime, timedelta
import numpy as np
import sys
from pathlib import Path

# Proje kök dizinini ekle
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from api.schemas import (
    BacktestRequest, BacktestResponse, BacktestStrategy, BacktestResults,
    TradeAction, SignalType, BaseResponse
)

router = APIRouter()

def simulate_backtest(request: BacktestRequest) -> BacktestResponse:
    """Backtest simülasyonu (demo amaçlı)"""
    
    # Mock trading data
    days = (request.end_date - request.start_date).days
    
    # Generate mock price data
    initial_price = 150.0
    prices = []
    current_price = initial_price
    
    for i in range(days):
        daily_change = np.random.normal(0, 0.02)  # 2% volatility
        current_price *= (1 + daily_change)
        prices.append(current_price)
    
    # Trading simulation
    capital = request.initial_capital
    shares = 0
    trades = []
    portfolio_values = []
    
    in_position = False
    
    for i, price in enumerate(prices):
        current_date = request.start_date + timedelta(days=i)
        
        # Simple strategy signals
        if request.strategy == BacktestStrategy.RSI_MACD:
            # Mock RSI and MACD signals
            should_buy = np.random.random() < 0.05 and not in_position  # 5% chance to buy
            should_sell = np.random.random() < 0.03 and in_position    # 3% chance to sell
        
        elif request.strategy == BacktestStrategy.MOVING_AVERAGE:
            # Mock MA signals
            should_buy = np.random.random() < 0.03 and not in_position
            should_sell = np.random.random() < 0.04 and in_position
        
        else:  # Default strategy
            should_buy = np.random.random() < 0.04 and not in_position
            should_sell = np.random.random() < 0.035 and in_position
        
        # Execute trades
        if should_buy and capital > price:
            quantity = int(capital * 0.95 / price)  # Use 95% of capital
            cost = quantity * price
            capital -= cost
            shares += quantity
            in_position = True
            
            trades.append(TradeAction(
                date=current_date,
                action=SignalType.BUY,
                price=round(price, 2),
                quantity=quantity,
                value=round(cost, 2),
                portfolio_value=round(capital + shares * price, 2)
            ))
        
        elif should_sell and shares > 0:
            quantity = shares
            revenue = quantity * price
            capital += revenue
            shares = 0
            in_position = False
            
            trades.append(TradeAction(
                date=current_date,
                action=SignalType.SELL,
                price=round(price, 2),
                quantity=quantity,
                value=round(revenue, 2),
                portfolio_value=round(capital + shares * price, 2)
            ))
        
        # Portfolio value
        portfolio_value = capital + shares * price
        portfolio_values.append({
            "date": current_date,
            "value": round(portfolio_value, 2)
        })
    
    # Calculate results
    final_value = capital + shares * prices[-1]
    total_return = (final_value - request.initial_capital) / request.initial_capital * 100
    
    # Mock additional metrics
    annual_return = total_return * (365 / days)
    
    # Simple metrics calculation
    returns = np.diff([pv["value"] for pv in portfolio_values]) / [pv["value"] for pv in portfolio_values[:-1]]
    volatility = np.std(returns) * np.sqrt(252) * 100 if len(returns) > 0 else 0
    sharpe_ratio = annual_return / volatility if volatility > 0 else 0
    
    # Max drawdown
    portfolio_vals = [pv["value"] for pv in portfolio_values]
    peak = np.maximum.accumulate(portfolio_vals)
    drawdown = (portfolio_vals - peak) / peak * 100
    max_drawdown = np.min(drawdown)
    
    # Trade statistics
    buy_trades = [t for t in trades if t.action == SignalType.BUY]
    sell_trades = [t for t in trades if t.action == SignalType.SELL]
    
    win_rate = 0
    profit_factor = 1.0
    
    if len(buy_trades) > 0 and len(sell_trades) > 0:
        # Calculate win rate (simplified)
        profitable_trades = 0
        total_profit = 0
        total_loss = 0
        
        for i in range(min(len(buy_trades), len(sell_trades))):
            profit = sell_trades[i].price - buy_trades[i].price
            if profit > 0:
                profitable_trades += 1
                total_profit += profit
            else:
                total_loss += abs(profit)
        
        win_rate = profitable_trades / min(len(buy_trades), len(sell_trades)) * 100
        profit_factor = total_profit / total_loss if total_loss > 0 else 1.0
    
    results = BacktestResults(
        total_return=round(total_return, 2),
        annual_return=round(annual_return, 2),
        sharpe_ratio=round(sharpe_ratio, 2),
        max_drawdown=round(max_drawdown, 2),
        volatility=round(volatility, 2),
        total_trades=len(trades),
        win_rate=round(win_rate, 2),
        profit_factor=round(profit_factor, 2)
    )
    
    return BacktestResponse(
        symbol=request.symbol,
        strategy=request.strategy,
        period={
            "start": request.start_date,
            "end": request.end_date
        },
        results=results,
        trades=trades,
        portfolio_values=portfolio_values,
        message="Backtest completed successfully"
    )

@router.post("/run", response_model=BacktestResponse)
async def run_backtest(request: BacktestRequest):
    """
    Run backtesting for a trading strategy
    
    - **symbol**: Stock symbol to test
    - **strategy**: Trading strategy to use
    - **start_date**: Backtest start date
    - **end_date**: Backtest end date
    - **initial_capital**: Starting capital amount
    """
    try:
        # Validate date range
        if request.start_date >= request.end_date:
            raise HTTPException(
                status_code=400,
                detail="Start date must be before end date"
            )
        
        # Validate date range is not too long
        days_diff = (request.end_date - request.start_date).days
        if days_diff > 365 * 3:  # Max 3 years
            raise HTTPException(
                status_code=400,
                detail="Date range too long. Maximum 3 years allowed."
            )
        
        if days_diff < 30:  # Min 30 days
            raise HTTPException(
                status_code=400,
                detail="Date range too short. Minimum 30 days required."
            )
        
        # Run backtest
        results = simulate_backtest(request)
        
        return results
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Backtest error: {str(e)}")

@router.get("/strategies")
async def get_available_strategies():
    """Get list of available backtesting strategies"""
    return {
        "strategies": [
            {
                "name": BacktestStrategy.RSI_MACD.value,
                "description": "RSI oversold/overbought + MACD signal confirmation",
                "parameters": ["rsi_oversold", "rsi_overbought", "macd_threshold"],
                "complexity": "Medium",
                "recommended_for": "Trending markets"
            },
            {
                "name": BacktestStrategy.MOVING_AVERAGE.value,
                "description": "Moving average crossover strategy",
                "parameters": ["short_ma", "long_ma"],
                "complexity": "Low",
                "recommended_for": "Trending markets"
            },
            {
                "name": BacktestStrategy.BOLLINGER_BANDS.value,
                "description": "Bollinger Bands mean reversion strategy",
                "parameters": ["bb_period", "bb_std", "mean_reversion_threshold"],
                "complexity": "Medium",
                "recommended_for": "Range-bound markets"
            },
            {
                "name": BacktestStrategy.AI_HYBRID.value,
                "description": "AI model predictions + technical indicators",
                "parameters": ["model_confidence", "tech_signal_weight"],
                "complexity": "High",
                "recommended_for": "All market conditions"
            }
        ]
    }

@router.get("/performance/{symbol}")
async def get_strategy_performance(symbol: str):
    """Get historical performance comparison for all strategies"""
    
    # Mock performance data
    strategies_performance = {
        BacktestStrategy.RSI_MACD.value: {
            "total_return": 15.2,
            "sharpe_ratio": 1.25,
            "max_drawdown": -8.5,
            "win_rate": 65.0,
            "total_trades": 24
        },
        BacktestStrategy.MOVING_AVERAGE.value: {
            "total_return": 12.8,
            "sharpe_ratio": 1.15,
            "max_drawdown": -12.3,
            "win_rate": 58.0,
            "total_trades": 18
        },
        BacktestStrategy.BOLLINGER_BANDS.value: {
            "total_return": 18.5,
            "sharpe_ratio": 1.35,
            "max_drawdown": -6.8,
            "win_rate": 71.0,
            "total_trades": 32
        },
        BacktestStrategy.AI_HYBRID.value: {
            "total_return": 22.1,
            "sharpe_ratio": 1.58,
            "max_drawdown": -5.2,
            "win_rate": 78.0,
            "total_trades": 28
        }
    }
    
    return {
        "symbol": symbol.upper(),
        "period": "Last 12 months",
        "strategies": strategies_performance,
        "best_strategy": max(strategies_performance.items(), key=lambda x: x[1]["sharpe_ratio"])[0]
    } 