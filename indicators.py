import pandas as pd
import numpy as np
import requests
import ta
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import AverageTrueRange
import os
from binance.client import Client

# === RSI (14) ===
def calculate_rsi(data: pd.DataFrame, period: int = 14) -> float:
    rsi = RSIIndicator(close=data['close'], window=period)
    return round(rsi.rsi().iloc[-1], 2)

# === MACD ===
def calculate_macd(data: pd.DataFrame) -> dict:
    macd = MACD(close=data['close'])
    return {
        "macd": round(macd.macd().iloc[-1], 4),
        "signal": round(macd.macd_signal().iloc[-1], 4),
        "hist": round(macd.macd_diff().iloc[-1], 4),
    }

# === Volume Spike Detection ===
def detect_volume_spike(data: pd.DataFrame, multiplier: float = None) -> bool:
    if multiplier is None:
        multiplier = float(os.getenv("VOLUME_MULTIPLIER", "1.5"))

    recent_volume = data['volume'].iloc[-1]
    avg_volume = data['volume'].rolling(window=20).mean().iloc[-1]
    return recent_volume > (avg_volume * multiplier)

# === Multi-Timeframe RSI ===
def calculate_multi_rsi(symbol: str, client, intervals=["1h", "4h", "1d"]) -> dict:
    rsi_values = {}
    for interval in intervals:
        try:
            limit = 100
            if interval == "1d":
                limit = max(limit, 100)  # more data for daily RSI
            klines = client.get_klines(symbol=symbol, interval=interval, limit=limit)
            df = pd.DataFrame(klines, columns=[
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "num_trades", "taker_buy_base",
                "taker_buy_quote", "ignore"
            ])
            df["close"] = df["close"].astype(float)
            print(f"[ℹ️] {symbol} {interval} candles fetched: {len(df)}")
            rsi_series = RSIIndicator(close=df["close"], window=14).rsi().dropna()
            if not rsi_series.empty:
                rsi = round(rsi_series.iloc[-1], 2)
            else:
                print(f"[⚠️] Not enough data to compute RSI for {symbol} @ {interval}")
                rsi = 50
            rsi_values[interval] = round(rsi, 2)
        except Exception as e:
            print(f"[⚠️ RSI Fetch Error for {symbol} @ {interval}] {e}")
            rsi_values[interval] = None
    return rsi_values

# === Average True Range (Volatility) ===
def calculate_atr(data: pd.DataFrame, period: int = 14) -> float:
    try:
        data = data.copy()
        data["high"] = data["high"].astype(float)
        data["low"] = data["low"].astype(float)
        data["close"] = data["close"].astype(float)
        atr = AverageTrueRange(high=data["high"], low=data["low"], close=data["close"], window=period)
        return round(atr.average_true_range().iloc[-1], 4)
    except Exception as e:
        print(f"[⚠️ ATR Error] {e}")
        return 0.0

# === Order Book Imbalance ===
def calculate_orderbook_imbalance(symbol: str, client: Client) -> float:
    try:
        depth = client.get_order_book(symbol=symbol, limit=10)
        bid_qty = sum(float(bid[1]) for bid in depth["bids"])
        ask_qty = sum(float(ask[1]) for ask in depth["asks"])
        if bid_qty + ask_qty == 0:
            return 0.0
        imbalance = (bid_qty - ask_qty) / (bid_qty + ask_qty)
        return round(imbalance, 4)
    except Exception as e:
        print(f"[⚠️ Order Book Error] {e}")
        return 0.0

# === Rolling Volatility (Close Stddev) ===
def calculate_volatility(df: pd.DataFrame, window: int = 14) -> float:
    try:
        returns = df["close"].pct_change()
        volatility = returns.rolling(window=window).std().iloc[-1]
        return round(volatility, 4)
    except Exception as e:
        print(f"[⚠️ Volatility Error] {e}")
        return 0.0

# === Fear & Greed Index ===
def fetch_fear_greed_index() -> float:
    try:
        response = requests.get("https://api.alternative.me/fng/?limit=1")
        data = response.json()
        value = int(data["data"][0]["value"])
        return round(value / 100, 2)  # Normalize to 0–1
    except Exception as e:
        print(f"[⚠️ Fear & Greed API Error] {e}")
        return 0.5  # Default neutral

# === Data Cleanup ===
def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    for col in ['close', 'volume']:
        if col not in df:
            raise ValueError(f"Missing required column: {col}")
    return df
