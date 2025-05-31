import pandas as pd
import ta
import os

def calculate_rsi(data: pd.DataFrame, period: int = 14) -> float:
    rsi = ta.momentum.RSIIndicator(close=data['close'], window=period)
    return round(rsi.rsi().iloc[-1], 2)

def calculate_macd(data: pd.DataFrame) -> dict:
    macd = ta.trend.MACD(close=data['close'])
    return {
        "macd": round(macd.macd().iloc[-1], 4),
        "signal": round(macd.macd_signal().iloc[-1], 4),
        "hist": round(macd.macd_diff().iloc[-1], 4),
    }

def detect_volume_spike(data: pd.DataFrame, multiplier: float = None) -> bool:
    if multiplier is None:
        multiplier = float(os.getenv("VOLUME_MULTIPLIER", "1.5"))

    recent_volume = data['volume'].iloc[-1]
    avg_volume = data['volume'].rolling(window=20).mean().iloc[-1]
    return recent_volume > (avg_volume * multiplier)

def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    for col in ['close', 'volume']:
        if col not in df:
            raise ValueError(f"Missing required column: {col}")
    return df
