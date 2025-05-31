# strategy.py

import os
import pandas as pd
from indicators import calculate_rsi, calculate_macd, detect_volume_spike, prepare_data
from sentiment import get_sentiment_score

# Read strategy constants from environment
RSI_OVERBOUGHT = float(os.getenv("RSI_OVERBOUGHT", "70"))
RSI_OVERSOLD = float(os.getenv("RSI_OVERSOLD", "30"))
VOLUME_MULTIPLIER = float(os.getenv("VOLUME_MULTIPLIER", "1.5"))

def generate_trade_signal(df: pd.DataFrame, coin: str, config: dict) -> dict:
    df = prepare_data(df)

    # Technical indicators
    rsi = calculate_rsi(df)
    macd = calculate_macd(df)
    volume_spike = detect_volume_spike(df, VOLUME_MULTIPLIER)

    # Sentiment score (from Reddit)
    sentiment = get_sentiment_score(coin)

    # Decision logic
    signal = "HOLD"
    reasons = []

    if rsi < RSI_OVERSOLD and macd["macd"] > macd["signal"] and sentiment > 0.2:
        signal = "BUY"
        reasons.append("RSI oversold")
        reasons.append("MACD bullish crossover")
        reasons.append("Positive sentiment")

    elif rsi > RSI_OVERBOUGHT and macd["macd"] < macd["signal"] and sentiment < -0.2:
        signal = "SELL"
        reasons.append("RSI overbought")
        reasons.append("MACD bearish crossover")
        reasons.append("Negative sentiment")

    else:
        reasons.append("Conditions not strong enough for BUY or SELL")

    if volume_spike:
        reasons.append("Volume spike detected")

    return {
        "coin": coin,
        "signal": signal,
        "rsi": rsi,
        "macd": macd,
        "sentiment": sentiment,
        "volume_spike": volume_spike,
        "reasons": reasons
    }
