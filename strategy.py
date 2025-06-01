# strategy.py

import os
import pandas as pd
import joblib
import numpy as np
from indicators import (
    calculate_macd,
    detect_volume_spike,
    prepare_data,
    calculate_multi_rsi,
    calculate_orderbook_imbalance,
    calculate_volatility
)
from sentiment import get_sentiment_score, get_fear_and_greed_index
from trade_executor import get_client

# Load model once
model = joblib.load("model.pkl")

# Match training features
FEATURES = [
    "rsi_14", "rsi_28", "rsi_56",
    "macd", "macd_signal",
    "volume_spike", "sentiment",
    "fear_greed", "order_book_imbalance", "volatility", "whale_tx_score"
]

def generate_trade_signal(df: pd.DataFrame, coin: str, config: dict) -> dict:
    df = prepare_data(df)

    # --- Indicators ---
    macd = calculate_macd(df)
    volume_spike = detect_volume_spike(df, config.get("volume_multiplier", 1.5))
    multi_rsi = calculate_multi_rsi(coin, get_client())
    sentiment = get_sentiment_score(coin)
    fear_greed = get_fear_and_greed_index()
    ob_imbalance = calculate_orderbook_imbalance(coin, get_client())
    volatility = calculate_volatility(df)
    whale_tx_score = np.random.normal(loc=0, scale=0.1)

    # --- Prepare input for model ---
    try:
        input_row = pd.DataFrame([{
            "rsi_14": multi_rsi.get("1h", 50),
            "rsi_28": multi_rsi.get("4h", 50),
            "rsi_56": multi_rsi.get("1d", 50),
            "macd": macd["macd"],
            "macd_signal": macd["signal"],
            "volume_spike": int(volume_spike),
            "sentiment": sentiment,
            "fear_greed": fear_greed,
            "order_book_imbalance": ob_imbalance,
            "volatility": volatility,
            "whale_tx_score": whale_tx_score,
        }])

        input_row = input_row[FEATURES]  # Ensure correct feature order

        signal = model.predict(input_row)[0]
        reasons = [f"AI Model: Decision Tree classified as {signal}"]

    except Exception as e:
        signal = "HOLD"
        reasons = [f"[❌ AI Prediction Error] {e}"]

    # --- Optional overrides ---
    rsi_vals = list(multi_rsi.values())
    if all(v is not None and v < 30 for v in rsi_vals):
        signal = "BUY"
        reasons.append("Override: All RSIs < 30 (oversold)")
    elif all(v is not None and v > 70 for v in rsi_vals):
        signal = "SELL"
        reasons.append("Override: All RSIs > 70 (overbought)")

    if volume_spike:
        reasons.append("Volume spike detected")

    return {
        "coin": coin,
        "signal": signal,
        "macd": macd,
        "volume_spike": volume_spike,
        "sentiment": sentiment,
        "multi_rsi": multi_rsi,
        "fear_greed": fear_greed,
        "order_book_imbalance": ob_imbalance,
        "volatility": volatility,
        "reasons": reasons,
        "whale_tx_score": whale_tx_score,
    }
