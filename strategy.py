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
from risk_engine import compute_risk_score
from ta.momentum import RSIIndicator

# Load model once
model_clf = joblib.load("model_clf.pkl")
model_reg = joblib.load("model_reg.pkl")

# Match training features
FEATURES = [
    "rsi_14", "rsi_28", "rsi_56",
    "rsi_1h", "rsi_4h", "rsi_1d",
    "macd", "macd_signal",
    "volume_spike", "sentiment",
    "fear_greed", "order_book_imbalance", "volatility", "whale_tx_score"
]

def generate_trade_signal(df: pd.DataFrame, coin: str, config: dict) -> dict:
    df = prepare_data(df)

    # === Indicators ===
    macd = calculate_macd(df)
    volume_spike = detect_volume_spike(df, config.get("volume_multiplier", 1.5))
    multi_rsi = calculate_multi_rsi(coin, get_client())
    sentiment = get_sentiment_score(coin)
    fear_greed = get_fear_and_greed_index()
    ob_imbalance = calculate_orderbook_imbalance(coin, get_client())
    volatility = calculate_volatility(df)
    whale_tx_score = np.random.normal(loc=0, scale=0.1)
    current_price = df["close"].iloc[-1]

    # === Local RSI slope on 1h
    rsi_14 = RSIIndicator(df["close"], window=14).rsi().iloc[-1]
    rsi_28 = RSIIndicator(df["close"], window=28).rsi().iloc[-1]
    rsi_56 = RSIIndicator(df["close"], window=56).rsi().iloc[-1]

    # === Multi-timeframe RSI (already has fallback to 50 if missing)
    rsi_1h = multi_rsi.get("1h", 50)
    rsi_4h = multi_rsi.get("4h", 50)
    rsi_1d = multi_rsi.get("1d", 50)

    input_row = pd.DataFrame([{
        "rsi_14": rsi_14,
        "rsi_28": rsi_28,
        "rsi_56": rsi_56,
        "rsi_1h": rsi_1h,
        "rsi_4h": rsi_4h,
        "rsi_1d": rsi_1d,
        "macd": macd["macd"],
        "macd_signal": macd["signal"],
        "volume_spike": int(volume_spike),
        "sentiment": sentiment,
        "fear_greed": fear_greed,
        "order_book_imbalance": ob_imbalance,
        "volatility": volatility,
        "whale_tx_score": whale_tx_score
    }])[FEATURES]

    # === Predictions ===
    signal = model_clf.predict(input_row)[0]
    predicted_price = model_reg.predict(input_row)[0]
    confidence_score = abs(predicted_price - current_price) / current_price

    # === Risk Score from AI Risk Engine
    risk_result = compute_risk_score({
        "multi_rsi": multi_rsi,
        "macd": macd,
        "volume_spike": volume_spike,
        "sentiment": sentiment,
        "fear_greed": fear_greed,
        "order_book_imbalance": ob_imbalance,
        "volatility": volatility,
        "whale_tx_score": whale_tx_score
    })

    # === Reasoning and Rule Overrides ===
    reasons = [
        f"Classifier: {signal}",
        f"Predicted Price: {predicted_price:.2f}",
        f"Confidence: {confidence_score:.4f}",
        f"Risk Score: {risk_result['risk_score']} ({risk_result['risk_level']})"
    ]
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
        "predicted_price": round(predicted_price, 2),
        "confidence_score": round(confidence_score, 4),
        "current_price": round(current_price, 2),
        "risk_score": risk_result["risk_score"],
        "risk_level": risk_result["risk_level"]
    }