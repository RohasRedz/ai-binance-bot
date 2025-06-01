import os
import pandas as pd
import joblib
from indicators import calculate_rsi, calculate_macd, detect_volume_spike, prepare_data
from sentiment import get_sentiment_score

# Load decision tree model once
model = joblib.load("model.pkl")

# Features the model expects
FEATURES = ["rsi", "macd", "macd_signal", "volume_spike", "sentiment"]

def generate_trade_signal(df: pd.DataFrame, coin: str, config: dict) -> dict:
    df = prepare_data(df)

    # Technical indicators
    rsi = calculate_rsi(df)
    macd = calculate_macd(df)
    volume_spike = detect_volume_spike(df, config.get("volume_multiplier", 1.5))

    # Sentiment (Reddit + Coindesk)
    sentiment = get_sentiment_score(coin)

    # Prepare input row for model
    try:
        input_row = pd.DataFrame([{
            "rsi": rsi,
            "macd": macd["macd"],
            "macd_signal": macd["signal"],
            "volume_spike": int(volume_spike),
            "sentiment": sentiment,
        }])

        # Predict using decision tree model
        signal = model.predict(input_row)[0]
        reasons = [f"AI Model: Decision Tree classified as {signal}"]

    except Exception as e:
        signal = "HOLD"
        reasons = [f"[❌ AI Prediction Error] {e}"]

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