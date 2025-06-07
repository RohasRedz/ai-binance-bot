# risk_engine.py

import joblib
import numpy as np
import pandas as pd

# === Load model and scaler
model = joblib.load("model_risk.pkl")
scaler = joblib.load("scaler_risk.pkl")

# === Features must match training order
FEATURES = [
    "rsi_14", "rsi_28", "rsi_56",
    "rsi_1h", "rsi_4h", "rsi_1d",
    "macd", "macd_signal",
    "volume_spike", "sentiment",
    "fear_greed", "order_book_imbalance", "volatility", "whale_tx_score"
]

def compute_risk_score(signal_data: dict) -> dict:
    multi_rsi = signal_data.get("multi_rsi", {})
    for tf in ["1h", "4h", "1d"]:
        if multi_rsi.get(tf) is None:
            multi_rsi[tf] = 50  # fallback if upstream failed

    # === Extract RSI slope from local timeframe if needed
    rsi_14 = signal_data.get("rsi_14", 50)
    rsi_28 = signal_data.get("rsi_28", 50)
    rsi_56 = signal_data.get("rsi_56", 50)

    input_row = pd.DataFrame([{
        "rsi_14": rsi_14,
        "rsi_28": rsi_28,
        "rsi_56": rsi_56,
        "rsi_1h": multi_rsi.get("1h"),
        "rsi_4h": multi_rsi.get("4h"),
        "rsi_1d": multi_rsi.get("1d"),
        "macd": signal_data["macd"]["macd"],
        "macd_signal": signal_data["macd"]["signal"],
        "volume_spike": int(signal_data["volume_spike"]),
        "sentiment": signal_data["sentiment"],
        "fear_greed": signal_data["fear_greed"],
        "order_book_imbalance": signal_data["order_book_imbalance"],
        "volatility": signal_data["volatility"],
        "whale_tx_score": signal_data["whale_tx_score"]
    }])[FEATURES]

    # === Defensive validation
    if input_row.isnull().any().any():
        print("⚠️ [Risk Engine] Input contains NaN. Defaulting to high risk.")
        return {
            "risk_score": 1.0,
            "risk_level": "high"
        }

    # === Scale and predict
    X_scaled = scaler.transform(input_row)
    proba_success = model.predict_proba(X_scaled)[0][1]
    risk_score = 1 - proba_success

    # === Risk Level Classification
    if risk_score < 0.3:
        risk_level = "low"
    elif risk_score < 0.6:
        risk_level = "medium"
    else:
        risk_level = "high"

    return {
        "risk_score": round(risk_score, 4),
        "risk_level": risk_level
    }