# risk_model.py

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

# === Config
FEATURES = [
    "rsi_14", "rsi_28", "rsi_56",     # slope RSI on 1h
    "rsi_1h", "rsi_4h", "rsi_1d",     # multi-timeframe RSI
    "macd", "macd_signal",
    "volume_spike", "sentiment",
    "fear_greed", "order_book_imbalance", "volatility", "whale_tx_score"
]

# === Load Data
df = pd.read_csv("training_data.csv")
df = df.dropna()

# === Create binary label: 1 if profitable (target_price > current), else 0
df["label"] = (df["target_price"] > df["close"]).astype(int)

X = df[FEATURES]
y = df["label"]

# === Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, stratify=y, test_size=0.2, random_state=42)

# === Train Logistic Regression
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# === Evaluate
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("📊 Logistic Regression Classification Report:")
print(classification_report(y_test, y_pred))
print(f"🔍 ROC AUC: {roc_auc_score(y_test, y_proba):.4f}")

# === Save Model & Scaler
joblib.dump(model, "model_risk.pkl")
joblib.dump(scaler, "scaler_risk.pkl")
print("✅ model_risk.pkl and scaler_risk.pkl saved.")
