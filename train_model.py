import os
import pandas as pd
import numpy as np
from binance.client import Client
from ta.momentum import RSIIndicator
from ta.trend import MACD
from dotenv import load_dotenv
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

load_dotenv()

api_key = os.getenv("BINANCE_TEST_API_KEY")
api_secret = os.getenv("BINANCE_TEST_API_SECRET")
api_url = os.getenv("BINANCE_API_URL") or "https://testnet.binance.vision/api"
coins = os.getenv("COINS", "BTCUSDT,ETHUSDT").split(",")

client = Client(api_key, api_secret, testnet=True)
client.API_URL = api_url

def fetch_ohlcv(symbol, interval="1h", window="3 months ago UTC"):
    klines = client.get_historical_klines(symbol, interval, window)
    df = pd.DataFrame(klines, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "num_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df["returns"] = df["close"].pct_change().shift(-1)
    return df

def add_indicators(df):
    df = df.copy()
    df["rsi"] = RSIIndicator(df["close"], window=14).rsi()
    macd = MACD(df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["volume_avg"] = df["volume"].rolling(20).mean()
    df["volume_spike"] = (df["volume"] > df["volume_avg"]).astype(int)
    df["sentiment"] = np.random.normal(loc=0, scale=0.1, size=len(df))  # Simulated
    return df.dropna()

def label_data(df, threshold=0.01):
    df["future_return"] = df["close"].pct_change(periods=3).shift(-3)
    def label(row):
        if row["future_return"] > threshold:
            return "BUY"
        elif row["future_return"] < -threshold:
            return "SELL"
        else:
            return "HOLD"
    df["label"] = df.apply(label, axis=1)
    return df

def prepare_and_train(df_all):
    features = ["rsi", "macd", "macd_signal", "volume_spike", "sentiment"]
    df_all = df_all.dropna()
    X = df_all[features]
    y = df_all["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    joblib.dump(model, "model.pkl")
    print("✅ Model saved to model.pkl")

if __name__ == "__main__":
    all_data = []
    windows = ["3 months ago UTC", "6 months ago UTC", "12 months ago UTC"]
    for coin in coins:
        for window in windows:
            print(f"📥 Fetching {coin} for window: {window}")
            df = fetch_ohlcv(coin, window=window)
            df = add_indicators(df)
            df = label_data(df)
            df["coin"] = coin
            all_data.append(df)
    df_all = pd.concat(all_data)
    df_all.to_csv("training_data.csv", index=False)
    print("📦 Data saved to training_data.csv")
    prepare_and_train(df_all)