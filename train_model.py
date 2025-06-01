import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from binance.client import Client
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import AverageTrueRange
from data_utils import fetch_ohlcv
from indicators import calculate_orderbook_imbalance, calculate_volatility, fetch_fear_greed_index
from sentiment import get_sentiment_score, get_fear_and_greed_index
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

load_dotenv()

# Init API
api_key = os.getenv("BINANCE_TEST_API_KEY")
api_secret = os.getenv("BINANCE_TEST_API_SECRET")
api_url = os.getenv("BINANCE_API_URL") or "https://testnet.binance.vision/api"
coins = os.getenv("COINS", "BTCUSDT,ETHUSDT,BNBUSDT").split(",")

client = Client(api_key, api_secret, testnet=True)
client.API_URL = api_url

def add_indicators(df, coin, client):
    df = df.copy()

    # === Multi RSI
    df["rsi_14"] = RSIIndicator(df["close"], window=14).rsi()
    df["rsi_28"] = RSIIndicator(df["close"], window=28).rsi()
    df["rsi_56"] = RSIIndicator(df["close"], window=56).rsi()

    # === MACD
    macd = MACD(df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()

    # === Volume spike
    df["volume_avg"] = df["volume"].rolling(20).mean()
    df["volume_spike"] = (df["volume"] > df["volume_avg"]).astype(int)

    # === Volatility (ATR)
    atr = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=14)
    df["volatility"] = atr.average_true_range()

    # === Add one-time global and coin-based features for entire DF
    sentiment = get_sentiment_score(coin)
    order_book = calculate_orderbook_imbalance(coin, client)
    fear_greed = fetch_fear_greed_index()

    df["sentiment"] = sentiment
    df["order_book_imbalance"] = order_book
    df["fear_greed"] = fear_greed
    df["whale_tx_score"] = np.random.normal(loc=0, scale=0.1)  # Placeholder for whale transaction score

    # === Debug
    print(f"\n📊 Last row for {coin}:")
    print(df.tail(1)[["rsi_14", "macd", "volume_spike", "sentiment", "order_book_imbalance", "fear_greed"]].to_string(index=False))

    return df.dropna()

def label_data(df, threshold=0.01):
    df = df.copy()
    df.loc[:, "future_return"] = df["close"].pct_change(periods=3).shift(-3)

    def label(row):
        if row["future_return"] > threshold:
            return "BUY"
        elif row["future_return"] < -threshold:
            return "SELL"
        else:
            return "HOLD"
    df.loc[:, "label"] = df.apply(label, axis=1)
    return df

def prepare_and_train(df_all):
    features = [
        "rsi_14", "rsi_28", "rsi_56",
        "macd", "macd_signal",
        "volume_spike", "sentiment",
        "fear_greed", "order_book_imbalance", "volatility", "whale_tx_score"
    ]
    df_all = df_all.dropna()
    X = df_all[features]
    y = df_all["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(max_depth=6, random_state=42)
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
            df = fetch_ohlcv(client, coin, interval="1h", window=window)
            df = add_indicators(df, coin, client)
            df = label_data(df)
            df.loc[:, "coin"] = coin
            all_data.append(df)

    df_all = pd.concat(all_data)
    df_all.to_csv("training_data.csv", index=False)
    print("📦 Data saved to training_data.csv")
    prepare_and_train(df_all)
