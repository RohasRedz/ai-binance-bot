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
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_absolute_error
import joblib

load_dotenv()

# Init API
api_key = os.getenv("BINANCE_TEST_API_KEY")
api_secret = os.getenv("BINANCE_TEST_API_SECRET")
api_url = os.getenv("BINANCE_API_URL") or "https://testnet.binance.vision/api"
coins = os.getenv("COINS", "BTCUSDT,ETHUSDT,BNBUSDT").split(",")
FEATURES = [
    "rsi_14", "rsi_28", "rsi_56",     # slope RSI on 1h
    "rsi_1h", "rsi_4h", "rsi_1d",     # multi-timeframe RSI
    "macd", "macd_signal",
    "volume_spike", "sentiment",
    "fear_greed", "order_book_imbalance", "volatility", "whale_tx_score"
]
client = Client(api_key, api_secret, testnet=False)
client.API_URL = 'https://api.binance.com/api'

def add_indicators(df_1h, coin, client):
    df = df_1h.copy()

    # === Local RSI slope on 1h ===
    df["rsi_14"] = RSIIndicator(df["close"], window=14).rsi()
    df["rsi_28"] = RSIIndicator(df["close"], window=28).rsi()
    df["rsi_56"] = RSIIndicator(df["close"], window=56).rsi()

    # === MACD (1h)
    macd = MACD(df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()

    # === Volume spike
    df["volume_avg"] = df["volume"].rolling(20).mean()
    df["volume_spike"] = (df["volume"] > df["volume_avg"]).astype(int)

    # === Volatility (ATR)
    atr = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=14)
    df["volatility"] = atr.average_true_range()

    # === Multi-Timeframe RSI
    def get_rsi(symbol, interval):
        try:
            candles = client.get_klines(symbol=symbol, interval=interval, limit=200)
            df_tmp = pd.DataFrame(candles, columns=[
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "num_trades",
                "taker_buy_base", "taker_buy_quote", "ignore"
            ])
            df_tmp["close"] = df_tmp["close"].astype(float)
            rsi_series = RSIIndicator(df_tmp["close"], window=14).rsi().dropna()
            print(f"[DEBUG] {symbol} @ {interval}: {len(candles)} candles")
            return round(rsi_series.iloc[-1], 2) if not rsi_series.empty else None
        except Exception as e:
            print(f"[⚠️ RSI error {symbol} @ {interval}] {e}")
            return None

    df["rsi_1h"] = get_rsi(coin, "1h")
    df["rsi_4h"] = get_rsi(coin, "4h")
    df["rsi_1d"] = get_rsi(coin, "1d")

    # === External signals
    df["sentiment"] = get_sentiment_score(coin)
    df["order_book_imbalance"] = calculate_orderbook_imbalance(coin, client)
    df["fear_greed"] = fetch_fear_greed_index()
    df["whale_tx_score"] = np.random.normal(loc=0, scale=0.1)

    # === Debug
    print(f"\n📊 {coin} Indicators Snapshot:")
    print(df.tail(1)[[
        "rsi_14", "rsi_28", "rsi_56",
        "rsi_1h", "rsi_4h", "rsi_1d",
        "macd", "volume_spike", "sentiment"
    ]].to_string(index=False))

    return df.dropna()

def label_classification(df, threshold=0.01):
    df = df.copy()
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

def label_regression(df):
    df = df.copy()
    df["target_price"] = df["close"].shift(-3)
    return df

def train_classifier(df):
    df = df.dropna()
    X = df[FEATURES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    clf = DecisionTreeClassifier(max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print("\n🧠 Classification Report:")
    print(classification_report(y_test, y_pred))
    joblib.dump(clf, "model_clf.pkl")
    print("✅ Classifier saved as model_clf.pkl")

def train_regressor(df):
    df = df.dropna()
    X = df[FEATURES]
    y = df["target_price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    reg = DecisionTreeRegressor(max_depth=6, random_state=42)
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    print(f"\n📈 Regression MAE: {mae:.2f}")
    joblib.dump(reg, "model_reg.pkl")
    print("✅ Regressor saved as model_reg.pkl")

if __name__ == "__main__":
    all_data = []
    windows = ["3 months ago UTC", "6 months ago UTC", "12 months ago UTC"]
    for coin in coins:
        for window in windows:
            print(f"📥 Fetching {coin} for window: {window}")
            df = fetch_ohlcv(client, coin, interval="1h", window=window)
            df = add_indicators(df, coin, client)
            df = label_classification(df)
            df = label_regression(df)
            df["coin"] = coin
            all_data.append(df)

    df_all = pd.concat(all_data)
    df_all.to_csv("training_data.csv", index=False)
    print("\n💾 Data saved to training_data.csv")

    train_classifier(df_all)
    train_regressor(df_all)