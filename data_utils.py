import pandas as pd
from binance.client import Client

def fetch_ohlcv(client: Client, symbol: str, interval="1h", limit=None, window=None):
    if window:
        klines = client.get_historical_klines(symbol, interval, window)
    else:
        klines = client.get_klines(symbol=symbol, interval=interval, limit=limit)
    
    df = pd.DataFrame(klines, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "num_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
    return df