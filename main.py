# main.py

import os
import pandas as pd
from binance.client import Client
from strategy import generate_trade_signal
from trade_executor import execute_trade, get_wallet_summary
from alert import send_discord_alert

# Load Binance credentials from environment
client = Client(
    api_key=os.environ["BINANCE_API_KEY"],
    api_secret=os.environ["BINANCE_API_SECRET"]
)
client.API_URL = os.environ['BINANCE_API_URL'] if 'BINANCE_API_URL' in os.environ else "https://testnet.binance.vision/api"

# Load strategy settings from environment
coins = os.getenv("COINS", "BTCUSDT,ETHUSDT").split(",")
dry_run = os.getenv("DRY_RUN", "true").lower() == "true"
investment_per_trade = float(os.getenv("INVESTMENT_PER_TRADE", "1000"))

def fetch_ohlcv(coin, interval="1h", limit=60):
    klines = client.get_klines(symbol=coin, interval=interval, limit=limit)
    df = pd.DataFrame(klines, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "num_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    return df[["close", "volume"]]

def run_bot():
    for coin in coins:
        try:
            df = fetch_ohlcv(coin)
            # Pass full context needed by strategy
            signal_data = generate_trade_signal(df, coin, {
                "investment_per_trade": investment_per_trade,
                "dry_run": dry_run
            })

            # Log to console
            print(f"\n📈 {coin} - Signal: {signal_data['signal']}")
            for reason in signal_data["reasons"]:
                print(f" - {reason}")

            # Discord Alert
            message = (
                f"📢 **{coin} Signal: {signal_data['signal']}**\n"
                f"• RSI: {signal_data['rsi']}\n"
                f"• MACD: {signal_data['macd']['macd']} (Signal: {signal_data['macd']['signal']})\n"
                f"• Sentiment: {signal_data['sentiment']}\n"
                f"• Volume Spike: {signal_data['volume_spike']}\n"
                f"• Reason(s): {' | '.join(signal_data['reasons'])}\n"
                f"🕒 Mode: {'DRY RUN' if dry_run else 'LIVE'}"
            )

            wallet_info = get_wallet_summary()
            send_discord_alert(message)

            # Execute trade
            execute_trade(signal_data)

        except Exception as e:
            print(f"[❌ Error processing {coin}] {e}")

if __name__ == "__main__":
    run_bot()
