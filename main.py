# main.py

import os
import pandas as pd
from binance.client import Client
from data_utils import fetch_ohlcv
from strategy import generate_trade_signal
from trade_executor import execute_trade, get_client, get_wallet_summary
from alert import send_discord_alert

client = get_client()

coins = os.getenv("COINS", "BTCUSDT,ETHUSDT").split(",")
dry_run = os.getenv("DRY_RUN", "true").lower() == "true"
investment_per_trade = float(os.getenv("INVESTMENT_PER_TRADE", "1000"))

def run_bot():
    for coin in coins:
        try:
            df = fetch_ohlcv(client, coin, interval="1h", limit=60)[["close", "volume"]]
            signal_data = generate_trade_signal(df, coin, {
                "investment_per_trade": investment_per_trade,
                "dry_run": dry_run
            })

            # 🔍 Debugging features
            print(f"\n📊 Features used for {coin}:")
            print(f" - RSI: {signal_data['multi_rsi'].get('1h')}/{signal_data['multi_rsi'].get('4h')}/{signal_data['multi_rsi'].get('1d')}")
            print(f" - MACD: {signal_data['macd']['macd']}, Signal: {signal_data['macd']['signal']}")
            print(f" - Sentiment: {signal_data['sentiment']}")
            print(f" - Volume Spike: {signal_data['volume_spike']}")

            print(f"\n📈 {coin} - Signal: {signal_data['signal']}")
            for reason in signal_data["reasons"]:
                print(f" - {reason}")

            wallet_info = get_wallet_summary()

            message = (
                f"📢 **{coin} Signal: {signal_data['signal']}**\n"
                f"• RSI (1h/4h/1d): {signal_data['multi_rsi'].get('1h')}/{signal_data['multi_rsi'].get('4h')}/{signal_data['multi_rsi'].get('1d')}\n"
                f"• MACD: {signal_data['macd']['macd']} (Signal: {signal_data['macd']['signal']})\n"
                f"• Sentiment: {signal_data['sentiment']}\n"
                f"• Fear & Greed: {signal_data['fear_greed']}\n"
                f"• Order Book Imbalance: {signal_data['order_book_imbalance']}\n"
                f"• Volatility: {signal_data['volatility']}\n"
                f"• Whale Tx Score: {signal_data['whale_tx_score']}\n"
                f"• Volume Spike: {signal_data['volume_spike']}\n"
                f"• Reason(s): {' | '.join(signal_data['reasons'])}\n"
                f"🕒 Mode: {'DRY RUN' if dry_run else 'LIVE'}\n"
                f"💼 **Wallet Summary**\n{wallet_info}"
            )

            send_discord_alert(message)
            execute_trade(signal_data)

        except Exception as e:
            print(f"[❌ Error processing {coin}] {e}")

if __name__ == "__main__":
    run_bot()
