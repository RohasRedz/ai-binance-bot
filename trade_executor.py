# trade_executor.py

import os
import datetime
import csv
from binance.client import Client

# Load environment variables
api_key = os.environ["BINANCE_API_KEY"]
api_secret = os.environ["BINANCE_API_SECRET"]
dry_run = os.getenv("DRY_RUN", "true").lower() == "true"
investment_per_trade = float(os.getenv("INVESTMENT_PER_TRADE", "1000"))

# Initialize Binance client
def get_client():
    api_key = os.getenv("BINANCE_API_KEY")
    api_secret = os.getenv("BINANCE_API_SECRET")
    api_url = os.getenv("BINANCE_API_URL") or "https://api.binance.com/api"
    client = Client(api_key, api_secret)
    client.API_URL = api_url
    return client

def execute_trade(signal_data: dict):
    coin = signal_data["coin"]
    signal = signal_data["signal"]
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if signal not in ["BUY", "SELL"]:
        print(f"💤 HOLD: No action taken for {coin}")
        return

    if dry_run:
        print(f"[💡 DRY RUN] {signal} {investment_per_trade} USDT worth of {coin}")
        log_trade(timestamp, coin, signal, investment_per_trade, signal_data, dry_run=True)
        return

    try:
        if signal == "BUY":
            order = get_client().order_market_buy(symbol=coin, quoteOrderQty=investment_per_trade)
        elif signal == "SELL":
            asset = coin.replace("USDT", "")
            balance = get_client().get_asset_balance(asset=asset)
            if balance and float(balance["free"]) > 0:
                order = get_client().order_market_sell(symbol=coin, quantity=float(balance["free"]))
            else:
                print(f"[❌] Not enough balance to sell {coin}")
                return

        print(f"[✅ ORDER PLACED] {order}")
        log_trade(timestamp, coin, signal, investment_per_trade, signal_data, dry_run=False)

    except Exception as e:
        print(f"[❌ ERROR placing order for {coin}] {e}")

def log_trade(timestamp, coin, signal, amount_usdt, signal_data, dry_run=True):
    log_file = os.getenv("LOG_FILE", "log.csv")
    with open(log_file, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            timestamp, coin, signal, amount_usdt,
            signal_data["rsi"], signal_data["macd"]["macd"], signal_data["sentiment"],
            signal_data["volume_spike"], "DRY_RUN" if dry_run else "LIVE"
        ])
        
def get_wallet_summary(assets=["USDT", "BTC", "ETH", "BNB"]):
    summary = []
    try:
        for asset in assets:
            bal = get_client().get_asset_balance(asset=asset)
            if bal and (float(bal['free']) > 0 or float(bal['locked']) > 0):
                summary.append(f"{asset}: {bal['free']} free / {bal['locked']} locked")
    except Exception as e:
        summary.append(f"[⚠️ Wallet Error] {e}")
    return "\n".join(summary)