# trade_executor.py

import os
import datetime
import csv
from binance.client import Client
# Load environment variables
dry_run = os.getenv("DRY_RUN", "true").lower() == "true"
investment_per_trade = float(os.getenv("INVESTMENT_PER_TRADE", "1000"))
ledger = {}

# Initialize Binance client
def get_client():
    api_key = os.getenv("BINANCE_TEST_API_KEY")
    api_secret = os.getenv("BINANCE_TEST_API_SECRET")
    
    client = Client(api_key, api_secret, testnet=dry_run)
    return client

def execute_trade(signal_data: dict):
    coin = signal_data["coin"]
    signal = signal_data["signal"]
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if signal not in ["BUY", "SELL"]:
        print(f"💤 HOLD: No action taken for {coin}")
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
        log_trade(timestamp, coin, signal, investment_per_trade, signal_data, dry_run=dry_run)

    except Exception as e:
        print(f"[❌ ERROR placing order for {coin}] {e}")

def log_trade(timestamp, coin, signal, amount_usdt, signal_data, dry_run=True):
    log_file = os.getenv("LOG_FILE", "log.csv")
    file_exists = os.path.isfile(log_file)

    # Extract values
    actual_price = signal_data.get("current_price")
    predicted_price = signal_data.get("predicted_price")
    confidence_score = signal_data.get("confidence_score")
    adjusted_usdt = signal_data.get("adjusted_usdt", amount_usdt)
    risk_score = signal_data.get("risk_score")
    risk_level = signal_data.get("risk_level")

    # PnL (only for SELL)
    if signal == "SELL":
        try:
            pnl = (actual_price - predicted_price) * adjusted_usdt / predicted_price
            pnl = round(pnl, 2)
        except Exception:
            pnl = ""
    else:
        pnl = ""

    with open(log_file, mode="a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp", "coin", "signal", "amount_usdt",
                "actual_price", "predicted_price", "confidence_score", "pnl",
                "RSI_1h", "MACD", "Sentiment", "VolumeSpike",
                "risk_score", "risk_level", "mode"
            ])

        writer.writerow([
            timestamp, coin, signal, adjusted_usdt,
            actual_price, predicted_price, confidence_score, pnl,
            signal_data["multi_rsi"].get("1h"),
            signal_data["macd"]["macd"],
            signal_data["sentiment"],
            signal_data["volume_spike"],
            risk_score, risk_level,
            "DRY_RUN" if dry_run else "LIVE"
        ])

def execute_trade(signal_data: dict):
    global ledger

    coin = signal_data["coin"]
    signal = signal_data["signal"]
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    actual_price = signal_data["current_price"]

    if signal not in ["BUY", "SELL"]:
        print(f"💤 HOLD: No action taken for {coin}")
        return

    try:
        # === Adjust investment based on risk
        risk_level = signal_data.get("risk_level", "medium")
        multiplier = {
            "low": 1.5,
            "medium": 1.0,
            "high": 0.5
        }.get(risk_level, 1.0)

        adjusted_usdt = investment_per_trade * multiplier
        signal_data["adjusted_usdt"] = round(adjusted_usdt, 2)

        client = get_client()

        if signal == "BUY":
            qty = adjusted_usdt / actual_price
            ledger[coin] = {
                "buy_price": actual_price,
                "quantity": qty
            }
            print(f"[💰] {coin} BUY @ {actual_price} | Qty ≈ {qty:.6f} | Amount: {adjusted_usdt:.2f} USDT")

            if not dry_run:
                order = client.order_market_buy(symbol=coin, quoteOrderQty=adjusted_usdt)
                print(f"[✅ ORDER PLACED] {order}")

        elif signal == "SELL":
            if coin not in ledger:
                print(f"[❌] No BUY history for {coin} — can't calculate PnL.")
                return

            entry = ledger[coin]
            pnl = (actual_price - entry["buy_price"]) * entry["quantity"]
            signal_data["real_pnl"] = round(pnl, 2)

            print(f"[💸] {coin} SELL @ {actual_price} | Entry: {entry['buy_price']} | PnL: {pnl:.2f} USDT")

            if not dry_run:
                asset = coin.replace("USDT", "")
                balance = client.get_asset_balance(asset=asset)
                if balance and float(balance["free"]) > 0:
                    order = client.order_market_sell(symbol=coin, quantity=float(balance["free"]))
                    print(f"[✅ ORDER PLACED] {order}")

        log_trade(timestamp, coin, signal, investment_per_trade, signal_data, dry_run=dry_run)

    except Exception as e:
        print(f"[❌ ERROR placing order for {coin}] {e}")
        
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