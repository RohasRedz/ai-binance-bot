# test_strategy.py

import pandas as pd
import yaml
from strategy import generate_trade_signal

# Load config
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)["strategy"]

# Dummy 60-row OHLCV DataFrame
df = pd.DataFrame({
    "close": [100 + i + (i % 5) * 2 for i in range(60)],
    "volume": [1000 + (i % 10) * 200 for i in range(60)]
})

result = generate_trade_signal(df, "BTC", config)

print(f"📢 Signal for {result['coin']}: {result['signal']}")
print("📊 Indicators:")
print(f"  RSI: {result['rsi']}")
print(f"  MACD: {result['macd']}")
print(f"  Sentiment: {result['sentiment']}")
print(f"  Volume Spike: {result['volume_spike']}")
print("🧠 Reasoning:")
for reason in result['reasons']:
    print(f" - {reason}")
