# scheduler.py

import time
import os
from main import run_bot

# Get interval from env (default 60 minutes)
interval_min = int(os.getenv("SCHEDULER_INTERVAL_MINUTES", 60))

while True:
    print("⏱ Running bot...")
    run_bot()
    print(f"✅ Sleeping {interval_min} minutes...\n")
    time.sleep(interval_min * 60)
