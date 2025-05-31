import requests
import os

# Get webhook from environment variable
DISCORD_WEBHOOK_URL = os.environ["DISCORD_WEBHOOK"]

def send_discord_alert(message: str):
    data = {
        "content": message
    }

    try:
        response = requests.post(DISCORD_WEBHOOK_URL, json=data)
        if response.status_code == 204:
            print("[✅ Discord Alert Sent]")
        else:
            print(f"[❌ Discord Error] {response.status_code} - {response.text}")
    except Exception as e:
        print(f"[❌ Exception] {e}")