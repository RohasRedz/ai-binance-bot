# sentiment.py (Gemini + Reddit using env vars)

import os
import re
from dotenv import load_dotenv
import google.generativeai as genai
import praw

# Load .env variables
load_dotenv()

# Gemini setup
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-2.0-flash")

# Reddit setup
reddit = praw.Reddit(
    client_id=os.environ["REDDIT_CLIENT_ID"],
    client_secret=os.environ["REDDIT_CLIENT_SECRET"],
    user_agent="binance-bot"
)

def fetch_reddit_posts(coin, limit=10):
    subreddit = reddit.subreddit("CryptoCurrency")
    posts = subreddit.search(coin, limit=limit, sort="new")
    return [post.title + " " + post.selftext for post in posts]

def analyze_sentiment_gemini(coin, texts):
    combined_text = "\n".join(texts[:10])
    prompt = f"""
You are a crypto analyst. Analyze the following Reddit posts about {coin}:

{combined_text}

Return only a sentiment score between -1 (bearish) to +1 (bullish).
Strictly output a single number. No explanation. No labels. Example: 0.4 or -0.8
"""

    try:
        response = model.generate_content(prompt)
        score_text = response.text.strip()

        # Extract only the float value from the output
        match = re.search(r"-?\d+\.\d+", score_text)
        if match:
            score = float(match.group())
            return round(score, 2)
        else:
            print(f"[❌ Gemini Parsing Error for {coin}] Could not extract float from:\n{score_text}")
            return 0.0

    except Exception as e:
        print(f"[❌ Gemini Error for {coin}] {e}")
        return 0.0

def get_sentiment_score(coin):
    reddit_posts = fetch_reddit_posts(coin)
    return analyze_sentiment_gemini(coin, reddit_posts)
