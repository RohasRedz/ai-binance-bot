# sentiment.py (Gemini + Reddit using env vars)

import feedparser 
import os
import re
from dotenv import load_dotenv
import google.generativeai as genai
import praw
import requests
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

def fetch_coindesk_headlines(coin, limit=5):
    rss_url = "https://www.coindesk.com/arc/outboundfeeds/rss/"
    feed = feedparser.parse(rss_url)
    headlines = []

    for entry in feed.entries:
        title = entry.title
        summary = entry.summary
        if coin.lower() in title.lower() or coin.lower() in summary.lower():
            headlines.append(f"[NEWS] {title} - {summary}")
        if len(headlines) >= limit:
            break

    return headlines

def get_fear_and_greed_index() -> float:
    try:
        response = requests.get("https://api.alternative.me/fng/")
        data = response.json()
        score = float(data["data"][0]["value"])
        return score
    except Exception as e:
        print(f"[⚠️ Fear & Greed API Error] {e}")

def fetch_reddit_posts(coin, limit=10):
    subreddit = reddit.subreddit("CryptoCurrency")
    posts = subreddit.search(coin, limit=limit, sort="new")
    return [f"[REDDIT] {post.title} {post.selftext}" for post in posts]

def analyze_sentiment_gemini(coin, texts):
    combined_text = "\n".join(texts[:10])
    prompt = f"""
You are a crypto trading analyst.

Below are a mix of Reddit user posts and recent news headlines about {coin}. Your task is to evaluate the overall market sentiment about {coin} based on both social opinion and news events.

Based on your analysis, return a single sentiment score between -1 (strongly bearish) and +1 (strongly bullish).

Strictly output just the number, no explanation.

{combined_text}
"""
    try:
        response = model.generate_content(prompt)
        return round(float(response.text.strip()), 2)
    except Exception as e:
        print(f"[❌ Gemini Error for {coin}] {e}")
        return 0.0

def get_sentiment_score(coin):
    reddit_posts = fetch_reddit_posts(coin)
    news_headlines = fetch_coindesk_headlines(coin)
    all_posts = reddit_posts + news_headlines
    return analyze_sentiment_gemini(coin, all_posts)

