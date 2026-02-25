"""
Project: Nasdaq Sentiment Analysis & Contrarian Strategy Backtest
Description: Analyze news sentiment (FinBERT) and test contrarian trading strategy on QQQ
Author: maxzhanggg
Date: 2026-02-25
Dependencies: pandas, numpy, yfinance, gnews, transformers, torch, matplotlib, seaborn, statsmodels, tqdm
"""

import pandas as pd
import numpy as np
import yfinance as yf
from gnews import GNews
from transformers import BertTokenizer, BertForSequenceClassification, pipeline
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta
import time
import random
from statsmodels.tsa.stattools import grangercausalitytests
from tqdm import tqdm

# Global Configuration
DEVICE = 0 if torch.cuda.is_available() else -1
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
KEYWORDS = ["Nasdaq", "Artificial Intelligence", "Nvidia", "Apple"]

def get_finbert_sentiment(keywords, start_date, end_date):
    """
    Fetch news articles and calculate sentiment scores using FinBERT model (with anti-blocking strategies).
    
    Args:
        keywords (list): List of keywords for news search
        start_date (str): Start date in "YYYY-MM-DD" format
        end_date (str): End date in "YYYY-MM-DD" format
    
    Returns:
        pd.Series: Daily average FinBERT sentiment scores indexed by trade date
    """
    print("Initializing FinBERT model...")
    try:
        tokenizer = BertTokenizer.from_pretrained('yiyanghkust/finbert-tone')
        model = BertForSequenceClassification.from_pretrained('yiyanghkust/finbert-tone')
        nlp = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=DEVICE)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return pd.Series()

    print(f"Starting anti-blocking data fetching ({start_date} ~ {end_date})...")
    all_articles = []
    
    # Time slicing (90 days per chunk) for anti-blocking strategy
    current_start = pd.to_datetime(start_date)
    final_end = pd.to_datetime(end_date)
    chunks = []
    while current_start < final_end:
        current_end = current_start + timedelta(days=90)
        if current_end > final_end:
            current_end = final_end
        chunks.append((current_start, current_end))
        current_start = current_end + timedelta(days=1)

    for chunk_start, chunk_end in tqdm(chunks, desc="Fetching progress"):
        google_news = GNews(language='en', start_date=chunk_start, end_date=chunk_end)
        for key in keywords:
            try:
                # Random sleep to simulate human behavior (anti-blocking)
                time.sleep(random.uniform(2, 4)) 
                news = google_news.get_news(key)
                if news:
                    all_articles.extend(news)
            except Exception:
                pass
        time.sleep(3)  # Mandatory sleep between chunks

    if not all_articles:
        print("No data fetched, check network or GNews library status.")
        return pd.Series()

    # Data cleaning
    df = pd.DataFrame(all_articles).drop_duplicates(subset=['title'])
    df['published date'] = pd.to_datetime(df['published date'], errors='coerce')
    df.dropna(subset=['published date'], inplace=True)
    
    # Align timezone (UTC -> US/Eastern)
    try:
        if df['published date'].dt.tz is None:
            df['published date'] = df['published date'].dt.tz_localize('UTC')
        else:
            df['published date'] = df['published date'].dt.tz_convert('UTC')
        df['published date'] = df['published date'].dt.tz_convert('US/Eastern')
    except Exception:
        pass

    # Assign to next trading day if published after 4 PM (US/Eastern)
    df['Trade_Date'] = df['published date'].apply(
        lambda x: x.date() + timedelta(days=1) if x.hour >= 16 else x.date()
    )

    print(f"Processing sentiment scores (total {len(df)} articles)...")
    titles = df['title'].tolist()
    results = []
    # Batch inference (truncate to 512 tokens for FinBERT limit)
    for i in range(0, len(titles), 32):
        batch = titles[i:i+32]
        batch = [t[:512] for t in batch]
        try:
            results.extend(nlp(batch))
        except Exception:
            results.extend([{'label': 'Neutral'}] * len(batch))
            
    # Convert sentiment labels to numerical scores
    sentiment_map = {'Positive': 1, 'Neutral': 0, 'Negative': -1}
    df['FinBERT_Score'] = [sentiment_map.get(r['label'], 0) for r in results]
    
    # Aggregate by trade date
    return df.groupby('Trade_Date')['FinBERT_Score'].mean()

def run_full_pipeline():
    """
    Full pipeline execution: sentiment analysis → market data fetching → causality test → visualization → strategy backtest
    """
    # 1. Get sentiment data
    series_sentiment = get_finbert_sentiment(KEYWORDS, START_DATE, END_DATE)
    if series_sentiment.empty:
        return

    # 2. Fetch market data (QQQ: Nasdaq ETF, ^VXN: Nasdaq Volatility Index)
    print("\nFetching Nasdaq market data (QQQ)...")
    df_market = yf.download(["QQQ", "^VXN"], start=START_DATE, end=END_DATE)['Close']
    # Compatibility with new yfinance version (MultiIndex columns)
    if isinstance(df_market.columns, pd.MultiIndex):
        df_market.columns = ['QQQ_Close', 'VXN_Close']
    else:
        df_market.columns = ['QQQ_Close', 'VXN_Close']
        
    # Normalize datetime index (remove timezone)
    df_market.index = pd.to_datetime(df_market.index).tz_localize(None).normalize()
    
    # 3. Data merging and preprocessing
    df_daily = df_market.join(series_sentiment, how='left')
    df_daily.rename(columns={'FinBERT_Score': 'Micro_Sentiment'}, inplace=True)
    
    # Fill missing sentiment values (forward fill)
    df_daily['Micro_Sentiment'] = df_daily['Micro_Sentiment'].replace(0, np.nan).ffill()
    df_daily.dropna(inplace=True)
    
    # Construct returns and lagged sentiment features
    df_daily['QQQ_Returns'] = np.log(df_daily['QQQ_Close'] / df_daily['QQQ_Close'].shift(1))
    df_daily['Sentiment_Lag1'] = df_daily['Micro_Sentiment'].shift(1)
    df_daily.dropna(inplace=True)

    # 4. Statistical validation: Granger Causality Test
    print("\nPerforming Granger Causality Test...")
    try:
        data_for_test = df_daily[['QQQ_Returns', 'Sentiment_Lag1']]
        grangercausalitytests(data_for_test, maxlag=5, verbose=True)
    except Exception as e:
        print(f"Granger test skipped: {e}")

    # 5. Visualization 1: QQQ Price vs AI Sentiment
    print("\nGenerating visualization 1/2...")
    plt.figure(figsize=(12, 6))
    ax1 = plt.gca()
    ax1.plot(df_daily.index, df_daily['QQQ_Close'], color='navy', alpha=0.6, label='QQQ Price')
    ax1.set_ylabel('QQQ Price')
    ax2 = ax1.twinx()
    ax2.plot(df_daily.index, df_daily['Micro_Sentiment'].rolling(7).mean(), 
             color='crimson', label='AI Sentiment (7D MA)')
    ax2.set_ylabel('Sentiment Score')
    plt.title('Nasdaq Price vs AI News Sentiment')
    plt.legend(loc='upper left')
    plt.savefig('fig1_price_sentiment.png', dpi=300)
    print("Figure 1 saved: fig1_price_sentiment.png")

    # 6. Strategy Backtest: Contrarian Trading Strategy
    print("\nPerforming contrarian trading strategy backtest...")
    df_strat = df_daily.copy()
    
    # Contrarian strategy logic:
    # - Short QQQ if lagged sentiment > 0 (bullish news)
    # - Long QQQ if lagged sentiment < 0 (bearish news)
    df_strat['Signal'] = np.where(df_strat['Sentiment_Lag1'] > 0, -1, 1)
    
    # Calculate strategy returns
    df_strat['Strategy_Returns'] = df_strat['Signal'] * df_strat['QQQ_Returns']
    
    # Calculate cumulative returns
    df_strat['Cum_Market'] = np.cumsum(df_strat['QQQ_Returns'])
    df_strat['Cum_Strategy'] = np.cumsum(df_strat['Strategy_Returns'])
    
    # Visualization 2: Cumulative Returns Comparison
    plt.figure(figsize=(12, 6))
    plt.plot(df_strat.index, df_strat['Cum_Market'], color='gray', linestyle='--', 
             label='Buy & Hold (Market)')
    plt.plot(df_strat.index, df_strat['Cum_Strategy'], color='crimson', linewidth=2, 
             label='Sentiment Contrarian Strategy')
    plt.title('Strategy Backtest: Sentiment vs Market Returns')
    plt.ylabel('Cumulative Log Returns')
    plt.legend()
    plt.savefig('fig2_strategy_backtest.png', dpi=300)
    print("Figure 2 saved: fig2_strategy_backtest.png")
    
    print("\nFull pipeline execution completed!")

if __name__ == "__main__":
    run_full_pipeline()