import yaml
import pandas as pd
import yfinance as yf
from newsapi import NewsApiClient
import json
import os
from time import sleep

def load_config():
    """Loads the config.yml file."""
    with open('config/config.yml', 'r') as f:
        return yaml.safe_load(f)

def fetch_price_data(tickers, start, end, output_path):
    """Fetches historical stock price data from yfinance."""
    print(f"Fetching price data for {tickers} from {start} to {end}...")
    data = yf.download(tickers, start=start, end=end, group_by='ticker')
    
    # Ensure data/raw directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save data
    data.to_csv(output_path)
    print(f"Price data saved to {output_path}")

def fetch_news_data(queries, start, end, api_key, output_path):
    """Fetches news headlines from NewsAPI."""
    print("Fetching news data...")
    newsapi = NewsApiClient(api_key=api_key)
    all_articles = {}

    # Ensure data/raw directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    for ticker, query in queries.items():
        print(f"Fetching news for {ticker} ({query})...")
        try:
            # NewsAPI 'everything' endpoint
            articles = newsapi.get_everything(
                q=query,
                from_param=start,
                to=end,
                language='en',
                sort_by='publishedAt',
                page_size=100  # Max 100 per request
            )
            all_articles[ticker] = articles['articles']
            print(f"Found {len(articles['articles'])} articles for {ticker}.")
            # Free plan is limited. Be nice to the API.
            sleep(1) 
        except Exception as e:
            print(f"Error fetching news for {ticker}: {e}")
            if 'rateLimited' in str(e):
                print("Rate limited. Please wait and try again or get a paid plan.")
                break
    
    # Save all articles to a single JSON file
    with open(output_path, 'w') as f:
        json.dump(all_articles, f, indent=4)
    print(f"News data saved to {output_path}")

def main():
    config = load_config()
    
    tickers = config['tickers']
    start = config['data_params']['start_date']
    end = config['data_params']['end_date']
    news_queries = config['data_params']['news_queries']
    api_key = config['api_keys']['newsapi']

    price_output_path = 'data/raw/stock_prices.csv'
    news_output_path = 'data/raw/stock_news.json'

    if not os.path.exists(price_output_path):
        fetch_price_data(tickers, start, end, price_output_path)
    else:
        print(f"Price data already exists at {price_output_path}. Skipping.")

    if not os.path.exists(news_output_path):
        fetch_news_data(news_queries, start, end, api_key, news_output_path)
    else:
        print(f"News data already exists at {news_output_path}. Skipping.")

if __name__ == "__main__":
    main()