import yaml
import numpy as np
import pandas as pd
import pandas_ta as ta
import yfinance as yf
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import tensorflow as tf
import joblib
import argparse
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

def load_config():
    """Loads the config.yml file."""
    with open('config/config.yml', 'r') as f:
        return yaml.safe_load(f)

def fetch_prediction_data(ticker, config):
    """Fetches the last N days of data needed for a single prediction."""
    print(f"Fetching latest data for {ticker}...")
    cfg_feature = config['feature_params']
    cfg_data = config['data_params']
    
    # Need window_size + buffer for indicators (e.g., 50 days for MACD/BBands)
    buffer_days = 75 
    start_date = (datetime.now() - timedelta(days=buffer_days)).strftime('%Y-%m-%d')
    
    # 1. Fetch Prices
    prices = yf.download(ticker, start=start_date)
    
    # 2. Fetch News
    newsapi = NewsApiClient(api_key=config['api_keys']['newsapi'])
    query = cfg_data['news_queries'].get(ticker, ticker)
    news_articles = newsapi.get_everything(
        q=query,
        from_param=(datetime.now() - timedelta(days=2)).strftime('%Y-%m-%d'),
        language='en',
        sort_by='publishedAt',
        page_size=100
    )['articles']
    
    print(f"Fetched {len(prices)} price points and {len(news_articles)} articles.")
    return prices, news_articles

def process_prediction_features(ticker, prices, news, config, scaler_data):
    """Applies the exact same feature engineering as the training pipeline."""
    print("Processing features for prediction...")
    cfg_feature = config['feature_params']
    
    # 1. Process Sentiment
    analyzer = SentimentIntensityAnalyzer()
    sentiment_data = []
    for article in news:
        text = article.get('title', '') + " " + article.get('description', '')
        if text.strip():
            score = analyzer.polarity_scores(text)['compound']
            date = pd.to_datetime(article['publishedAt']).date()
            sentiment_data.append({'date': date, 'sentiment': score})
    
    if sentiment_data:
        sentiment_df = pd.DataFrame(sentiment_data)
        sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])
        daily_sentiment = sentiment_df.groupby('date')['sentiment'].mean()
    else:
        daily_sentiment = pd.Series(dtype=float)

    # Reindex sentiment to match price index, ffill, and fillna
    daily_sentiment = daily_sentiment.reindex(prices.index, method='ffill').fillna(method='ffill').fillna(0)
    prices[f'{ticker}_Sentiment'] = daily_sentiment
    
    # 2. Technical Indicators
    prices.ta.rsi(length=cfg_feature['ta_rsi_period'], append=True)
    prices.ta.macd(append=True)
    prices.ta.bbands(length=cfg_feature['ta_bbands_period'], append=True)
    prices.ta.atr(length=cfg_feature['ta_atr_period'], append=True)
    
    # 3. Time Features
    prices['day_of_week'] = prices.index.dayofweek
    prices['month'] = prices.index.month
    
    # 4. Align and Scale
    
    # Rename columns to match the training format
    # This is a bit brittle and depends on the feature_engineering script.
    # A more robust pipeline would save and load the exact column names.
    
    # Let's load the scaler and columns
    scaler = scaler_data['scaler']
    feature_columns = scaler_data['columns']
    
    # Create a feature DataFrame with the *exact* columns expected by the scaler
    pred_features_df = pd.DataFrame(index=prices.index)
    
    # Map raw prices to the feature columns
    # This is a simplified example. The actual feature_engineering script
    # created prefixed columns (e.g., 'AAPL_Close').
    # Our prediction script must do the same.
    
    # Let's rebuild the feature DataFrame to match the training format
    df = prices.copy()
    
    # Rename base columns for consistency
    df.rename(columns={'Open': f'{ticker}_Open', 'High': f'{ticker}_High', 
                         'Low': f'{ticker}_Low', 'Close': f'{ticker}_Close', 
                         'Adj Close': f'{ticker}_Adj Close', 'Volume': f'{ticker}_Volume'}, 
              inplace=True)
    
    # Rename TA columns
    df.rename(columns={
        f"RSI_{cfg_feature['ta_rsi_period']}": f"{ticker}_RSI_{cfg_feature['ta_rsi_period']}",
        f"MACD_12_26_9": f"{ticker}_MACD_12_26_9",
        f"MACDh_12_26_9": f"{ticker}_MACDh_12_26_9",
        f"MACDs_12_26_9": f"{ticker}_MACDs_12_26_9",
        f"BBL_{cfg_feature['ta_bbands_period']}_2.0": f"{ticker}_BBL_{cfg_feature['ta_bbands_period']}_2.0",
        f"BBM_{cfg_feature['ta_bbands_period']}_2.0": f"{ticker}_BBM_{cfg_feature['ta_bbands_period']}_2.0",
        f"BBU_{cfg_feature['ta_bbands_period']}_2.0": f"{ticker}_BBU_{cfg_feature['ta_bbands_period']}_2.0",
        f"BBP_{cfg_feature['ta_bbands_period']}_2.0": f"{ticker}_BBP_{cfg_feature['ta_bbands_period']}_2.0",
        f"ATRr_{cfg_feature['ta_atr_period']}": f"{ticker}_ATRr_{cfg_feature['ta_atr_period']}",
        'day_of_week': f'{ticker}_day_of_week',
        'month': f'{ticker}_month'
    }, inplace=True)
    
    # Recreate the full feature DataFrame, filling missing ticker cols with 0
    final_features = pd.DataFrame(columns=feature_columns, index=df.index)
    
    for col in feature_columns:
        if col in df.columns:
            final_features[col] = df[col]
        else:
            final_features[col] = 0.0 # This ticker's data wasn't in the column
            
    # Drop NaNs from indicator calculations
    final_features = final_features.dropna()
    
    if len(final_features) < cfg_feature['window_size']:
        raise ValueError("Not enough data to create a full window after processing.")
        
    # Get the last `window_size` rows
    window_data = final_features.iloc[-cfg_feature['window_size']:]
    
    # Scale the data
    scaled_data = scaler.transform(window_data)
    
    # Reshape for LSTM: (1, window_size, n_features)
    return np.expand_dims(scaled_data, axis=0), feature_columns

def main(ticker):
    config = load_config()
    
    if ticker not in config['tickers']:
        print(f"Warning: Ticker {ticker} was not in the original training set.")
        print("Model predictions may be unreliable.")
    
    # Load scaler and feature column list
    try:
        scaler_data = joblib.load('models/scaler_and_columns.pkl')
    except Exception as e:
        print(f"Error loading scaler: {e}")
        print("Please run `src/feature_engineering.py` first.")
        return

    # Load model
    try:
        model = tf.keras.models.load_model('models/stock_predictor.h5')
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please run `src/train.py` first.")
        return
        
    # Fetch and process data
    prices, news = fetch_prediction_data(ticker, config)
    input_data, feature_columns = process_prediction_features(ticker, prices, news, config, scaler_data)

    # Make prediction
    probability = model.predict(input_data)[0]
    
    # Find the column index for this ticker's prediction
    try:
        ticker_index = config['tickers'].index(ticker)
        ticker_prob = probability[ticker_index]
        
        prediction = "UP" if ticker_prob > 0.5 else "DOWN"
        
        print("\n--- Prediction ---")
        print(f"Ticker: {ticker}")
        print(f"Predicted Direction: {prediction}")
        print(f"Confidence (Probability of UP): {ticker_prob:.2%}")
        
    except ValueError:
        print(f"Could not find ticker {ticker} in the model's output list.")
        print("Full probability vector:")
        print(dict(zip(config['tickers'], probability)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, required=True, help="Stock ticker symbol to predict (e.g., AAPL)")
    args = parser.parse_args()
    
    main(args.ticker)