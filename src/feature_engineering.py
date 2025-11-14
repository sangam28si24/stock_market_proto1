import yaml
import pandas as pd
import numpy as np
import json
import os
import pandas_ta as ta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.preprocessing import MinMaxScaler
import joblib

def load_config():
    """Loads the config.yml file."""
    with open('config/config.yml', 'r') as f:
        return yaml.safe_load(f)

def load_raw_data(price_path, news_path):
    """Loads raw price and news data."""
    print("Loading raw data...")
    try:
        # Load prices, handling multi-index columns
        prices = pd.read_csv(price_path, header=[0, 1], index_col=0, parse_dates=True)
        # Flatten MultiIndex columns
        prices.columns = ['_'.join(col).strip() for col in prices.columns.values]
    except Exception as e:
        print(f"Error loading prices: {e}")
        # Try loading as single index
        prices = pd.read_csv(price_path, index_col=0, parse_dates=True)
        
    with open(news_path, 'r') as f:
        news = json.load(f)
    print("Raw data loaded.")
    return prices, news

def compute_sentiment_scores(news):
    """Computes daily sentiment scores from news articles."""
    print("Computing sentiment scores...")
    analyzer = SentimentIntensityAnalyzer()
    sentiment_data = []

    for ticker, articles in news.items():
        for article in articles:
            try:
                text = article.get('title', '') + " " + article.get('description', '')
                if not text.strip():
                    continue
                
                score = analyzer.polarity_scores(text)['compound']
                date = pd.to_datetime(article['publishedAt']).date()
                sentiment_data.append({'date': date, 'ticker': ticker, 'sentiment': score})
            except Exception as e:
                print(f"Error processing article: {e}")

    if not sentiment_data:
        print("No sentiment data could be processed.")
        return pd.DataFrame(columns=['date', 'ticker', 'sentiment']).set_index('date')

    sentiment_df = pd.DataFrame(sentiment_data)
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])
    
    # Aggregate sentiment by day and ticker (mean score)
    daily_sentiment = sentiment_df.groupby(['date', 'ticker'])['sentiment'].mean().reset_index()
    
    # Pivot to have dates as index and tickers as columns
    sentiment_pivot = daily_sentiment.pivot(index='date', columns='ticker', values='sentiment')
    sentiment_pivot.columns = [f"{col}_Sentiment" for col in sentiment_pivot.columns]
    
    print("Sentiment scores computed.")
    return sentiment_pivot

def create_features(prices, sentiment_df, config):
    """Creates technical indicators and time features."""
    print("Creating features...")
    
    cfg_feature = config['feature_params']
    all_features_df = pd.DataFrame()

    for ticker in config['tickers']:
        # Select columns for the current ticker
        ticker_cols = [col for col in prices.columns if col.startswith(ticker)]
        if not ticker_cols:
            print(f"No price data found for ticker: {ticker}")
            continue
            
        ticker_df = prices[ticker_cols].copy()
        # Rename columns to be generic (Open, High, Low, Close, Volume)
        ticker_df.columns = [col.split('_')[1] for col in ticker_df.columns]
        
        # 1. Technical Indicators
        ticker_df.ta.rsi(length=cfg_feature['ta_rsi_period'], append=True)
        ticker_df.ta.macd(append=True)
        ticker_df.ta.bbands(length=cfg_feature['ta_bbands_period'], append=True)
        ticker_df.ta.atr(length=cfg_feature['ta_atr_period'], append=True)
        
        # 2. Time Features
        ticker_df['day_of_week'] = ticker_df.index.dayofweek
        ticker_df['month'] = ticker_df.index.month
        
        # 3. Sentiment
        sentiment_col_name = f"{ticker}_Sentiment"
        if sentiment_col_name in sentiment_df.columns:
            ticker_df = ticker_df.join(sentiment_df[sentiment_col_name], how='left')
            # Forward fill missing sentiment (e.g., weekends, holidays)
            ticker_df[sentiment_col_name] = ticker_df[sentiment_col_name].fillna(method='ffill').fillna(0)
        else:
            ticker_df[sentiment_col_name] = 0.0 # No news found
            
        # 4. Target Variable
        target_days = cfg_feature['target_days']
        ticker_df['target_direction'] = (ticker_df['Close'].shift(-target_days) > ticker_df['Close']).astype(int)
        
        # Add ticker prefix back for merging
        ticker_df.columns = [f"{ticker}_{col}" for col in ticker_df.columns]
        
        if all_features_df.empty:
            all_features_df = ticker_df
        else:
            all_features_df = all_features_df.join(ticker_df, how='outer')

    # Drop rows with NaNs (e.g., from indicators or target shifting)
    all_features_df = all_features_df.dropna()
    
    print("Features created.")
    return all_features_df

def scale_and_split_data(df, config):
    """Splits data into train/test, scales features, and saves scaler."""
    print("Splitting and scaling data...")
    split_date = config['model_params']['train_test_split_date']
    
    train_df = df[df.index < pd.to_datetime(split_date)]
    test_df = df[df.index >= pd.to_datetime(split_date)]

    print(f"Training data: {train_df.shape[0]} samples")
    print(f"Testing data: {test_df.shape[0]} samples")

    # Identify feature and target columns
    target_cols = [col for col in df.columns if col.endswith('_target_direction')]
    feature_cols = [col for col in df.columns if col not in target_cols]
    
    # Save feature columns for prediction script
    os.makedirs('models', exist_ok=True)
    
    # Scale features
    scaler = MinMaxScaler()
    train_features_scaled = scaler.fit_transform(train_df[feature_cols])
    test_features_scaled = scaler.transform(test_df[feature_cols])
    
    # Save scaler and feature columns
    scaler_path = 'models/scaler_and_columns.pkl'
    joblib.dump({'scaler': scaler, 'columns': feature_cols}, scaler_path)
    print(f"Scaler and feature columns saved to {scaler_path}")
    
    # Create DataFrames with scaled features
    train_scaled_df = pd.DataFrame(train_features_scaled, columns=feature_cols, index=train_df.index)
    test_scaled_df = pd.DataFrame(test_features_scaled, columns=feature_cols, index=test_df.index)
    
    # Add targets back
    train_scaled_df = train_scaled_df.join(train_df[target_cols])
    test_scaled_df = test_scaled_df.join(test_df[target_cols])
    
    return train_scaled_df, test_scaled_df, feature_cols, target_cols

def create_sequences(data, targets, window_size):
    """Converts data into sequences for LSTM."""
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data.iloc[i:(i + window_size)].values)
        y.append(targets.iloc[i + window_size].values)
    return np.array(X), np.array(y)

def main():
    config = load_config()
    price_path = 'data/raw/stock_prices.csv'
    news_path = 'data/raw/stock_news.json'
    
    prices, news = load_raw_data(price_path, news_path)
    sentiment_df = compute_sentiment_scores(news)
    
    # Align price and sentiment indices
    # Resample sentiment to match price data (daily), forward fill
    all_dates = pd.date_range(start=prices.index.min(), end=prices.index.max(), freq='D')
    sentiment_df = sentiment_df.reindex(all_dates).fillna(method='ffill')
    # Now join with prices (which is only trading days)
    sentiment_df = sentiment_df.reindex(prices.index).fillna(method='ffill').fillna(0)
    
    features_df = create_features(prices, sentiment_df, config)
    
    train_df, test_df, feature_cols, target_cols = scale_and_split_data(features_df, config)
    
    window_size = config['feature_params']['window_size']
    
    # Create sequences for all tickers combined
    print("Creating sequences...")
    X_train, y_train = create_sequences(train_df[feature_cols], train_df[target_cols], window_size)
    X_test, y_test = create_sequences(test_df[feature_cols], test_df[target_cols], window_size)
    
    # Data for backtesting: Get the dates and prices that align with the test predictions
    # y_test corresponds to predictions *after* the window
    backtest_start_index = len(test_df) - len(y_test)
    backtest_dates = test_df.index[backtest_start_index:]
    
    # We need the *actual* close prices for backtesting, not scaled
    # Reload raw prices to get clean close prices
    raw_prices, _ = load_raw_data(price_path, news_path)
    
    # Flatten and get all close prices
    if isinstance(raw_prices.columns, pd.MultiIndex):
         close_prices = raw_prices.xs('Close', level=1, axis=1)
    else:
         close_prices = raw_prices[[col for col in raw_prices.columns if 'Close' in col]]
         
    # Align with backtest dates
    backtest_prices = close_prices.reindex(backtest_dates)
    
    # Save everything
    output_path = 'data/processed/model_data.npz'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save backtest prices and targets (y_test)
    # We will save prices as a DataFrame for easy lookup
    backtest_prices.to_csv('data/processed/backtest_prices.csv')
    
    np.savez(output_path, 
             X_train=X_train, y_train=y_train, 
             X_test=X_test, y_test=y_test)
    
    print(f"Processed data saved to {output_path}")
    print(f"Backtest prices saved to data/processed/backtest_prices.csv")
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

if __name__ == "__main__":
    main()