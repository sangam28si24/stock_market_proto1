import yaml
import numpy as np
import pandas as pd
import tensorflow as tf
import vectorbt as vbt
from src.model import build_model_v2 # Import to ensure custom objects are known (if any)

def load_config():
    """Loads the config.yml file."""
    with open('config/config.yml', 'r') as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    cfg_backtest = config['backtest_params']
    tickers = config['tickers']
    
    # Load test data and backtest prices
    print("Loading data for backtest...")
    try:
        data = np.load('data/processed/model_data.npz')
        X_test, y_test = data['X_test'], data['y_test']
        
        prices_df = pd.read_csv('data/processed/backtest_prices.csv', index_col=0, parse_dates=True)
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Please run `src/feature_engineering.py` first.")
        return

    # Load the trained model
    model_path = 'models/stock_predictor.h5'
    print(f"Loading model from {model_path}...")
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please run `src/train.py` first.")
        return

    # Generate predictions (probabilities)
    print("Generating predictions...")
    probas = model.predict(X_test) # Shape: (samples, n_tickers)
    
    # Create DataFrame for probabilities
    proba_df = pd.DataFrame(probas, index=prices_df.index, columns=tickers)
    
    # --- Define Trading Strategy ---
    # Create signal DataFrames based on thresholds
    print("Defining trading strategy...")
    entry_threshold = cfg_backtest['entry_threshold']
    exit_threshold = cfg_backtest['exit_threshold']
    
    entries = proba_df > entry_threshold
    exits = proba_df < exit_threshold
    
    # --- Run Backtest with vectorbt ---
    print("Running backtest with vectorbt...")
    
    # Ensure prices DataFrame has the same columns as signals
    prices_df = prices_df[tickers]

    # Run portfolio simulation
    # freq='D' assumes daily data
    pf = vbt.Portfolio.from_signals(
        prices_df,
        entries,
        exits,
        freq='D',
        init_cash=cfg_backtest['initial_cash'],
        fees=0.001, # Example 0.1% fee
        slippage=0.001 # Example 0.1% slippage
    )
    
    # --- Show Results ---
    print("\n--- Backtest Results ---")
    
    # Get overall portfolio stats
    stats = pf.stats()
    print(stats)
    
    # Get stats per ticker
    ticker_stats = pf.deep_getattr('stats')
    print("\n--- Stats per Ticker ---")
    print(ticker_stats)

    # Plot the portfolio performance
    print("Generating performance plot...")
    fig = pf.plot()
    fig.show()
    # You can also save the plot
    # fig.write_image('models/backtest_performance.png')

if __name__ == "__main__":
    main()