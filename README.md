Advanced Stock Prediction Pipeline

This project implements a complete pipeline for stock market prediction using a multi-source dataset (prices and news sentiment) and a deep learning (LSTM) model. The goal is not just to predict price, but to build and evaluate a trading strategy based on those predictions.

Architecture

The pipeline is broken into modular scripts that handle each stage of the process:

Config (config.yml): A single file to manage all settings (tickers, dates, API keys, model parameters).

Data Ingestion (src/data_ingestion.py):

Fetches daily price data (OHLCV) from yfinance.

Fetches news headlines from NewsAPI.

Saves raw data to data/raw/.

Feature Engineering (src/feature_engineering.py):

Loads raw data.

Sentiment Analysis: Processes news headlines using VADER to get a daily compound sentiment score.

Technical Indicators: Generates indicators like RSI, MACD, and Bollinger Bands using pandas-ta.

Time Features: Creates features like day_of_week, month.

Merging: Combines all features into a single DataFrame.

Target: Defines the target as a binary classification: will the price be higher 1 day from now? (1 for UP, 0 for DOWN).

Scaling & Splitting: Splits data into training and testing sets based on a fixed date (no shuffling) and scales features using MinMaxScaler (fit only on training data).

Windowing: Converts the data into sequences (e.g., 30-day windows) for the LSTM.

Saves processed data to data/processed/ and the scaler to models/.

Model Definition (src/model.py):

Defines a stacked LSTM model architecture using tensorflow.keras.

Includes Dropout layers to prevent overfitting.

The final layer is a Dense layer with a sigmoid activation for binary (Up/Down) classification.

Training (src/train.py):

Loads the processed, windowed data.

Builds the model from src/model.py.

Uses EarlyStopping (to stop training when validation loss stops improving) and ModelCheckpoint (to save only the best version of the model).

Trains the model, validating on the test set.

Saves the final, best-performing model to models/stock_predictor.h5.

Backtesting (src/backtest.py):

This is the evaluation. It does not just check accuracy.

Loads the trained model and the test data.

Generates predictions (probabilities of an "UP" move).

Defines a simple strategy (e.g., BUY if prob > 0.55, SELL if prob < 0.45).

Uses the vectorbt library to simulate this strategy on the test set's prices.

Generates a full report of financial metrics: Total Return, Sharpe Ratio, Max Drawdown, etc.

Prediction (src/predict.py):

A simple script to load the saved model and scaler, pull the latest data for a ticker, and make a single prediction for the next day.

Project Structure

stock_prediction_pipeline/
├── config/
│   └── config.yml.example     # Example config, copy to config.yml
├── data/
│   ├── raw/                   # Raw data from APIs
│   └── processed/             # Processed data for the model
├── models/                    # Saved models and scalers
├── notebooks/
│   └── (Optional) EDA.ipynb   # For experimentation
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── feature_engineering.py
│   ├── model.py
│   ├── train.py
│   ├── backtest.py
│   └── predict.py
├── .gitignore
├── requirements.txt
└── README.md


How to Make This Work: A Step-by-Step Guide

Step 1: Setup

Clone the repository.

Create a Python virtual environment:

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install dependencies:

pip install -r requirements.txt


Get API Key:

Go to newsapi.org and get a free API key.

Configure the project:

Copy config/config.yml.example to config/config.yml.

Open config/config.yml and paste in your newsapi key.

You can also adjust the tickers or dates.

Step 2: Running the Pipeline

You must run the scripts in order.

Ingest Data:

python src/data_ingestion.py


(This may take time, especially for news. The free NewsAPI plan has limits, so for a long date range, you might need to run it in chunks or get a paid plan.)

Engineer Features:

python src/feature_engineering.py


(This will process the raw data, create all features, and save the model-ready .npz file).

Train the Model:

python src/train.py


(This will build the LSTM, train it on the training data, and save the best model to models/)

Evaluate the Strategy:

python src/backtest.py


(This is the moment of truth. It will print a full statistical report of your trading strategy's performance and may open a plot.)

Step 3: Make a New Prediction

Once the model is trained, you can run the prediction script:

python src/predict.py --ticker AAPL


(This will fetch the latest data for Apple, process it, and give you a prediction for the next day.)

Model Improvements & Future Work

This pipeline is a strong foundation. To make it even more advanced:

Better Sentiment: Use a pre-trained financial model like FinBERT instead of VADER for more nuanced sentiment analysis.

More Data: Add macroeconomic data (e.g., interest rates, CPI) as global features.

Better Model: Replace the LSTM with a Transformer (Encoder-only) architecture, which can be even better at finding complex long-range patterns.

Hyperparameter Tuning: Use a library like KerasTuner or Optuna to systematically find the best parameters (e.g., window_size, lstm_units, dropout_rate).

Strategy Optimization: The backtest.py script just uses a simple threshold. You could optimize this threshold or develop a more complex strategy (e.g., one that considers volatility).
