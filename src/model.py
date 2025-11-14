import tensorflow as tf
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Input

def build_model(input_shape, lstm_units, dropout_rate):
    """
    Builds a stacked LSTM model.
    
    Args:
    - input_shape (tuple): Shape of the input data (window_size, n_features)
    - lstm_units (list): List of integers for the units in each LSTM layer
    - dropout_rate (float): Dropout rate to apply
    
    Returns:
    - A compiled Keras model
    """
    model = Sequential()
    
    # Input layer
    model.add(Input(shape=input_shape))
    
    # Add LSTM layers
    for i, units in enumerate(lstm_units):
        return_sequences = (i < len(lstm_units) - 1) # Return sequences for all but last LSTM
        model.add(LSTM(units, return_sequences=return_sequences))
        model.add(Dropout(dropout_rate))
        
    # Add a dense layer
    model.add(Dense(32, activation='relu'))
    
    # Output layer
    # We have one output per ticker, so units = y_train.shape[1]
    # In this pipeline, y_train.shape[1] is the number of tickers
    # The 'create_sequences' function needs to be checked.
    
    # ---
    # REFINEMENT: The current pipeline combines all tickers into one big feature set.
    # This means y_train is (samples, num_tickers).
    # The model should predict for all tickers simultaneously.
    # ---
    
    # Let's check the shape of y_train from feature_engineering
    # y = np.array(y) -> y.shape will be (n_samples, n_tickers)
    # So, the output layer needs `units=n_tickers`
    
    # We can get n_tickers from the input_shape or pass it
    # Let's assume y_train will be (n_samples, n_tickers)
    # We need to get n_tickers into this function.
    # Let's pass n_outputs (n_tickers)
    
    print("Error in model.py: This script needs to be updated.")
    print("Rethinking model output shape...")
    
    # ---
    # PIVOT: The current feature engineering script (L241) creates
    # X_train, y_train = create_sequences(train_df[feature_cols], train_df[target_cols], window_size)
    # feature_cols = (n_tickers * n_features_per_ticker)
    # target_cols = (n_tickers)
    # So X_train.shape = (samples, window_size, n_features_total)
    # And y_train.shape = (samples, n_tickers)
    # This is correct. The model should have `n_tickers` outputs.
    # ---

    # Re-writing build_model to accept n_outputs
    
    pass # Remove this line
    
def build_model_v2(input_shape, n_outputs, lstm_units, dropout_rate):
    """
    Builds a stacked LSTM model.
    
    Args:
    - input_shape (tuple): Shape of input data (window_size, n_features_total)
    - n_outputs (int): Number of outputs (n_tickers)
    - lstm_units (list): List of integers for the units in each LSTM layer
    - dropout_rate (float): Dropout rate to apply
    
    Returns:
    - A compiled Keras model
    """
    model = Sequential()
    
    # Input layer
    model.add(Input(shape=input_shape))
    
    # Add LSTM layers
    for i, units in enumerate(lstm_units):
        return_sequences = (i < len(lstm_units) - 1) # Return sequences for all but last LSTM
        model.add(LSTM(units, return_sequences=return_sequences))
        model.add(Dropout(dropout_rate))
        
    # Add a dense layer
    model.add(Dense(32, activation='relu'))
    
    # Output layer
    model.add(Dense(n_outputs, activation='sigmoid')) # Sigmoid for binary classification
    
    model.compile(optimizer='adam', 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    
    print("Model compiled successfully.")
    return model