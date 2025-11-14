import yaml
import numpy as np
import tensorflow as tf
from keras.src.callbacks import EarlyStopping
from keras.src.callbacks import ModelCheckpoint

import os
from src.model import build_model_v2 # Import the corrected model builder
import matplotlib.pyplot as plt

def load_config():
    """Loads the config.yml file."""
    with open('config/config.yml', 'r') as f:
        return yaml.safe_load(f)

def plot_history(history, output_path):
    """Plots and saves the training history."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Plot Loss
    ax1.plot(history.history['loss'], label='Train Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_ylabel('Loss (Binary Crossentropy)')
    ax1.legend()
    ax1.set_title('Model Loss')
    
    # Plot Accuracy
    ax2.plot(history.history['accuracy'], label='Train Accuracy')
    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.set_title('Model Accuracy')
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Training history plot saved to {output_path}")

def main():
    config = load_config()
    cfg_model = config['model_params']
    
    # Load processed data
    data_path = 'data/processed/model_data.npz'
    try:
        data = np.load(data_path)
        X_train, y_train = data['X_train'], data['y_train']
        X_test, y_test = data['X_test'], data['y_test']
    except Exception as e:
        print(f"Error loading data from {data_path}: {e}")
        print("Please run `src/feature_engineering.py` first.")
        return

    print(f"Data loaded: X_train {X_train.shape}, y_train {y_train.shape}")

    # Determine model input and output shapes
    input_shape = (X_train.shape[1], X_train.shape[2]) # (window_size, n_features)
    n_outputs = y_train.shape[1] # n_tickers

    print(f"Model Input Shape: {input_shape}")
    print(f"Model Output Shape (n_tickers): {n_outputs}")

    # Build the model
    model = build_model_v2(
        input_shape=input_shape,
        n_outputs=n_outputs,
        lstm_units=cfg_model['lstm_units'],
        dropout_rate=cfg_model['dropout_rate']
    )
    
    model.summary()
    
    # Define callbacks
    model_path = 'models/stock_predictor.h5'
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss', 
            patience=cfg_model['early_stopping_patience'],
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor='val_loss',
            save_best_only=True
        )
    ]
    
    # Train the model
    print("Starting model training...")
    history = model.fit(
        X_train,
        y_train,
        epochs=cfg_model['epochs'],
        batch_size=cfg_model['batch_size'],
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    
    print("Training complete.")
    print(f"Best model saved to {model_path}")
    
    # Plot and save training history
    plot_history(history, 'models/training_history.png')

if __name__ == "__main__":
    main()