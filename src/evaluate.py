import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from src.models import LSTMModel, XGBoostBaseline

def calculate_mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def calculate_quantile_loss(y_true, y_pred, quantile):
    errors = y_true - y_pred
    return np.mean(np.maximum(quantile * errors, (quantile - 1) * errors))

def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting evaluation on {device}...")
    
    # Load configuration and best params
    with open("results/best_params.json", "r") as f:
        best_params = json.load(f)
    
    # Load data for evaluation (last fold test set)
    df = pd.read_csv("data/processed/energy_features.csv", index_col=0)
    df.index = pd.to_datetime(df.index)
    
    # Assuming the last fold evaluation
    # For simplicity, we use the last 10% of data as test set
    test_size = int(len(df) * 0.1)
    df_test = df.iloc[-test_size:]
    
    # Load scalers
    # We use the scalers from the last fold for simplicity
    fold = 2 # Best fold or last fold
    scaler_X = joblib.load(f"results/scaler_X_fold_{fold}.pkl")
    scaler_y = joblib.load(f"results/scaler_y_fold_{fold}.pkl")
    
    X_test_raw = df_test.values
    y_test_raw = df_test['Global_active_power'].values.reshape(-1, 1)
    
    X_test_scaled = scaler_X.transform(X_test_raw)
    y_test_scaled = scaler_y.transform(y_test_raw)
    
    # 1. Deep Learning Model Evaluation
    model = LSTMModel(
        input_size=df.shape[1],
        hidden_size=best_params['hidden_size'],
        num_layers=best_params['num_layers'],
        output_size=1
    )
    model.load_state_dict(torch.load(f"results/best_model_fold_{fold}.pth", map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    
    # Prepare sequence data for LSTM
    seq_len = best_params['sequence_length']
    X_seq = []
    y_true = []
    
    for i in range(len(X_test_scaled) - seq_len):
        X_seq.append(X_test_scaled[i:i+seq_len])
        y_true.append(y_test_raw[i+seq_len])
        
    X_seq = torch.tensor(np.array(X_seq), dtype=torch.float32).to(device)
    y_true = np.array(y_true).flatten()
    
    # Generate forecasts with uncertainty
    mean_pred_scaled, lower_scaled, upper_scaled = model.predict_with_uncertainty(X_seq)
    
    # Inverse transform predictions
    mean_pred = scaler_y.inverse_transform(mean_pred_scaled).flatten()
    lower_bound = scaler_y.inverse_transform(lower_scaled).flatten()
    upper_bound = scaler_y.inverse_transform(upper_scaled).flatten()
    
    # Metrics for DL Model
    dl_metrics = {
        "mae": float(mean_absolute_error(y_true, mean_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, mean_pred))),
        "mape": float(calculate_mape(y_true, mean_pred)),
        "quantile_loss_p50": float(calculate_quantile_loss(y_true, mean_pred, 0.5)),
        "quantile_loss_p95": float(calculate_quantile_loss(y_true, mean_pred, 0.95))
    }
    
    # 2. Baseline Model Evaluation (XGBoost)
    # Simple training for baseline on the first 90%
    df_train_baseline = df.iloc[:-test_size]
    X_train_b = df_train_baseline.values
    y_train_b = df_train_baseline['Global_active_power'].values
    
    baseline = XGBoostBaseline()
    baseline.train(X_train_b, y_train_b)
    
    # Baseline predictions
    # Note: Baseline doesn't use sequences in this simple implementation
    y_pred_baseline = baseline.predict(X_test_raw[seq_len:])
    
    baseline_metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred_baseline)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred_baseline))),
        "mape": float(calculate_mape(y_true, y_pred_baseline))
    }
    
    # Save Metrics
    metrics = {
        "deep_learning_model": dl_metrics,
        "baseline_model": baseline_metrics
    }
    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    
    # Save Forecasts CSV
    forecast_df = pd.DataFrame({
        "timestamp": df_test.index[seq_len:].astype(str),
        "actual": y_true,
        "prediction": mean_pred,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound
    })
    forecast_df.to_csv("results/forecasts.csv", index=False)
    
    # Plotting
    plt.figure(figsize=(15, 7))
    plt.plot(forecast_df['timestamp'], forecast_df['actual'], label='Actual', color='blue', alpha=0.6)
    plt.plot(forecast_df['timestamp'], forecast_df['prediction'], label='LSTM Prediction', color='red')
    plt.fill_between(
        forecast_df['timestamp'], 
        forecast_df['lower_bound'], 
        forecast_df['upper_bound'], 
        color='red', alpha=0.2, label='90% Prediction Interval'
    )
    plt.title('Energy Consumption Forecast vs Actual')
    plt.xlabel('Timestamp')
    plt.ylabel('Global Active Power (kW)')
    plt.legend()
    # Limit number of x-ticks for readability
    plt.xticks(forecast_df['timestamp'][::max(1, len(forecast_df)//10)], rotation=45)
    plt.tight_layout()
    plt.savefig("results/forecast_visualization.png")
    plt.close()
    
    print("Evaluation completed. Results saved to results/ folder.")

if __name__ == "__main__":
    evaluate()
