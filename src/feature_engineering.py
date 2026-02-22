import pandas as pd
import numpy as np
import os
import argparse

def create_features(df, target_col='Global_active_power'):
    print("Creating features...")
    df = df.copy()
    
    # 1. Calendar features
    df.index = pd.to_datetime(df.index)
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['is_weekend'] = df.index.dayofweek.isin([5, 6]).astype(int)
    
    # 2. Lag features
    # Past 1 hour, 2 hours, 24 hours
    lags = [1, 2, 24]
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    
    # 3. Rolling statistics
    # 24-hour moving average
    df[f'{target_col}_rolling_mean_24'] = df[target_col].shift(1).rolling(window=24).mean()
    df[f'{target_col}_rolling_std_24'] = df[target_col].shift(1).rolling(window=24).std()
    
    # Drop rows with NaN values created by lags/rolling
    df.dropna(inplace=True)
    
    return df

def feature_engineering(input_path, output_path):
    print(f"Loading processed data from {input_path}...")
    df = pd.read_csv(input_path, index_col=0)
    
    df_features = create_features(df)
    
    print(f"Features shape: {df_features.shape}")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_features.to_csv(output_path)
    print(f"Features saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feature engineering for energy consumption data")
    parser.add_argument("--input", type=str, default="data/processed/energy_consumption.csv", help="Path to processed data")
    parser.add_argument("--output", type=str, default="data/processed/energy_features.csv", help="Path to save features")
    
    args = parser.parse_args()
    feature_engineering(args.input, args.output)
