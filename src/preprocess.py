import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime

def preprocess_data(input_path, output_path):
    print(f"Loading data from {input_path}...")
    
    # Read the data
    # Dataset uses ';' separator, '?' for missing values
    df = pd.read_csv(
        input_path, 
        sep=';', 
        parse_dates={'dt': ['Date', 'Time']}, 
        infer_datetime_format=True, 
        low_memory=False, 
        na_values=['?'],
        index_col='dt'
    )
    
    print(f"Initial shape: {df.shape}")
    
    # Drop rows with all missing values if any
    df.dropna(how='all', inplace=True)
    
    # Fill remaining missing values with interpolation
    df = df.interpolate(method='linear', limit_direction='both')
    
    # Ensure all columns are float
    cols_to_fix = [
        'Global_active_power', 'Global_reactive_power', 'Voltage',
        'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3'
    ]
    for col in cols_to_fix:
        df[col] = df[col].astype(float)
    
    # Resample to hourly frequency (taking mean)
    print("Resampling to hourly frequency...")
    df_hourly = df.resample('H').mean()
    
    # Fill any gaps created by resampling
    df_hourly = df_hourly.interpolate(method='linear', limit_direction='both')
    
    print(f"Final shape: {df_hourly.shape}")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save processed data
    df_hourly.to_csv(output_path)
    print(f"Processed data saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess energy consumption data")
    parser.add_argument("--input", type=str, default="data/raw/household_power_consumption.txt", help="Path to raw data")
    parser.add_argument("--output", type=str, default="data/processed/energy_consumption.csv", help="Path to save processed data")
    
    args = parser.parse_args()
    preprocess_data(args.input, args.output)
