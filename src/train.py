import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import EarlyStopping
import optuna
import wandb
import json
import logging
from datetime import datetime
from dotenv import load_dotenv

from src.models import LSTMModel, XGBoostBaseline

# Load environment variables
load_dotenv()

# Setup logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, sequence_length):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.X) - self.sequence_length

    def __getitem__(self, i):
        return self.X[i:i+self.sequence_length], self.y[i+self.sequence_length]

def create_dataloaders(df, target_col, sequence_length, batch_size, train_split=0.8):
    # Separate features and target
    X = df.values
    y = df[target_col].values.reshape(-1, 1)
    
    # Scale data
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    train_size = int(len(df) * train_split)
    
    X_train_raw = X[:train_size]
    y_train_raw = y[:train_size]
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)
    
    train_dataset = TimeSeriesDataset(X_scaled[:train_size], y_scaled[:train_size], sequence_length)
    val_dataset = TimeSeriesDataset(X_scaled[train_size:], y_scaled[train_size:], sequence_length)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=2)
    
    return train_loader, val_loader, scaler_X, scaler_y

def objective(trial):
    # Hyperparameters to tune
    hidden_size = trial.suggest_int('hidden_size', 32, 128)
    num_layers = trial.suggest_int('num_layers', 1, 3)
    dropout = trial.suggest_float('dropout', 0.1, 0.5)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    sequence_length = trial.suggest_int('sequence_length', 12, 72)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    
    # Load data for Optuna (using a smaller subset or just one fold for speed)
    df = pd.read_csv("data/processed/energy_features.csv", index_col=0)
    train_loader, val_loader, _, _ = create_dataloaders(df, 'Global_active_power', sequence_length, batch_size)
    
    model = LSTMModel(
        input_size=df.shape[1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=1,
        lr=lr,
        dropout=dropout
    )
    
    trainer = pl.Trainer(
        max_epochs=5,
        accelerator='auto',
        logger=False,
        enable_checkpointing=False,
        callbacks=[EarlyStopping(monitor='val_loss', patience=2)]
    )
    
    trainer.fit(model, train_loader, val_loader)
    
    return trainer.callback_metrics['val_loss'].item()

def train_pipeline():
    logger.info("Starting training pipeline")
    
    # 1. Hyperparameter Optimization with Optuna
    logger.info("Starting hyperparameter optimization...")
    study = optuna.create_study(direction='minimize')
    n_trials = int(os.getenv('N_TRIALS', 5))
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    logger.info(f"Best parameters: {best_params}")
    with open("results/best_params.json", "w") as f:
        json.dump(best_params, f)
    
    # 2. Walk-forward Validation
    df = pd.read_csv("data/processed/energy_features.csv", index_col=0)
    n_folds = 3
    fold_size = len(df) // (n_folds + 1)
    
    results = []
    
    for fold in range(n_folds):
        logger.info(f"Starting walk-forward fold {fold}...")
        
        # Define train and test indices for this fold
        train_end = fold_size * (fold + 1)
        test_end = train_end + fold_size
        
        df_train = df.iloc[:train_end]
        
        # Initialize WandB for this fold
        wandb_logger = WandbLogger(project=os.getenv('WANDB_PROJECT', 'energy-forecasting'), name=f"fold_{fold}")
        
        train_loader, val_loader, scaler_X, scaler_y = create_dataloaders(
            df_train, 'Global_active_power', best_params['sequence_length'], best_params['batch_size']
        )
        
        # Save scalers from the first fold (or best fold)
        import joblib
        joblib.dump(scaler_X, f"results/scaler_X_fold_{fold}.pkl")
        joblib.dump(scaler_y, f"results/scaler_y_fold_{fold}.pkl")
        
        model = LSTMModel(
            input_size=df.shape[1],
            hidden_size=best_params['hidden_size'],
            num_layers=best_params['num_layers'],
            output_size=1,
            lr=best_params['lr'],
            dropout=best_params['dropout']
        )
        
        trainer = pl.Trainer(
            max_epochs=10,
            accelerator='gpu',
            devices=1,
            logger=wandb_logger,
            callbacks=[EarlyStopping(monitor='val_loss', patience=3)]
        )
        
        trainer.fit(model, train_loader, val_loader)
        
        # Save model for evaluation
        torch.save(model.state_dict(), f"results/best_model_fold_{fold}.pth")
        
        # Log metrics to WandB
        wandb.finish()
        
    logger.info("Training pipeline completed")

if __name__ == "__main__":
    train_pipeline()
