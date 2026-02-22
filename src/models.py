import torch
import torch.nn as nn
import pytorch_lightning as pl
import xgboost as xgb
import numpy as np

class LSTMModel(pl.LightningModule):
    def __init__(self, input_size, hidden_size, num_layers, output_size, lr=1e-3, dropout=0.2):
        super().__init__()
        self.save_hyperparameters()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        self.criterion = nn.MSELoss()
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        out, _ = self.lstm(x)
        # Take the last time step's output
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log('val_loss', loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

    def predict_with_uncertainty(self, x, n_iter=100):
        """Perform Monte Carlo Dropout for uncertainty estimation."""
        self.train() # Enable dropout during evaluation
        preds = []
        with torch.no_grad():
            for _ in range(n_iter):
                preds.append(self(x).cpu().numpy())
        self.eval()
        preds = np.array(preds) # (n_iter, batch_size, output_size)
        
        mean_pred = preds.mean(axis=0)
        lower_bound = np.quantile(preds, 0.05, axis=0)
        upper_bound = np.quantile(preds, 0.95, axis=0)
        
        return mean_pred, lower_bound, upper_bound

class XGBoostBaseline:
    def __init__(self, **params):
        self.model = xgb.XGBRegressor(**params)
        
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        
    def predict(self, X):
        return self.model.predict(X)
