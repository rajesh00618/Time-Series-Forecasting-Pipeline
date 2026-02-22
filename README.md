# Multi-Variate Time Series Forecasting System

Build a comprehensive system to forecast multi-variate time series data, such as energy consumption, using advanced deep learning models (LSTM) and traditional baselines (XGBoost).

## Project Overview
This project implements an end-to-end machine learning pipeline for time series forecasting. It focuses on predicting household electric power consumption using the UCI "Individual Household Electric Power Consumption" dataset. The system provides probabilistic forecasts to quantify uncertainty and leverages MLOps tools like Weights & Biases for experiment tracking and Optuna for automated hyperparameter optimization.

## Core Features
- **Deep Learning Model**: LSTM-based architecture implemented with PyTorch Lightning.
- **Uncertainty Quantification**: Monte Carlo Dropout at inference time to generate prediction intervals (90% confidence bands).
- **Baseline Comparison**: XGBoost-based traditional model for performance benchmarking.
- **Automated Tuning**: Optuna integration for finding optimal hyperparameters (window size, hidden units, etc.).
- **Experiment Tracking**: Full integration with Weights & Biases (W&B).
- **Walk-forward Validation**: Robust evaluation strategy simulating real-world production scenarios.
- **Containerization**: Fully containerized using Docker and Docker Compose.

## Setup and Installation

### Prerequisites
- Docker and Docker Compose
- Weights & Biases (W&B) account (free tier is sufficient)

### Configuration
1. Clone the repository.
2. Create a `.env` file from the template:
   ```bash
   cp .env.example .env
   ```
3. Edit `.env` and provide your `WANDB_API_KEY`.

### Running with Docker Compose
To build and run the entire pipeline (preprocessing, engineering, training, and evaluation):
```bash
docker-compose up --build
```
This will automatically:
1. Load and preprocess the raw data.
2. Engineer features (lags, rolling stats, calendar features).
3. Perform hyperparameter optimization with Optuna.
4. Execute walk-forward validation.
5. Generate metrics and visualization plots in the `results/` directory.

## Dataset
The project uses the "Individual Household Electric Power Consumption" dataset from the UCI Machine Learning Repository. 
- **Wait**: The raw data file `household_power_consumption.txt` should be placed in `data/raw/`.
- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption)

## Methodology

### Preprocessing
- Handles missing values using linear interpolation.
- Resamples data from 1-minute intervals to **hourly frequency** to reduce noise and capture broader trends.
- Normalizes features using `MinMaxScaler` (fitted only on training data).

### Feature Engineering
- **Calendar Features**: Hour of day, day of week, month, and weekend flags.
- **Lag Features**: Previous values (t-1, t-2, t-24) to capture autocorrelation.
- **Rolling Statistics**: 24-hour moving average and standard deviation.

### Models
- **LSTM (PyTorch Lightning)**: A recurrent architecture designed to learn long-range temporal dependencies. Uses MC Dropout (keeping dropout active during inference) to produce a distribution of predictions.
- **XGBoost (Baseline)**: A tree-boosting model that serves as a strong traditional benchmark.

## Results
After execution, results are available in the `results/` folder:
- `metrics.json`: Detailed performance metrics (MAE, RMSE, MAPE, Quantile loss).
- `forecasts.csv`: Raw forecast data with point predictions and prediction intervals (`lower_bound`, `upper_bound`).
- `forecast_visualization.png`: A visual plot comparing actual vs. predicted values with confidence intervals.

Training progress and hyperparameter trials can also be viewed on your WandB dashboard.

## Project Structure
```text
.
├── data/               # Raw and processed data
├── logs/               # Training logs (training.log)
├── results/            # Metrics, forecasts, and plots
├── src/                # Source code
│   ├── preprocess.py   # Data cleaning
│   ├── feature_engineering.py # Feature extraction
│   ├── models.py       # Architecture definitions
│   ├── train.py        # Orchestration and optimization
│   └── evaluate.py     # Evaluation and plotting
├── Dockerfile          # Container definition
├── docker-compose.yml  # Service orchestration
└── run_pipeline.sh     # Pipeline execution script
```
