#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:.

echo "Starting Multi-Variate Time Series Forecasting Pipeline..."

# 1. Preprocessing
echo "Step 1/4: Preprocessing data..."
python src/preprocess.py

# 2. Feature Engineering
echo "Step 2/4: Engineering features..."
python src/feature_engineering.py

# 3. Training
echo "Step 3/4: Training models and optimizing hyperparameters..."
python src/train.py

# 4. Evaluation
echo "Step 4/4: Evaluating models and generating reports..."
python src/evaluate.py

echo "Pipeline execution completed successfully!"
