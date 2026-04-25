# Stock Market Price Analysis & Prediction

This project implements an end-to-end data science pipeline for financial time-series data using Yahoo Finance OHLCV data (2019-2024) for five major companies: AAPL, MSFT, TSLA, JPM, and XOM.

## Project Structure
- `data/`: Raw and processed data files.
- `notebooks/`: Jupyter notebooks for EDA and experimentation.
- `src/`: Modular Python scripts for ingestion, cleaning, features, modeling, and reporting.
- `models/`: Saved model artifacts.
- `outputs/`: Figures and PDF reports.
- `main.py`: Orchestration script to run the full pipeline.

## Setup & Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the full pipeline:
   ```bash
   python main.py
   ```
3. Launch the dashboard:
   ```bash
   python src/dashboard.py
   ```

## Key Features
- **Data Ingestion**: Automated download with retry logic.
- **EDA**: Statistical analysis and high-quality visualizations.
- **Feature Engineering**: Technical indicators (RSI, MACD, BB) and rolling statistics.
- **ML Models**: Ridge Regression, Random Forest, XGBoost, and Prophet.
- **Reporting**: Interactive Plotly Dash dashboard and automated PDF report.

## Evaluation
Models are evaluated using RMSE, MAE, R-squared, and MAPE on a time-series split.
- **Train**: 2019 - 2022
- **Validation**: 2023 H1
- **Test**: 2023 H2 - 2024
