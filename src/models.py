import pandas as pd
import numpy as np
import yaml
from loguru import logger
import os
import joblib
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from prophet import Prophet
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score

def get_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def train_ridge(X_train, y_train, X_val, y_val):
    logger.info("Training Ridge Regression...")
    model = Ridge()
    param_dist = {'alpha': np.logspace(-3, 3, 10)}
    tscv = TimeSeriesSplit(n_splits=5)
    
    search = RandomizedSearchCV(model, param_dist, n_iter=10, cv=tscv, scoring='neg_mean_squared_error')
    search.fit(X_train, y_train)
    
    best_model = search.best_estimator_
    logger.info(f"Ridge Best Alpha: {search.best_params_['alpha']}")
    return best_model

def train_rf(X_train, y_train, X_val, y_val):
    logger.info("Training Random Forest...")
    model = RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=42)
    # Hyperparameter tuning (simplified for speed)
    model.fit(X_train, y_train)
    return model

def train_xgb(X_train, y_train, X_val, y_val):
    logger.info("Training XGBoost...")
    model = XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model

def train_prophet(df, ticker='AAPL'):
    logger.info(f"Training Prophet for {ticker}...")
    prophet_df = df[df['ticker'] == ticker][['date', 'close']].rename(columns={'date': 'ds', 'close': 'y'})
    
    model = Prophet(daily_seasonality=True)
    model.add_country_holidays(country_name='US')
    model.fit(prophet_df)
    
    return model

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Model saved to {path}")

if __name__ == "__main__":
    config = get_config()
    feature_path = config['data']['processed_path'].replace('clean', 'features')
    
    if os.path.exists(feature_path):
        df = pd.read_parquet(feature_path)
        
        # Split logic (Prompt: Train 2019-2022, Val 2023 H1, Test 2023 H2-2024)
        train_df = df[df['date'] <= '2022-12-31']
        val_df = df[(df['date'] > '2022-12-31') & (df['date'] <= '2023-06-30')]
        test_df = df[df['date'] > '2023-06-30']
        
        exclude_cols = ['date', 'ticker', 'target', 'next_5d_return']
        X_train = train_df.drop(columns=exclude_cols)
        y_train = train_df['next_5d_return']
        X_val = val_df.drop(columns=exclude_cols)
        y_val = val_df['next_5d_return']
        
        # Ridge
        ridge_model = train_ridge(X_train, y_train, X_val, y_val)
        save_model(ridge_model, "models/ridge_model.pkl")
        
        # RF
        rf_model = train_rf(X_train, y_train, X_val, y_val)
        save_model(rf_model, config['models']['rf_path'])
        
        # XGB
        xgb_model = train_xgb(X_train, y_train, X_val, y_val)
        save_model(xgb_model, config['models']['xgb_path'])
        
        # Prophet (AAPL only as per prompt)
        prophet_model = train_prophet(train_df, ticker='AAPL')
        save_model(prophet_model, "models/prophet_model.pkl")
    else:
        logger.error(f"Featured data file not found at {feature_path}")
