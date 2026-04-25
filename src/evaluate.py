import pandas as pd
import numpy as np
import yaml
from loguru import logger
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

def get_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def calculate_metrics(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    return {
        'Model': model_name,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE': mape
    }

def evaluate_models():
    config = get_config()
    feature_path = config['data']['processed_path'].replace('clean', 'features')
    
    df = pd.read_parquet(feature_path)
    test_df = df[df['date'] > '2023-06-30']
    
    exclude_cols = ['date', 'ticker', 'target', 'next_5d_return']
    X_test = test_df.drop(columns=exclude_cols)
    y_test = test_df['next_5d_return']
    
    results = []
    
    # Evaluate Ridge
    ridge = joblib.load("models/ridge_model.pkl")
    y_pred_ridge = ridge.predict(X_test)
    results.append(calculate_metrics(y_test, y_pred_ridge, "Ridge"))
    
    # Evaluate RF
    rf = joblib.load(config['models']['rf_path'])
    y_pred_rf = rf.predict(X_test)
    results.append(calculate_metrics(y_test, y_pred_rf, "Random Forest"))
    
    # Evaluate XGB
    xgb = joblib.load(config['models']['xgb_path'])
    y_pred_xgb = xgb.predict(X_test)
    results.append(calculate_metrics(y_test, y_pred_xgb, "XGBoost"))
    
    metrics_df = pd.DataFrame(results)
    logger.info(f"Model Comparison:\n{metrics_df.to_string()}")
    metrics_df.to_csv("outputs/model_comparison.csv", index=False)
    
    return metrics_df

if __name__ == "__main__":
    evaluate_models()
