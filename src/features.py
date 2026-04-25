import pandas as pd
import numpy as np
from ta import add_all_ta_features
from ta.utils import dropna
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, ADXIndicator
from ta.volatility import BollingerBands, AverageTrueRange
import yaml
from loguru import logger
import os
from sklearn.preprocessing import RobustScaler
import joblib

def get_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds technical indicators and lag features.
    """
    logger.info("Adding technical indicators...")
    config = get_config()
    
    # Work on a copy
    df = df.copy().sort_values(['ticker', 'date'])
    
    # Process each ticker individually
    enriched_dfs = []
    for ticker, group in df.groupby('ticker'):
        # 1. Momentum
        group['rsi_14'] = RSIIndicator(close=group['close'], window=14).rsi()
        stoch = StochasticOscillator(high=group['high'], low=group['low'], close=group['close'], window=14, smooth_window=3)
        group['stoch_k'] = stoch.stoch()
        group['stoch_d'] = stoch.stoch_signal()
        
        # 2. Trend
        macd = MACD(close=group['close'], window_slow=26, window_fast=12, window_sign=9)
        group['macd'] = macd.macd()
        group['macd_signal'] = macd.macd_signal()
        group['macd_diff'] = macd.macd_diff()
        group['adx_14'] = ADXIndicator(high=group['high'], low=group['low'], close=group['close'], window=14).adx()
        
        # 3. Volatility
        bb = BollingerBands(close=group['close'], window=20, window_dev=2)
        group['bb_upper'] = bb.bollinger_hband()
        group['bb_lower'] = bb.bollinger_lband()
        group['bb_mid'] = bb.bollinger_mavg()
        group['atr_14'] = AverageTrueRange(high=group['high'], low=group['low'], close=group['close'], window=14).average_true_range()
        
        # 4. Lags
        for lag in config['features']['lags']:
            group[f'close_lag_{lag}'] = group['close'].shift(lag)
            
        # 5. Rolling Stats
        for window in config['features']['rolling_windows']:
            group[f'ma_{window}'] = group['close'].rolling(window=window).mean()
            group[f'std_{window}'] = group['close'].rolling(window=window).std()
            
        # 6. Returns & Target
        group['daily_return'] = group['close'].pct_change()
        group['next_5d_return'] = group['close'].shift(-5) / group['close'] - 1
        group['target'] = (group['next_5d_return'] > 0).astype(int)
        
        # 7. Log Transform Volume
        group['volume'] = np.log1p(group['volume'])
        
        # 8. Calendar Features
        group['day_of_week'] = group['date'].dt.dayofweek
        group['month'] = group['date'].dt.month
        group['is_month_end'] = group['date'].dt.is_month_end.astype(int)
        
        enriched_dfs.append(group)
        
    df = pd.concat(enriched_dfs)
    
    # Drop rows with NaN due to technical indicators/lags
    initial_len = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(f"Dropped {initial_len - len(df)} rows with NaN features.")
    
    return df

def scale_features(df: pd.DataFrame, scaler_path: str, is_train: bool = True):
    """
    Scales numeric features using RobustScaler.
    """
    exclude_cols = ['date', 'ticker', 'target', 'next_5d_return']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    scaler = RobustScaler()
    if is_train:
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")
    else:
        scaler = joblib.load(scaler_path)
        df[feature_cols] = scaler.transform(df[feature_cols])
        
    return df

if __name__ == "__main__":
    config = get_config()
    processed_path = config['data']['processed_path']
    feature_path = processed_path.replace('clean', 'features')
    scaler_path = config['models']['scaler_path']
    
    if os.path.exists(processed_path):
        df = pd.read_parquet(processed_path)
        df = add_technical_indicators(df)
        
        # Split logic for scaling (train only on data before 2023 as per prompt)
        train_df = df[df['date'] <= '2022-12-31']
        test_df = df[df['date'] > '2022-12-31']
        
        train_df = scale_features(train_df, scaler_path, is_train=True)
        test_df = scale_features(test_df, scaler_path, is_train=False)
        
        full_df = pd.concat([train_df, test_df])
        full_df.to_parquet(feature_path)
        logger.info(f"Featured data saved to {feature_path}")
    else:
        logger.error(f"Processed data file not found at {processed_path}")
