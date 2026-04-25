import pandas as pd
import numpy as np
import yaml
from loguru import logger
import os

def get_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def clean_stocks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans stock data:
    1. Resets MultiIndex
    2. Validates no duplicates
    3. Forward-fills missing dates
    4. Caps outliers
    5. Asserts High >= Close >= Low
    """
    logger.info("Starting data cleaning process...")
    
    # 1. Handle MultiIndex from yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df = df.stack(level=1, future_stack=True).reset_index()
        df.rename(columns={'level_1': 'ticker'}, inplace=True)
    else:
        # If it's a single ticker, it might not be a MultiIndex
        df = df.reset_index()
        if 'ticker' not in df.columns:
            df['ticker'] = 'UNKNOWN' # Should be handled by caller if possible

    # Normalize column names to snake_case
    df.columns = [col.lower().replace(' ', '_') for col in df.columns]
    
    # 2. Validate no duplicate (date, ticker) pairs
    duplicates = df.duplicated(subset=['date', 'ticker']).sum()
    if duplicates > 0:
        logger.warning(f"Found {duplicates} duplicate rows. Dropping them.")
        df = df.drop_duplicates(subset=['date', 'ticker'])

    # 3. Fill missing dates with forward-fill
    # To do this correctly, we need to reindex per ticker
    cleaned_dfs = []
    for ticker, group in df.groupby('ticker'):
        # Ensure no duplicates for this ticker before reindexing
        group = group.drop_duplicates(subset='date')
        group = group.set_index('date').sort_index()
        
        # Identify all trading days (using S&P 500 or just a full range)
        full_range = pd.date_range(start=group.index.min(), end=group.index.max(), freq='B')
        group = group[~group.index.duplicated(keep='first')]
        group = group.reindex(full_range)
        
        # Forward fill up to 3 consecutive missing dates
        group[['open', 'high', 'low', 'close', 'volume']] = group[['open', 'high', 'low', 'close', 'volume']].ffill(limit=3)
        
        # Fill ticker column
        group['ticker'] = ticker
        cleaned_dfs.append(group.reset_index().rename(columns={'index': 'date'}))
        
    df = pd.concat(cleaned_dfs, ignore_index=True)
    
    # Final check for duplicates
    df = df.drop_duplicates(subset=['date', 'ticker'])

    # 4. Detect and cap outliers: prices more than 5 IQRs from the rolling 30-day median
    def cap_outliers(series):
        rolling_median = series.rolling(window=30, center=True).median()
        q1 = series.rolling(window=30, center=True).quantile(0.25)
        q3 = series.rolling(window=30, center=True).quantile(0.75)
        iqr = q3 - q1
        lower_bound = rolling_median - 5 * iqr
        upper_bound = rolling_median + 5 * iqr
        return series.clip(lower=lower_bound, upper=upper_bound)

    for col in ['open', 'high', 'low', 'close']:
        df[col] = df.groupby('ticker')[col].transform(cap_outliers)

    # Re-enforce financial invariants after clipping
    df['high'] = np.maximum(df['high'], df['close'])
    df['high'] = np.maximum(df['high'], df['open'])
    df['low'] = np.minimum(df['low'], df['close'])
    df['low'] = np.minimum(df['low'], df['open'])

    # 5. Drop remaining NaNs (e.g. at the beginning or if ffill limit reached)
    initial_len = len(df)
    df = df.dropna(subset=['open', 'high', 'low', 'close', 'volume'])
    if len(df) < initial_len:
        logger.info(f"Dropped {initial_len - len(df)} rows with NaN values.")

    # 6. Assertions
    try:
        assert (df['close'] > 0).all(), "All close prices must be positive."
        assert (df['high'] >= df['close']).all(), "High must be >= Close."
        assert (df['close'] >= df['low']).all(), "Close must be >= Low."
        assert (df['volume'] >= 0).all(), "Volume must be >= 0."
        logger.info("Assertions passed: Data is valid.")
    except AssertionError as e:
        logger.error(f"Validation failure: {e}")
        raise ValueError(f"Data cleaning validation failed: {e}")

    df['ticker'] = df['ticker'].astype('category')
    df = df.sort_values(['ticker', 'date'])
    
    return df

if __name__ == "__main__":
    config = get_config()
    raw_path = config['data']['raw_path']
    processed_path = config['data']['processed_path']
    
    if os.path.exists(raw_path):
        raw_df = pd.read_parquet(raw_path)
        clean_df = clean_stocks(raw_df)
        
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        clean_df.to_parquet(processed_path)
        logger.info(f"Cleaned data saved to {processed_path}")
    else:
        logger.error(f"Raw data file not found at {raw_path}")
