import pandas as pd
from loguru import logger

df = pd.read_parquet('data/processed/stocks_clean.parquet')
logger.info(f"Shape: {df.shape}")
logger.info(f"Ticker unique values: {df['ticker'].unique()}")
logger.info(f"Duplicate (date, ticker) pairs: {df.duplicated(subset=['date', 'ticker']).sum()}")

if df.duplicated(subset=['date', 'ticker']).sum() > 0:
    logger.error("Duplicates found!")
    print(df[df.duplicated(subset=['date', 'ticker'], keep=False)].sort_values(['ticker', 'date']).head(20))
else:
    logger.info("No duplicates found by duplicated().")
    try:
        df.pivot(index='date', columns='ticker', values='close')
        logger.info("Pivot successful!")
    except Exception as e:
        logger.error(f"Pivot failed: {e}")
        import traceback
        traceback.print_exc()
