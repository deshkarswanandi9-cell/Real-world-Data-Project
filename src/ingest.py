import yfinance as yf
import pandas as pd
import yaml
from loguru import logger
import os
from datetime import datetime
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def get_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def download_data(tickers, start, end, filename, retry_count=3):
    """
    Download OHLCV data with retry logic.
    """
    session = requests.Session()
    retry = Retry(connect=retry_count, backoff_factor=0.5)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    session.mount('https://', adapter)

    logger.info(f"Downloading data for {tickers} from {start} to {end}")
    
    try:
        data = yf.download(tickers, start=start, end=end, auto_adjust=True)
        if data.empty:
            logger.error("Downloaded data is empty.")
            return None
        
        # Save as parquet
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        data.to_parquet(filename)
        logger.info(f"Successfully saved data to {filename}")
        
        # Log metadata
        for ticker in (tickers if isinstance(tickers, list) else [tickers]):
            if isinstance(data.columns, pd.MultiIndex):
                ticker_data = data.xs(ticker, axis=1, level=1)
            else:
                ticker_data = data
            logger.info(f"Ticker: {ticker}, Rows: {len(ticker_data)}, Range: {ticker_data.index.min()} to {ticker_data.index.max()}")
            
        return data
    except Exception as e:
        logger.error(f"Failed to download data: {e}")
        return None

if __name__ == "__main__":
    config = get_config()
    tickers = config['data']['tickers']
    start = config['data']['start_date']
    end = config['data']['end_date']
    raw_path = config['data']['raw_path']
    benchmark = config['data']['benchmark']
    benchmark_path = config['data']['benchmark_path']

    # Download stocks
    download_data(tickers, start, end, raw_path)
    
    # Download benchmark
    download_data(benchmark, start, end, benchmark_path)
