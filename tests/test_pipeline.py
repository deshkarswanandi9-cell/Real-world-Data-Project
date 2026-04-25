import pytest
import pandas as pd
import numpy as np
from src.clean import clean_stocks
from src.features import add_technical_indicators

def test_clean_stocks_logic():
    # Create mock data
    dates = pd.date_range(start='2020-01-01', periods=5, freq='B')
    data = {
        'Date': dates.tolist() * 2,
        'ticker': ['AAPL'] * 5 + ['MSFT'] * 5,
        'Open': [150] * 10,
        'High': [155] * 10,
        'Low': [145] * 10,
        'Close': [152] * 10,
        'Volume': [1000] * 10
    }
    df = pd.DataFrame(data)
    
    # Mocking MultiIndex if needed, but clean_stocks handles flat too
    # Actually yfinance returns MultiIndex usually.
    
    clean_df = clean_stocks(df)
    
    assert 'ticker' in clean_df.columns
    assert clean_df['close'].isna().sum() == 0
    assert (clean_df['high'] >= clean_df['close']).all()

def test_technical_indicators():
    dates = pd.date_range(start='2020-01-01', periods=50, freq='B')
    data = {
        'date': dates,
        'ticker': ['AAPL'] * 50,
        'open': np.random.rand(50) * 100,
        'high': np.random.rand(50) * 110,
        'low': np.random.rand(50) * 90,
        'close': np.random.rand(50) * 100,
        'volume': np.random.rand(50) * 1000
    }
    df = pd.DataFrame(data)
    
    featured_df = add_technical_indicators(df)
    
    assert 'rsi_14' in featured_df.columns
    assert 'macd' in featured_df.columns
    assert 'target' in featured_df.columns
