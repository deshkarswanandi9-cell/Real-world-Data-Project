import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import os
from loguru import logger

def get_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def setup_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)

def plot_price_history(df, output_path):
    logger.info("Plotting price history...")
    # Extreme safety: drop duplicates again
    df = df.drop_duplicates(subset=['date', 'ticker'])
    
    plt.figure()
    for ticker in df['ticker'].unique():
        ticker_df = df[df['ticker'] == ticker].sort_values('date')
        if ticker_df.empty: continue
        norm_price = ticker_df['close'] / ticker_df['close'].iloc[0] * 100
        plt.plot(ticker_df['date'], norm_price, label=ticker)
    
    plt.title("Normalized Price History (Base 100)")
    plt.legend()
    plt.savefig(os.path.join(output_path, "01_price_history.png"))
    plt.close()

def plot_returns_dist(df, output_path):
    logger.info("Plotting returns distribution...")
    df = df.copy()
    df['log_return'] = df.groupby('ticker')['close'].transform(lambda x: np.log(x / x.shift(1)))
    plt.figure()
    sns.kdeplot(data=df, x='log_return', hue='ticker', fill=True)
    plt.savefig(os.path.join(output_path, "02_returns_dist.png"))
    plt.close()

def plot_correlation_heatmap(df, output_path):
    logger.info("Plotting correlation heatmap...")
    df = df.copy()
    df['log_return'] = df.groupby('ticker')['close'].transform(lambda x: np.log(x / x.shift(1)))
    
    # Use pivot_table with extreme caution
    returns_pivot = df.pivot_table(index='date', columns='ticker', values='log_return', aggfunc='first').dropna()
    corr = returns_pivot.corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm')
    plt.savefig(os.path.join(output_path, "03_correlation_heatmap.png"))
    plt.close()

def run_all_visualisations():
    config = get_config()
    df = pd.read_parquet(config['data']['processed_path'])
    output_path = config['reporting']['figures_path']
    os.makedirs(output_path, exist_ok=True)
    
    setup_style()
    plot_price_history(df, output_path)
    plot_returns_dist(df, output_path)
    plot_correlation_heatmap(df, output_path)

if __name__ == "__main__":
    run_all_visualisations()
