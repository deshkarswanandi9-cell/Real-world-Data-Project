import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import yaml
import os

def get_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

config = get_config()
feature_path = config['data']['processed_path'].replace('clean', 'features')
df = pd.read_parquet(feature_path) if os.path.exists(feature_path) else pd.read_parquet(config['data']['processed_path']) if os.path.exists(config['data']['processed_path']) else pd.DataFrame()

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.SLATE])

app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H1("Stock Market Intelligence Dashboard", className="text-center text-info my-4"), width=12)
    ]),
    
    dcc.Tabs([
        dcc.Tab(label='Market Overview', children=[
            dbc.Row([
                dbc.Col([
                    html.Label("Select Ticker:"),
                    dcc.Dropdown(
                        id='ticker-dropdown',
                        options=[{'label': t, 'value': t} for t in config['data']['tickers']],
                        value='AAPL'
                    )
                ], width=4, className="p-3"),
                dbc.Col([
                    html.Label("Date Range:"),
                    dcc.DatePickerRange(
                        id='date-picker',
                        start_date=df['date'].min() if not df.empty else None,
                        end_date=df['date'].max() if not df.empty else None,
                        className="d-block"
                    )
                ], width=8, className="p-3"),
            ]),
            dbc.Row([
                dbc.Col(dcc.Graph(id='price-chart'), width=12)
            ])
        ]),
        
        dcc.Tab(label='Technical Indicators', children=[
            dbc.Row([
                dbc.Col(dcc.Graph(id='candle-chart'), width=12),
                dbc.Col(dcc.Graph(id='rsi-chart'), width=12),
                dbc.Col(dcc.Graph(id='macd-chart'), width=12)
            ])
        ])
    ])
], fluid=True)

@app.callback(
    [Output('price-chart', 'figure'),
     Output('candle-chart', 'figure'),
     Output('rsi-chart', 'figure'),
     Output('macd-chart', 'figure')],
    [Input('ticker-dropdown', 'value'),
     Input('date-picker', 'start_date'),
     Input('date-picker', 'end_date')]
)
def update_charts(ticker, start_date, end_date):
    if df.empty: return [go.Figure()]*4
    
    dff = df[(df['ticker'] == ticker) & (df['date'] >= start_date) & (df['date'] <= end_date)]
    if dff.empty: return [go.Figure()]*4

    # 1. Price Chart
    fig1 = px.line(dff, x='date', y='close', title=f"{ticker} Close Price")
    fig1.update_layout(template="plotly_dark")
    
    # 2. Candle Chart with Bollinger Bands
    fig2 = go.Figure(data=[go.Candlestick(x=dff['date'],
                open=dff['open'], high=dff['high'],
                low=dff['low'], close=dff['close'], name="OHLC")])
    if 'bb_upper' in dff.columns:
        fig2.add_trace(go.Scatter(x=dff['date'], y=dff['bb_upper'], name="BB Upper", line=dict(color='rgba(173, 216, 230, 0.5)')))
        fig2.add_trace(go.Scatter(x=dff['date'], y=dff['bb_lower'], name="BB Lower", line=dict(color='rgba(173, 216, 230, 0.5)')))
    fig2.update_layout(title=f"{ticker} Technical Analysis", template="plotly_dark", xaxis_rangeslider_visible=False)
    
    # 3. RSI
    fig3 = go.Figure()
    if 'rsi_14' in dff.columns:
        fig3.add_trace(go.Scatter(x=dff['date'], y=dff['rsi_14'], name="RSI(14)"))
        fig3.add_hline(y=70, line_dash="dash", line_color="red")
        fig3.add_hline(y=30, line_dash="dash", line_color="green")
    fig3.update_layout(title="Relative Strength Index (RSI)", template="plotly_dark", yaxis_range=[0, 100])
    
    # 4. MACD
    fig4 = go.Figure()
    if 'macd' in dff.columns:
        fig4.add_trace(go.Scatter(x=dff['date'], y=dff['macd'], name="MACD"))
        fig4.add_trace(go.Scatter(x=dff['date'], y=dff['macd_signal'], name="Signal"))
        fig4.add_trace(go.Bar(x=dff['date'], y=dff['macd_diff'], name="Histogram"))
    fig4.update_layout(title="MACD", template="plotly_dark")
    
    return fig1, fig2, fig3, fig4

if __name__ == '__main__':
    print("Dashboard starting at http://localhost:8050")
    app.run(debug=False, port=8050)
