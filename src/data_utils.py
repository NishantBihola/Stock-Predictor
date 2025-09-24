# src/data_utils.py
import pandas as pd

def read_stock_csv(path):
    """
    Read stock CSV, parse Date, sort asc by Date.
    Expect a 'Date' column and price columns: Open, High, Low, Close (case-sensitive).
    """
    df = pd.read_csv(path, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    return df

def add_lag_features(df, cols=['Close'], nlags=5):
    """
    Add lag features: for each column in cols create col_lag1..col_lagN.
    Drops rows with NaNs (created by shifts).
    """
    df2 = df.copy()
    for c in cols:
        for lag in range(1, nlags + 1):
            df2[f'{c}_lag{lag}'] = df2[c].shift(lag)
    df2 = df2.dropna().reset_index(drop=True)
    return df2

def add_technical_indicators(df):
    """
    Adds simple technical indicators to the DataFrame.
    """
    df2 = df.copy()
    # SMA
    df2['SMA_5'] = df2['Close'].rolling(window=5).mean()
    df2['SMA_10'] = df2['Close'].rolling(window=10).mean()
    # EMA
    df2['EMA_10'] = df2['Close'].ewm(span=10, adjust=False).mean()
    # daily return
    df2['Return'] = df2['Close'].pct_change()
    # volatility
    df2['Volatility_5'] = df2['Return'].rolling(5).std()
    df2 = df2.dropna().reset_index(drop=True)
    return df2

def prepare_features(df, nlags=5):
    """
    Prepare dataset: technicals + lag features + target (next day's Close as Close_next).
    Returns DataFrame ready for train/test split.
    """
    df2 = add_technical_indicators(df)
    df2 = add_lag_features(df2, cols=['Close', 'Open', 'High', 'Low'], nlags=nlags)
    df2['Close_next'] = df2['Close'].shift(-1)
    df2 = df2.dropna().reset_index(drop=True)
    return df2

def train_test_split_time_series(df, feature_cols, target_col='Close_next', test_size=0.2):
    """
    Time-series split: first (1-test_size) for train, last test_size for test.
    """
    n = len(df)
    split = int(n * (1 - test_size))
    X_train = df[feature_cols].iloc[:split].values
    y_train = df[target_col].iloc[:split].values
    X_test = df[feature_cols].iloc[split:].values
    y_test = df[target_col].iloc[split:].values
    return X_train, X_test, y_train, y_test
