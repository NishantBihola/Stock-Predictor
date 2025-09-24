
---

## `main.py`
```python
# main.py
import argparse
import os
from src.data_utils import read_stock_csv, prepare_features, train_test_split_time_series
from src.models import ModelFactory
from src.trainer import Trainer
from src.analyzer import Analyzer
from sklearn.preprocessing import StandardScaler
import numpy as np

def demo(csv_path):
    print('Loading:', csv_path)
    df = read_stock_csv(csv_path)
    print('Rows loaded:', len(df))
    an = Analyzer(df)
    an.plot_price()
    an.plot_returns_hist()

    df_prepared = prepare_features(df, nlags=5)
    # auto feature selection (exclude Date, Close_next, Close)
    feature_cols = [c for c in df_prepared.columns if c not in ['Date', 'Close_next', 'Close']]
    print('Feature columns:', len(feature_cols))

    X_train, X_test, y_train, y_test = train_test_split_time_series(df_prepared, feature_cols, target_col='Close_next', test_size=0.2)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # Linear Regression
    lr = ModelFactory.linear()
    trainer = Trainer(lr)
    trainer.fit(X_train_scaled, y_train)
    results['linear'] = trainer.evaluate(X_test_scaled, y_test)
    print('Linear eval:', results['linear'])

    # Random Forest (no scaling needed)
    rf = ModelFactory.random_forest(n_estimators=100)
    trainer = Trainer(rf)
    trainer.fit(X_train, y_train)
    results['rf'] = trainer.evaluate(X_test, y_test)
    print('Random Forest eval:', results['rf'])

    # KNN (scaled)
    knn = ModelFactory.knn(k=5)
    trainer = Trainer(knn)
    trainer.fit(X_train_scaled, y_train)
    results['knn'] = trainer.evaluate(X_test_scaled, y_test)
    print('KNN eval:', results['knn'])

    # SVR (scaled)
    svr = ModelFactory.svr()
    trainer = Trainer(svr)
    trainer.fit(X_train_scaled, y_train)
    results['svr'] = trainer.evaluate(X_test_scaled, y_test)
    print('SVR eval:', results['svr'])

    # LSTM (optional) - prepare sequence shape if possible
    try:
        nlags = 5
        # we created lag features for 4 columns * nlags + technical indicators.
        # to reshape sensibly we split into (samples, nlags, features_per_timestep)
        # Here features_per_timestep = number_of_base_columns (4: Close/Open/High/Low)
        base_cols = ['Close', 'Open', 'High', 'Low']
        features_per_timestep = len(base_cols)
        expected_cols_for_seq = features_per_timestep * nlags
        if X_train_scaled.shape[1] >= expected_cols_for_seq:
            # take first expected_cols_for_seq columns as sequence columns (best-effort)
            X_train_seq = X_train_scaled[:, :expected_cols_for_seq].reshape((X_train_scaled.shape[0], nlags, features_per_timestep))
            X_test_seq = X_test_scaled[:, :expected_cols_for_seq].reshape((X_test_scaled.shape[0], nlags, features_per_timestep))
            lstm = ModelFactory.build_lstm(input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]), units=50)
            trainer = Trainer(lstm, is_keras=True)
            trainer.fit(X_train_seq, y_train, epochs=20, batch_size=32)
            results['lstm'] = trainer.evaluate(X_test_seq, y_test)
            print('LSTM eval:', results['lstm'])
        else:
            print('Skipping LSTM: not enough features to reshape into sequences.')
    except Exception as e:
        print('LSTM error (skipping):', e)

    print('\nAll results:')
    for k, v in results.items():
        print(k, v)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='data/AAPL.csv', help='Path to stock CSV file')
    parser.add_argument('--demo', action='store_true', help='Run demo')
    args = parser.parse_args()

    if args.demo:
        if not os.path.exists(args.csv):
            print('CSV not found at', args.csv)
        else:
            demo(args.csv)
    else:
        print('Run with --demo --csv path/to/stock.csv')
