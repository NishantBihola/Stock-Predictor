# Stock_Price_Predictor_Notebook.py

# ==============================
# 📌 Phase 1: Import Libraries
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score

from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout

# ==============================
# 📌 Phase 2: Load Dataset
# ==============================
# Path to one stock file (example: Apple)
data_path = "../data/Stocks/aapl.us.txt"  # adjust path if needed
df = pd.read_csv(data_path)

print("Dataset Shape:", df.shape)
print(df.head())

# ==============================
# 📌 Phase 3: Data Preprocessing
# ==============================
# Keep only 'Date' and 'Close'
df = df[['Date', 'Close']]
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

plt.figure(figsize=(12,6))
plt.plot(df['Date'], df['Close'])
plt.title("Apple Stock Price History")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.show()

# Normalize prices for LSTM
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(df[['Close']])

# Create sequences
def create_sequences(data, seq_len=60):
    X, y = [], []
    for i in range(len(data)-seq_len-1):
        X.append(data[i:(i+seq_len), 0])
        y.append(data[i+seq_len, 0])
    return np.array(X), np.array(y)

SEQ_LEN = 60
X, y = create_sequences(scaled_data, SEQ_LEN)

# Reshape for LSTM [samples, time_steps, features]
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ==============================
# 📌 Phase 4: Build LSTM Model
# ==============================
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model.add(Dropout(0.2))
model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mean_squared_error")

# ==============================
# 📌 Phase 5: Train Model
# ==============================
history = model.fit(X_train, y_train, batch_size=32, epochs=10, validation_data=(X_test, y_test))

# ==============================
# 📌 Phase 6: Evaluate Model
# ==============================
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions.reshape(-1,1))
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1,1))

rmse = np.sqrt(mean_squared_error(y_test_rescaled, predictions))
r2 = r2_score(y_test_rescaled, predictions)

print("RMSE:", rmse)
print("R² Score:", r2)

# ==============================
# 📌 Phase 7: Plot Results
# ==============================
plt.figure(figsize=(12,6))
plt.plot(y_test_rescaled, label="True Price")
plt.plot(predictions, label="Predicted Price")
plt.title("Apple Stock Price Prediction")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
plt.show()
