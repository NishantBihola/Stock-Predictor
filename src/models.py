# src/models.py
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

class ModelFactory:
    @staticmethod
    def linear():
        return LinearRegression()

    @staticmethod
    def knn(k=5):
        return KNeighborsRegressor(n_neighbors=k)

    @staticmethod
    def decision_tree():
        return DecisionTreeRegressor()

    @staticmethod
    def random_forest(n_estimators=100):
        return RandomForestRegressor(n_estimators=n_estimators, random_state=42)

    @staticmethod
    def svr():
        return SVR()

    @staticmethod
    def build_lstm(input_shape, units=50, dropout=0.2):
        model = Sequential()
        model.add(LSTM(units, input_shape=input_shape, return_sequences=False))
        model.add(Dropout(dropout))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse')
        return model
