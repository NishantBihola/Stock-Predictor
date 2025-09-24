# src/trainer.py
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class Trainer:
    def __init__(self, model, is_keras=False):
        self.model = model
        self.is_keras = is_keras

    def fit(self, X_train, y_train, **kwargs):
        if self.is_keras:
            epochs = kwargs.get('epochs', 50)
            batch_size = kwargs.get('batch_size', 32)
            self.model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
        else:
            self.model.fit(X_train, y_train)
        return self.model

    def predict(self, X):
        if self.is_keras:
            preds = self.model.predict(X).ravel()
            return preds
        return self.model.predict(X)

    def evaluate(self, X, y_true):
        preds = self.predict(X)
        mse = mean_squared_error(y_true, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, preds)
        r2 = r2_score(y_true, preds)
        return {'mse': float(mse), 'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2)}
