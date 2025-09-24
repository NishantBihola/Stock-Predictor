# src/analyzer.py
import matplotlib.pyplot as plt
import seaborn as sns
from .utils import save_plot

class Analyzer:
    def __init__(self, df):
        self.df = df

    def plot_price(self, save=True, fname='price.png'):
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(self.df['Date'], self.df['Close'])
        ax.set_title('Close Price')
        ax.set_xlabel('Date')
        ax.set_ylabel('Close')
        if save:
            return save_plot(fig, fname)
        return fig

    def plot_returns_hist(self, save=True, fname='returns_hist.png'):
        fig, ax = plt.subplots(figsize=(8, 4))
        returns = self.df['Close'].pct_change().dropna()
        sns.histplot(returns, ax=ax, bins=50, kde=False)
        ax.set_title('Daily Returns Distribution')
        if save:
            return save_plot(fig, fname)
        return fig

    def plot_correlation(self, df_features, save=True, fname='corr.png'):
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df_features.corr()
        sns.heatmap(corr, annot=True, fmt='.2f', ax=ax)
        ax.set_title('Feature Correlation')
        if save:
            return save_plot(fig, fname)
        return fig
