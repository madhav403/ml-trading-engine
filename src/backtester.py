import pandas as pd
import numpy as np

class Backtester:
    def __init__(self, data, ml_engine, initial_capital=100000):
        self.data = data.copy()
        self.ml_engine = ml_engine
        self.initial_capital = initial_capital
        
    def run(self):
        df = self.data
        features = self.ml_engine.features
        
        # 1. Ask the AI to predict every single day in the historical dataset
        df['Signal'] = self.ml_engine.model.predict(df[features])
        
        # 2. Calculate the baseline: What if we just bought and held? (The Market Return)
        df['Daily_Return'] = df['Close'].pct_change()
        
        # 3. Calculate Strategy Return: We only earn the daily return IF the AI told us to Buy/Hold (Signal == 1) yesterday.
        df['Strategy_Return'] = df['Signal'].shift(1) * df['Daily_Return']
        
        # 4. Compound the money over time
        df['Cumulative_Market'] = self.initial_capital * (1 + df['Daily_Return']).cumprod()
        df['Cumulative_Strategy'] = self.initial_capital * (1 + df['Strategy_Return']).cumprod()
        
        # Drop the first few rows where math is calculating (NaNs)
        df.dropna(subset=['Strategy_Return', 'Cumulative_Strategy'], inplace=True)
        
        # 5. Calculate Final Scoreboard Metrics
        total_market_return = ((df['Cumulative_Market'].iloc[-1] / self.initial_capital) - 1) * 100
        total_strategy_return = ((df['Cumulative_Strategy'].iloc[-1] / self.initial_capital) - 1) * 100
        
        metrics = {
            "Total Market Return (%)": total_market_return,
            "Total Strategy Return (%)": total_strategy_return,
            "Outperformance (%)": total_strategy_return - total_market_return,
            "Final Cash (Market)": df['Cumulative_Market'].iloc[-1],
            "Final Cash (Strategy)": df['Cumulative_Strategy'].iloc[-1]
        }
        
        return df, metrics