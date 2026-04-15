import yfinance as yf
import pandas as pd

class MarketDataEngine:
    def __init__(self, ticker, period="2y"):
        self.ticker = ticker
        self.period = period
        # Initialize the variable so the object knows it exists
        self.raw_data = None 

    def fetch_data(self):
        """Downloads the daily data from Yahoo Finance."""
        df = yf.download(self.ticker, period=self.period)
        
        # ==========================================
        # THE FIX: The Multi-Index Flattener
        # If yfinance gives us stacked columns, we drop the ticker row 
        # so we just have clean 'Open', 'High', 'Low', 'Close', 'Volume'
        # ==========================================
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
            
        # Ensure data is strictly numeric (prevents other hidden pandas errors)
        df = df.apply(pd.to_numeric, errors='coerce')
        
        # Save the downloaded data to the object's memory backpack
        self.raw_data = df 
        
        return df

    def engineer_features(self):
        """Translates raw price data into advanced mathematical clues for the AI."""
        
        # Safety check: If we haven't fetched the data yet, do it now
        if self.raw_data is None:
            self.fetch_data()
            
        df = self.raw_data.copy()
        
        # 1. Trend & Fear (Original Features)
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['Volatility'] = (df['High'] - df['Low']) / df['Close']
        df['Volume_Change'] = df['Volume'].pct_change()
        
        # ==========================================
        # 2. Momentum Intelligence (RSI & MACD)
        # ==========================================
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).ewm(alpha=1/14, adjust=False).mean()
        loss = -delta.where(delta < 0, 0).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / loss
        df['RSI_14'] = 100 - (100 / (1 + rs))
        
        ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema_12 - ema_26
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

        # ==========================================
        # 3. The 3-Day Swing Target
        # ==========================================
        df['Future_3D_Close'] = df['Close'].shift(-3)
        df['Target'] = (df['Future_3D_Close'] > (df['Close'] * 1.01)).astype(int)
        
        # Clean up the math artifacts
        df.replace([float('inf'), float('-inf')], float('nan'), inplace=True)
        df.dropna(inplace=True)
        
        return df