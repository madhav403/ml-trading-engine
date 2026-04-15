from src.data_engine import MarketDataEngine
from src.ml_engine import MLEngine
from src.backtester import Backtester

if __name__ == "__main__":
    ticker = "RENUKA.NS"
    
    print(f"--- INITIALIZING QUANT PIPELINE FOR {ticker} ---\n")
    
    # 1. Fetch & Prepare Data
    data_engine = MarketDataEngine(ticker=ticker, period="5y")
    data_engine.fetch_data()
    processed_data = data_engine.engineer_features()
    
    # 2. Train AI & Generate Signals
    ml_engine = MLEngine()
    data_with_signals = ml_engine.train_and_predict(processed_data)
    
    # 3. Simulate Trades & Plot Real-World Performance
    backtester = Backtester(data_with_signals)
    backtester.run_backtest()
    backtester.plot_results(ticker)

    # =================================================================
    # 4. LIVE INFERENCE: Predicting Tomorrow's Movement
    # =================================================================
    print("\n--- LIVE AI PREDICTION ---")
    
    # Isolate the very last row of our dataset (Today's live data)
    todays_data = processed_data.iloc[-1:]
    
    # Extract only the specific features the model was trained to look at
    todays_features = todays_data[ml_engine.features]
    
    # Ask the trained model to predict what happens next
    prediction = ml_engine.model.predict(todays_features)[0]
    
    print(f"Analyzing current data for {ticker}...")
    
    # Output the final verdict
    if prediction == 1:
        print(f"🤖 VERDICT: The AI predicts an UPTREND. Signal is BUY/HOLD for tomorrow.")
    else:
        print(f"🤖 VERDICT: The AI predicts a DOWNTREND. Signal is SELL/CASH OUT for tomorrow.")