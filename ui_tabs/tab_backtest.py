import streamlit as st
from src.data_engine import MarketDataEngine
from src.ml_engine import MLEngine
from src.backtester import Backtester

def render_backtest_tab():
    st.header("⏳ The Time Machine (Backtester)")
    
    if 'master_ticker' not in st.session_state:
        st.warning("⚠️ Waiting for Data... Please go to Tab 1 and search for a stock first!")
        return
        
    ticker = st.session_state['master_ticker']
    st.write(f"**Target Asset locked:** `{ticker}`")
    st.write("Simulate how much money this AI would have made over the last 2 years.")
    
    # Let the user set their starting cash
    starting_cash = st.number_input("Initial Trading Capital (₹):", value=100000, step=10000)
    
    st.markdown("---")
    
    if st.button(f"Run Historical Backtest for {ticker}", type="primary"):
        data_engine = MarketDataEngine(ticker=ticker, period="2y")
        ml_engine = MLEngine()
        
        with st.spinner(f"Simulating trades over 2 years for {ticker}..."):
            raw_data = data_engine.fetch_data()
            processed_data = data_engine.engineer_features()
            
            # Train the model
            ml_engine.model.fit(processed_data[ml_engine.features], processed_data['Target'])
            
            # Run the Backtest
            backtester = Backtester(data=processed_data, ml_engine=ml_engine, initial_capital=starting_cash)
            results_df, metrics = backtester.run()
            
        # --- THE SCOREBOARD ---
        st.header("🏆 Backtest Results")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Initial Capital", f"₹{starting_cash:,.2f}")
        with col2:
            st.metric("Strategy Final Equity", f"₹{metrics['Final Cash (Strategy)']:,.2f}", f"{metrics['Total Strategy Return (%)']:.2f}%")
        with col3:
            st.metric("Market Final Equity (Buy & Hold)", f"₹{metrics['Final Cash (Market)']:,.2f}", f"{metrics['Total Market Return (%)']:.2f}%")
            
        st.markdown("---")
        
        # --- THE EQUITY CURVE CHART ---
        st.subheader("📈 Strategy vs. Market (Equity Curve)")
        st.caption("The blue line is your AI's bank account. The red line is what happens if you just bought and held.")
        
        # Streamlit easily plots multiple columns if you pass them as a list
        chart_data = results_df[['Cumulative_Strategy', 'Cumulative_Market']]
        st.line_chart(chart_data, color=["#00ff00", "#ff0000"]) # Green for AI, Red for Market