import streamlit as st
import pandas as pd
from src.data_engine import MarketDataEngine
from src.ml_engine import MLEngine

def render_ml_tab():
    st.header("🧠 Live AI Inference Engine")
    
    if 'master_ticker' not in st.session_state:
        st.warning("⚠️ Waiting for Data... Please go to Tab 1 and search for a stock first!")
        return
        
    ticker = st.session_state['master_ticker']
    
    st.write(f"**Target Asset locked:** `{ticker}`")
    st.write("Train the Random Forest algorithm on the latest market data to predict a 3-day momentum swing.")
    
    st.markdown("---")
    
    if st.button(f"Train AI & Predict Tomorrow for {ticker}", type="primary"):
        
        data_engine = MarketDataEngine(ticker=ticker, period="2y")
        ml_engine = MLEngine()
        
        with st.spinner(f"Downloading historical data and training Random Forest on {ticker}..."):
            raw_data = data_engine.fetch_data()
            processed_data = data_engine.engineer_features()
            
            # ==========================================
            # THE FIX: Defensive Safety Net
            # ==========================================
            if processed_data.empty or len(processed_data) < 10:
                st.error(f"🚨 Not enough historical data found for {ticker} to train the AI.")
                st.warning("Why? The stock might be newly listed, or Yahoo Finance is temporarily rate-limiting your connection. Try waiting a minute or picking a massive blue-chip stock like 'RELIANCE.NS' or 'TCS.NS'!")
                return # Stops the rest of the code from running and crashing
            
            # Train the AI
            ml_engine.model.fit(processed_data[ml_engine.features], processed_data['Target'])
            
            # Isolate TODAY
            todays_data = processed_data.iloc[-1:]
            todays_features = todays_data[ml_engine.features]
            
            # Get the Prediction AND the Confidence Score
            prediction = ml_engine.model.predict(todays_features)[0]
            confidence_array = ml_engine.model.predict_proba(todays_features)[0]
            
            sell_confidence = confidence_array[0] * 100
            buy_confidence = confidence_array[1] * 100
            
            current_price = todays_data['Close'].values[0]
            latest_date = todays_data.index[0].strftime('%Y-%m-%d')
            
        st.header("🔮 AI Prediction Results")
        st.caption(f"Based on market close data for: {latest_date}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.info("📊 **Current Market Status**")
            st.metric(label="Latest Close Price", value=f"₹{current_price:,.2f}")
            
        with col2:
            if prediction == 1:
                st.success(f"🤖 **VERDICT: UPTREND DETECTED ({buy_confidence:.1f}% Certainty) 📈**")
                st.subheader("ACTION: **BUY / HOLD**")
            else:
                st.error(f"🤖 **VERDICT: DOWNTREND DETECTED ({sell_confidence:.1f}% Certainty) 📉**")
                st.subheader("ACTION: **SELL / CASH OUT**")
                
        st.markdown("---")
        
        st.subheader("🔍 On what basis did the AI make this decision?")
        st.write("To make this prediction, the Random Forest algorithm looked at today's specific mathematical clues (features) and compared them to thousands of historical patterns it just learned.")
        
        st.write("**Here is exactly what the AI 'saw' today right before predicting:**")
        
        clues_col1, clues_col2, clues_col3 = st.columns(3)
        with clues_col1:
            st.metric("Fast Trend (SMA 20)", f"₹{todays_features['SMA_20'].values[0]:.2f}")
            st.metric("Slow Trend (SMA 50)", f"₹{todays_features['SMA_50'].values[0]:.2f}")
        with clues_col2:
            volatility_pct = todays_features['Volatility'].values[0] * 100
            volume_chg_pct = todays_features['Volume_Change'].values[0] * 100
            st.metric("Daily Volatility (Fear)", f"{volatility_pct:.2f}%")
            st.metric("Volume Change", f"{volume_chg_pct:.2f}%")
        with clues_col3:
            rsi_val = todays_features['RSI_14'].values[0]
            macd_val = todays_features['MACD'].values[0]
            if rsi_val > 70: rsi_label = "🔴 Overbought"
            elif rsi_val < 30: rsi_label = "🟢 Oversold"
            else: rsi_label = "🟡 Neutral"
            st.metric(f"Momentum (RSI) - {rsi_label}", f"{rsi_val:.1f}/100")
            st.metric("Trend Strength (MACD)", f"{macd_val:.2f}")
            
        st.caption("*If Volume is spiking while RSI is rising from Oversold, the AI learns whales are buying. If Volatility is high and MACD crosses down, the AI learns to trigger a Sell signal to avoid a crash.*")