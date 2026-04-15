import streamlit as st
from ui_tabs.tab_data import render_data_tab
from ui_tabs.tab_ml import render_ml_tab
from ui_tabs.tab_backtest import render_backtest_tab

# Page configuration
st.set_page_config(page_title="Quant Trading Engine", layout="wide", page_icon="📈")

st.title("Algo-Trading Machine Learning Engine")

# Create the 3 Tabs
tab1, tab2, tab3 = st.tabs(["1. Market Data", "2. ML Brain", "3. Backtest Time Machine"])

with tab1:
    render_data_tab()
    
with tab2:
    render_ml_tab()

with tab3:
    render_backtest_tab()