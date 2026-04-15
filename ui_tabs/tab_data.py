import streamlit as st
import requests
from src.data_engine import MarketDataEngine

@st.cache_data(ttl=300) 
def get_live_tickers(search_query):
    """A relentless multi-pass searcher that forces Yahoo to find Indian equities."""
    url = "https://query2.finance.yahoo.com/v1/finance/search"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'} 
    
    # Helper function to ping Yahoo
    def fetch_yahoo(query_string):
        try:
            params = {"q": query_string, "quotesCount": 30, "newsCount": 0}
            response = requests.get(url, params=params, headers=headers)
            return response.json().get('quotes', [])
        except Exception:
            return []

    # We will try these search variations one by one. 
    # The moment one of them finds an Indian stock, it stops and returns the data.
    search_strategies = [
        f"{search_query.strip()} NSE",   # Strategy 1: The NSE Hack
        f"{search_query.strip()} India", # Strategy 2: The India Hack
        f"{search_query.strip()}",       # Strategy 3: Just the raw word
        f"{search_query.strip()}.NS"     # Strategy 4: Brute-force the NSE ticker extension
    ]
    
    results = {}
    
    for strategy_query in search_strategies:
        quotes = fetch_yahoo(strategy_query)
        
        for q in quotes:
            symbol = q.get('symbol', '').upper()
            name = q.get('shortname', q.get('longname', symbol))
            exchange = q.get('exchange', 'Unknown')
            type_disp = q.get('quoteType', 'UNKNOWN')
            
            # STRICT INDIA FILTER
            if type_disp in ['EQUITY', 'ETF', 'INDEX']:
                if symbol.endswith('.NS') or symbol.endswith('.BO'):
                    display_text = f"{name} ({symbol}) - {exchange}"
                    results[display_text] = symbol
        
        # If our current strategy found at least one Indian stock, stop searching!
        if results:
            break
            
    return results


def render_data_tab():
    st.header("Market Data Engine")
    
    # 1. The Live Search Bar
    st.write("🔍 **Search Indian markets (e.g., 'hdfc', 'tata', 'reliance'):**")
    search_query = st.text_input("Type a company name and press Enter to search:", value="")
    
    ticker = None
    
    # 2. If the user typed something, hit the live API
    if search_query:
        with st.spinner(f"Searching NSE/BSE for '{search_query}'..."):
            search_results = get_live_tickers(search_query)
            
        if search_results:
            # Show the dropdown with the live results
            selected_display = st.selectbox(
                "Select the exact asset:", 
                options=list(search_results.keys())
            )
            ticker = search_results[selected_display]
            
            # ==========================================
            # NEW: Save the chosen ticker to the memory backpack!
            # ==========================================
            st.session_state['master_ticker'] = ticker
            
            st.caption(f"Backend Target: `{ticker}`")
        else:
            st.warning("No Indian stocks found for that search. Try a different name or add '.NS' to the end.")
    
    st.markdown("---")
    
    # 3. Only show the Engine button if a valid ticker has been selected
    if ticker:
        if st.button(f"Clean Data & Engineer Features for {ticker}", type="primary"):
            
            # Initialize the backend engine and fetch raw data
            engine = MarketDataEngine(ticker=ticker, period="5y")
            raw_data = engine.fetch_data()
            
            with st.spinner("Calculating Moving Averages and Volatility..."):
                clean_data = engine.engineer_features()
            
            # Create a side-by-side layout (2 columns)
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Raw Data (Yahoo)")
                st.dataframe(raw_data[['Open', 'High', 'Low', 'Close', 'Volume']].tail(15), use_container_width=True)
                
            with col2:
                st.subheader("Engineered ML Features")
                st.dataframe(clean_data[['Close', 'SMA_20', 'SMA_50', 'Volatility', 'Volume_Change', 'Target']].tail(15), use_container_width=True)
                
            st.markdown("---")
            st.header("Technical Visualizations")
            
            # Graph 1: Price and Trendlines
            st.subheader("1. Price vs. Moving Averages")
            st.caption("Notice how the SMA_20 and SMA_50 act as dynamic support and resistance lines.")
            st.line_chart(clean_data[['Close', 'SMA_20', 'SMA_50']])
            
            # Graph 2: Volatility Spikes
            st.subheader("2. Market Volatility (Fear Index)")
            st.caption("Large spikes indicate massive daily price swings (High uncertainty).")
            st.line_chart(clean_data['Volatility'], color="#FF4B4B")