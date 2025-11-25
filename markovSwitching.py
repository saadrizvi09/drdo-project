import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- Page Config ---
st.set_page_config(
    page_title="Hybrid HMM-SVR Crypto Regime Detector",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
<style>
    .metric-card {
        background-color: #0e1117;
        border: 1px solid #262730;
        border-radius: 5px;
        padding: 15px;
        color: white;
    }
    .stPlotlyChart {
        background-color: #0e1117;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---

@st.cache_data
def fetch_data(ticker, start_date, end_date):
    """Fetches historical data from Yahoo Finance."""
    try:
        df = yf.download(ticker, start=start_date, end=end_date)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None

def calculate_paper_features(df, window=10):
    """
    Calculates features strictly based on paper findings:
    1. Log Returns (Standard)
    2. Realized Volatility (Standard)
    3. Leverage Effect Proxy (Downside Returns) - Paper notes asymmetry in volatility.
    """
    data = df.copy()
    
    # 1. Log Returns
    data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
    
    # 2. Realized Volatility (Rolling Std Dev)
    data['Volatility'] = data['Log_Returns'].rolling(window=window).std()
    
    # 3. Leverage Effect (Asymmetry)
    # The paper notes bad news impacts volatility more. 
    # We create a feature that only captures negative returns to feed the SVR.
    data['Downside_Returns'] = data['Log_Returns'].apply(lambda x: x if x < 0 else 0)
    data['Downside_Vol'] = data['Downside_Returns'].rolling(window=window).std()
    
    # Target for SVR: Predict Next Day's Volatility
    data['Target_Next_Vol'] = data['Volatility'].shift(-1)
    
    data = data.dropna()
    return data

def train_hybrid_model(data, n_states):
    """
    Implements the Hybrid approach:
    1. HMM for Regime Detection (Unsupervised)
    2. SVR for Volatility Forecasting (Supervised)
    """
    # --- PHASE 1: HMM (Regime Detection) ---
    # We use Returns and Volatility to identify the state
    X_hmm = data[['Log_Returns', 'Volatility']].values * 100 
    
    hmm_model = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=100, random_state=42)
    hmm_model.fit(X_hmm)
    hidden_states = hmm_model.predict(X_hmm)
    
    # Sort states by volatility logic (0=Low, N=High)
    state_volatility = []
    for i in range(n_states):
        avg_vol = X_hmm[hidden_states == i, 1].mean()
        state_volatility.append((i, avg_vol))
    state_volatility.sort(key=lambda x: x[1])
    
    mapping = {old_id: new_id for new_id, (old_id, _) in enumerate(state_volatility)}
    sorted_hidden_states = np.array([mapping[s] for s in hidden_states])
    
    # Add regimes to data for SVR to use
    data['Regime'] = sorted_hidden_states
    
    # --- PHASE 2: SVR (Volatility Forecasting) ---
    # Paper Findings: SVM/SVR outperforms benchmarks for forecasting.
    # We use Regime, Returns, and Downside Vol (Leverage) to predict Target Vol.
    
    feature_cols = ['Log_Returns', 'Volatility', 'Downside_Vol', 'Regime']
    X_svr = data[feature_cols].values
    y_svr = data['Target_Next_Vol'].values
    
    # Scale features (Critical for SVR)
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X_svr)
    
    # Train/Test Split
    split = int(len(data) * 0.8)
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y_svr[:split], y_svr[split:]
    
    # Train SVR
    svr_model = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.01)
    svr_model.fit(X_train, y_train)
    
    # Predict
    preds_train = svr_model.predict(X_train)
    preds_test = svr_model.predict(X_test)
    
    # Combine predictions
    full_preds = np.concatenate([preds_train, preds_test])
    data['Predicted_Vol'] = full_preds
    
    metrics = {
        "MSE": mean_squared_error(y_test, preds_test),
        "MAE": mean_absolute_error(y_test, preds_test)
    }
    
    return data, hmm_model, svr_model, metrics

def get_regime_name(state_id, total_states):
    if total_states == 2:
        return "Calm (Bull)" if state_id == 0 else "High Vol (Bear)"
    elif total_states == 3:
        if state_id == 0: return "Steady/Bull"
        if state_id == 1: return "Transition/Sideways"
        return "Crash/High Vol"
    return f"Regime {state_id}"

# --- Main App Layout ---

st.title("🔬 Research-Aligned Hybrid Crypto Detector")
st.markdown("""
This app strictly follows the findings of the systematic literature review:
1.  **Regime Detection:** Uses **Markov-Switching (HMM)** (Identified as the "consensual" best method).
2.  **Forecasting:** Uses **Support Vector Regression (SVR)** (Identified as the top-performing ML technique).
3.  **Leverage Effect:** Incorporates **Downside Volatility** to account for asymmetric market shocks.
""")

# Sidebar
with st.sidebar:
    st.header("Configuration")
    ticker = st.text_input("Ticker", value="BTC-USD").upper()
    start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=365*4))
    end_date = st.date_input("End Date", value=datetime.now())
    st.divider()
    n_states = st.slider("HMM States", 2, 4, 3)

if st.button("Run Hybrid Analysis", type="primary"):
    with st.spinner("Applying HMM + SVR Hybrid Model..."):
        # 1. Fetch
        raw_df = fetch_data(ticker, start_date, end_date)
        
        if raw_df is not None:
            # 2. Process
            df_processed = calculate_paper_features(raw_df)
            
            # 3. Hybrid Training
            df_results, hmm, svr, metrics = train_hybrid_model(df_processed, n_states)
            
            # 4. Color Mapping
            df_results['Regime Name'] = df_results['Regime'].apply(lambda x: get_regime_name(x, n_states))
            color_map = {
                "Steady/Bull": "#00CC96", "Calm (Bull)": "#00CC96",
                "Transition/Sideways": "#636EFA",
                "Crash/High Vol": "#EF553B", "High Vol (Bear)": "#EF553B"
            }
            
            # --- VISUALIZATION ---
            
            # Chart 1: Price & Regime (HMM Contribution)
            st.subheader("1. HMM Regime Identification")
            st.caption("Validating the paper's finding on Markov Switching for state detection.")
            
            fig_price = px.scatter(
                df_results.reset_index(),
                x='Date', y='Close',
                color='Regime Name',
                color_discrete_map=color_map,
                title=f"{ticker} Price History by Regime",
                hover_data=['Volatility', 'Downside_Vol']
            )
            fig_price.update_traces(marker=dict(size=3))
            st.plotly_chart(fig_price, use_container_width=True)
            
            # Chart 2: SVR Forecasting (SVM Contribution)
            st.subheader("2. SVR Volatility Forecast")
            st.caption("Validating the paper's finding that SVR outperforms in forecasting.")
            
            # Create a comparison chart for the Test set portion
            split_idx = int(len(df_results) * 0.8)
            test_data = df_results.iloc[split_idx:].copy()
            
            fig_svr = go.Figure()
            fig_svr.add_trace(go.Scatter(x=test_data.index, y=test_data['Target_Next_Vol'], name='Actual Volatility', line=dict(color='gray', width=1)))
            fig_svr.add_trace(go.Scatter(x=test_data.index, y=test_data['Predicted_Vol'], name='SVR Predicted Volatility', line=dict(color='orange', width=2)))
            fig_svr.update_layout(title="SVR Prediction Performance (Out-of-Sample)", xaxis_title="Date", yaxis_title="Volatility")
            st.plotly_chart(fig_svr, use_container_width=True)
            
            # Metrics Display
            c1, c2, c3 = st.columns(3)
            c1.metric("SVR Model Error (MSE)", f"{metrics['MSE']:.6f}")
            c2.metric("SVR Model Error (MAE)", f"{metrics['MAE']:.6f}")
            c3.info("The SVR model uses the HMM Regime + Downside Volatility as inputs to predict future risk.")

            # Chart 3: Asymmetry/Leverage Effect
            st.subheader("3. Leverage Effect Analysis")
            st.caption("Visualizing the paper's concept of 'Asymmetric Volatility' (Downside impact).")
            
            fig_lev = px.scatter(
                df_results,
                x='Log_Returns',
                y='Volatility',
                color='Regime Name',
                color_discrete_map=color_map,
                title="Volatility vs. Returns (Notice the 'V' shape - Asymmetry)",
                opacity=0.6
            )
            st.plotly_chart(fig_lev, use_container_width=True)

        else:
            st.error("No data found.")