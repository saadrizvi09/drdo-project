
Hybrid HMM-SVR Crypto Regime Detector

📊 Overview

This application is a Market Regime Detector and Volatility Forecaster for cryptocurrency markets. It implements a Hybrid Machine Learning Model that combines Unsupervised Learning (Hidden Markov Models) with Supervised Learning (Support Vector Regression).

This architecture is strictly aligned with the findings of a Systematic Literature Review (2022) on cryptocurrency volatility, which identified Markov-Switching models as the consensus method for regime detection and SVM/SVR as a top-performing technique for forecasting.

🔬 Scientific Basis

The methodology is derived from the following core findings in financial literature:

Regime Detection (HMM): Markets switch between latent states (e.g., "Steady Bull" vs. "Crash"). Standard models fail to capture these structural breaks. We use Gaussian Hidden Markov Models (HMM) to probabilistically identify these states.

![alt text](image-2.png)

Volatility Forecasting (SVR): While GARCH is traditional, the literature (e.g., Peng et al. 2018, Aras 2021) suggests that Support Vector Regression (SVR) often outperforms by capturing non-linear patterns.

![alt text](image-1.png)


The Leverage Effect: Financial markets exhibit "Asymmetric Volatility"—bad news (price drops) generates significantly higher volatility than good news. This model explicitly engineers features to capture this "Downside Impact."

![alt text](image.png)


🚀 Features

1. Unsupervised Regime Identification

Automatically detects 2-4 hidden market states (e.g., Calm, Transition, Crash).

Visualizes regimes directly on the price chart.

Uses Volatility and Log Returns as state determinants.

2. Hybrid Volatility Forecasting

Uses the detected Regime as a context feature.

Feeds Regime + Market Data into an SVR (Support Vector Regression) model.

Predicts the exact volatility risk for the next day.

Metric Tracking: Displays MSE (Mean Squared Error) and MAE (Mean Absolute Error) to validate accuracy.

3. Leverage Effect Analysis

Visualizes the "Volatility Smile/Smirk" to prove that negative returns drive higher risk in your specific dataset.

🛠️ Installation

Prerequisites

You need Python installed. This app relies on hmmlearn for the Markov models and scikit-learn for the SVR.

pip install streamlit yfinance pandas numpy hmmlearn scikit-learn plotly


Dependencies

streamlit: UI framework.

yfinance: Fetches historical crypto data.

hmmlearn: Implements the Hidden Markov Models.

scikit-learn: Implements Support Vector Regression and scaling.

plotly: Interactive financial charts.

🏃‍♂️ Usage

Save the application code as hmm_regime.py.

Run the application using Streamlit:

streamlit run hmm_regime.py


Configuration:

Ticker: Enter any Yahoo Finance ticker (e.g., BTC-USD, ETH-USD, SOL-USD).

Date Range: Select the historical period for training.

HMM States: Choose how many regimes to detect (Recommended: 3).

🧠 How it Works (The Hybrid Pipeline)

Step 1: Feature Engineering

Calculates Log Returns and Rolling Volatility.

Creates a specific Downside Volatility feature to capture the leverage effect.

Step 2: The "Historian" (HMM)

The HMM scans the history and groups days into clusters (Regimes) based on their statistical behavior.

It sorts them logically (State 0 = Lowest Risk, State N = Highest Risk).

Step 3: The "Forecaster" (SVR)

The SVR takes the Regime Label (from Step 2) plus the recent price action.

It fits a regression tube (Epsilon-Tube) to predict tomorrow's volatility, minimizing error while ignoring small market noise.

📄 License

This project is an educational implementation based on academic research findings regarding financial time-series analysis.