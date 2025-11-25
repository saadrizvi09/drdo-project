# Hybrid HMM-SVR Crypto Regime Detector

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Framework](https://img.shields.io/badge/Framework-Streamlit-red)
![ML](https://img.shields.io/badge/ML-Scikit--Learn%20|%20Hmmlearn-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 📊 Overview

The **Hybrid HMM-SVR Regime Detector** is a specialized financial analytics tool designed to forecast cryptocurrency volatility by understanding market context.

Unlike traditional linear models, this application implements a **Hybrid Machine Learning Architecture** that combines Unsupervised Learning (**Hidden Markov Models**) with Supervised Learning (**Support Vector Regression**).

> **Scientific Consensus:** This architecture is strictly aligned with findings from a **Systematic Literature Review (2022)** on cryptocurrency volatility. The review identified Markov-Switching models as the consensus method for regime detection and SVM/SVR as a top-performing technique for non-linear forecasting.

---

## 🔬 Scientific Basis

The methodology is derived from three core concepts in quantitative finance literature:

### 1. Regime Detection (HMM)
Financial markets are not stationary; they switch between latent states (e.g., "Steady Bull" vs. "Panic Crash"). Standard models fail to capture these structural breaks. We use **Gaussian Hidden Markov Models (HMM)** to probabilistically identify these hidden states based on observed returns and volatility. Below is the regime detection for a volatile coin like Solana

![HMM Regime Detection](image-2.png)
*Figure 1: HMM delineating market regimes (Bullish vs. Bearish/Crash).*

### 2. Volatility Forecasting (SVR)
While GARCH is the traditional econometric approach, modern literature (*Peng et al. 2018, Aras 2021*) suggests that **Support Vector Regression (SVR)** frequently outperforms GARCH in crypto markets by capturing complex, non-linear patterns inherent in digital assets.

![SVR Forecasting](image-1.png)
*Figure 2: SVR capturing non-linear volatility trends compared to actuals.*

### 3. The Leverage Effect
Markets exhibit "Asymmetric Volatility"—bad news (price drops) tends to generate significantly higher future volatility than good news. This model engineers specific features to capture this **"Downside Impact"** or "Smirk. (Notice the red points)"

![Leverage Effect](image.png)
*Figure 3: The Leverage Effect (Volatility Smile/Smirk) analysis.*

---

## 🚀 Key Features

| Feature | Description |
| :--- | :--- |
| **Unsupervised Regime ID** | Automatically detects 2-4 hidden market states (Calm, Transition, Crash) and visualizes them directly on price charts. |
| **Hybrid Forecasting** | Uses the detected **Regime** as a context feature, feeding it into an SVR model to predict next-day volatility risk. |
| **Metric Tracking** | Real-time calculation of **MSE** (Mean Squared Error) and **MAE** (Mean Absolute Error) to validate model accuracy. |
| **Leverage Analysis** | Visualizes the "Volatility Smile" to empirically prove that negative returns drive higher risk in your specific dataset. |

---

## 🧠 The Hybrid Pipeline

The model follows a strict three-step pipeline to transform raw data into actionable risk insights.

### Step 1: Feature Engineering
* Calculates **Log Returns** and **Rolling Volatility**.
* Computes a **Downside Volatility** feature to mathematically represent the leverage effect.

### Step 2: The "Historian" (Unsupervised HMM)
* The HMM scans historical data and clusters days into "Regimes" based on statistical behavior.
* *Logic:* It sorts states such that **State 0 = Lowest Risk** and **State N = Highest Risk**.

### Step 3: The "Forecaster" (Supervised SVR)
* The SVR takes the **Regime Label** (from Step 2) combined with recent price action.
* It fits a regression tube (Epsilon-Tube) to predict tomorrow's volatility, minimizing error while ignoring insignificant market noise.

---

## 🛠️ Installation

### Prerequisites
Ensure you have Python 3.8+ installed.

### Dependencies
This project relies on `hmmlearn` for Markov switching and `scikit-learn` for regression.

```bash
pip install streamlit yfinance pandas numpy hmmlearn scikit-learn plotly