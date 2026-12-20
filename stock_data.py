from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "stock_data_july_2025.csv"


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


# =============================================================================
# 3. Load Data & Compute Financial Indicators
# =============================================================================
@st.cache_data(show_spinner=False)
def load_stock_data() -> pd.DataFrame:
    """Load raw stock CSV, clean it, and compute returns, SMA, volatility, and momentum."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by=["Ticker", "Date"]).drop_duplicates(subset=["Ticker", "Date"]).dropna()

    # Calculate time-series indicators per stock
    df["Daily_Return"] = df.groupby("Ticker")["Close Price"].pct_change()
    df["SMA_10"] = df.groupby("Ticker")["Close Price"].transform(lambda x: x.rolling(10).mean())
    df["Rolling_Volatility_10"] = df.groupby("Ticker")["Daily_Return"].transform(
        lambda x: x.rolling(10).std() * np.sqrt(252)
    )
    df["Momentum_5"] = df.groupby("Ticker")["Close Price"].pct_change(periods=5)

    # Remove initial rolling-window NaN rows
    df = df.dropna().reset_index(drop=True)

    # Display-friendly derived columns (never used as model features)
    df["Daily_Return_Pct"] = df["Daily_Return"] * 100
    df["Session_Change"] = df["Close Price"] - df["Open Price"]

    # Assign risk labels using 33rd and 67th percentiles of volatility
    low_q = df["Rolling_Volatility_10"].quantile(0.33)
    high_q = df["Rolling_Volatility_10"].quantile(0.67)
    df["Risk_Category"] = np.where(
        df["Rolling_Volatility_10"] <= low_q,
        "Low Risk",
        np.where(df["Rolling_Volatility_10"] <= high_q, "Medium Risk", "High Risk"),
    )
    return df
