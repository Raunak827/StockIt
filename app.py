"""
Stock Market Risk Classification & Portfolio Optimization Dashboard
===================================================================
Interactive Streamlit app covering:
- Historical Stock Price, Trading Volume & Rolling Volatility Trends
- Risk Category Classification (Logistic Regression, Random Forest, XGBoost, SVM)
- Next-Day Volatility Forecasting (Random Forest & XGBoost Regressors)
- Performance Evaluation Across Market Volatility Conditions
- Portfolio Risk Optimization (Modern Portfolio Theory & Value at Risk)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Use XGBoost if installed; otherwise fall back to Scikit-learn Gradient Boosting
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


# =============================================================================
# 1. Page Setup & Project Constants
# =============================================================================
st.set_page_config(
    page_title="Stock Market Risk & Portfolio Dashboard",
    page_icon="📈",
    layout="wide",
)

RISK_ORDER = ["Low Risk", "Medium Risk", "High Risk"]
RISK_COLORS = {
    "Low Risk": "#2ca02c",
    "Medium Risk": "#ff7f0e",
    "High Risk": "#d62728",
}

# Core features listed in the project specification (§26.4 & §26.5)
FEATURE_NUM_COLS = [
    "Open Price",
    "High Price",
    "Low Price",
    "Close Price",
    "Volume Traded",
    "Daily_Return",
    "SMA_10",
    "Rolling_Volatility_10",
    "Momentum_5",
    "Market Cap",
    "PE Ratio",
]

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "stock_data_july_2025.csv"


# =============================================================================
# 2. Load Data & Compute Financial Indicators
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

    # Assign risk labels using 33rd and 67th percentiles of volatility
    low_q = df["Rolling_Volatility_10"].quantile(0.33)
    high_q = df["Rolling_Volatility_10"].quantile(0.67)
    df["Risk_Category"] = np.where(
        df["Rolling_Volatility_10"] <= low_q,
        "Low Risk",
        np.where(df["Rolling_Volatility_10"] <= high_q, "Medium Risk", "High Risk"),
    )
    return df


# =============================================================================
# 3. Time-Based Train-Test Split & Model Training (No Data Leakage)
# =============================================================================
@st.cache_resource(show_spinner="Training ML models on chronological split...")
def train_models(train_ratio: float = 0.70) -> dict:
    """Split data chronologically (past -> train, recent -> test) and train all models."""
    df_ts = load_stock_data().copy()

    # Predict NEXT-DAY volatility so today's features never leak tomorrow's target
    df_ts["Target_Volatility"] = df_ts.groupby("Ticker")["Rolling_Volatility_10"].shift(-1)
    df_ts = df_ts.dropna(subset=["Target_Volatility"]).reset_index(drop=True)

    # Chronological cutoff date
    unique_dates = np.sort(df_ts["Date"].unique())
    split_idx = min(max(int(len(unique_dates) * train_ratio), 1), len(unique_dates) - 1)
    split_date = pd.Timestamp(unique_dates[split_idx])

    train_df = df_ts[df_ts["Date"] < split_date].copy()
    test_df = df_ts[df_ts["Date"] >= split_date].copy()

    # Compute risk thresholds strictly on training data
    low_thresh = train_df["Target_Volatility"].quantile(0.33)
    high_thresh = train_df["Target_Volatility"].quantile(0.67)
    risk_to_id = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}

    for subset in (train_df, test_df):
        subset["Target_Risk_Label"] = np.where(
            subset["Target_Volatility"] <= low_thresh,
            "Low Risk",
            np.where(subset["Target_Volatility"] <= high_thresh, "Medium Risk", "High Risk"),
        )
        subset["Target_Risk"] = subset["Target_Risk_Label"].map(risk_to_id)

    # One-hot encode Sector and align test columns with training columns
    train_enc = pd.get_dummies(train_df, columns=["Sector"], drop_first=True)
    test_enc = pd.get_dummies(test_df, columns=["Sector"], drop_first=True).reindex(
        columns=train_enc.columns, fill_value=0
    )
    sector_cols = [c for c in train_enc.columns if c.startswith("Sector_")]
    feature_cols = FEATURE_NUM_COLS + sector_cols

    # Scale numeric features using ONLY training statistics
    scaler = StandardScaler()
    X_train = train_enc[feature_cols].copy()
    X_test = test_enc[feature_cols].copy()
    X_train[FEATURE_NUM_COLS] = scaler.fit_transform(X_train[FEATURE_NUM_COLS])
    X_test[FEATURE_NUM_COLS] = scaler.transform(X_test[FEATURE_NUM_COLS])

    y_train_cls, y_test_cls = train_df["Target_Risk"].values, test_df["Target_Risk"].values
    y_train_reg, y_test_reg = train_df["Target_Volatility"].values, test_df["Target_Volatility"].values

    # Initialize XGBoost or Gradient Boosting fallback
    xgb_cls = (
        XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42, eval_metric="mlogloss")
        if HAS_XGBOOST
        else GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    )
    xgb_reg = (
        XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42)
        if HAS_XGBOOST
        else GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    )

    # Train 4 Classification Models
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        "XGBoost" if HAS_XGBOOST else "XGBoost (GB Fallback)": xgb_cls,
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    }

    cls_metrics, cls_preds = [], {}
    for name, model in classifiers.items():
        model.fit(X_train, y_train_cls)
        preds = model.predict(X_test)
        cls_preds[name] = preds
        cls_metrics.append({
            "Model": name,
            "Accuracy (%)": accuracy_score(y_test_cls, preds) * 100,
            "Macro Precision (%)": precision_score(y_test_cls, preds, average="macro", zero_division=0) * 100,
            "Macro Recall (%)": recall_score(y_test_cls, preds, average="macro", zero_division=0) * 100,
            "Macro F1 (%)": f1_score(y_test_cls, preds, average="macro", zero_division=0) * 100,
        })

    cls_results_df = pd.DataFrame(cls_metrics).sort_values("Macro F1 (%)", ascending=False).reset_index(drop=True)

    # Train 2 Regression Models
    regressors = {
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        "XGBoost Regressor" if HAS_XGBOOST else "XGBoost Regressor (GB Fallback)": xgb_reg,
    }

    reg_metrics, reg_preds = [], {}
    for name, model in regressors.items():
        model.fit(X_train, y_train_reg)
        preds = model.predict(X_test)
        reg_preds[name] = preds
        reg_metrics.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test_reg, preds),
            "RMSE": float(np.sqrt(mean_squared_error(y_test_reg, preds))),
        })

    reg_results_df = pd.DataFrame(reg_metrics).sort_values("RMSE").reset_index(drop=True)

    return {
        "train_df": train_df,
        "test_df": test_df,
        "split_date": split_date,
        "low_thresh": low_thresh,
        "high_thresh": high_thresh,
        "feature_cols": feature_cols,
        "scaler": scaler,
        "classifiers": classifiers,
        "cls_results_df": cls_results_df,
        "cls_preds": cls_preds,
        "y_test_cls": y_test_cls,
        "regressors": regressors,
        "reg_results_df": reg_results_df,
        "reg_preds": reg_preds,
        "y_test_reg": y_test_reg,
    }


def build_feature_row(raw_row: pd.Series, feature_cols: list, scaler: StandardScaler) -> pd.DataFrame:
    """Convert one stock observation into a scaled DataFrame row for prediction."""
    row_dict = {col: 0.0 for col in feature_cols}
    for col in FEATURE_NUM_COLS:
        row_dict[col] = float(raw_row[col])
    sector_col = f"Sector_{raw_row['Sector']}"
    if sector_col in row_dict:
        row_dict[sector_col] = 1.0
    row_df = pd.DataFrame([row_dict], columns=feature_cols)
    row_df[FEATURE_NUM_COLS] = scaler.transform(row_df[FEATURE_NUM_COLS])
    return row_df


# =============================================================================
# 4. Sidebar Filters & Top KPI Summary
# =============================================================================
df = load_stock_data()

st.sidebar.header("Dashboard Filters")
all_sectors = sorted(df["Sector"].unique())
selected_sectors = st.sidebar.multiselect("Sectors", options=all_sectors, default=all_sectors)
if not selected_sectors:
    selected_sectors = all_sectors

filtered_df = df[df["Sector"].isin(selected_sectors)].copy()
available_tickers = sorted(filtered_df["Ticker"].unique())
default_idx = available_tickers.index("AAPL") if "AAPL" in available_tickers else 0
selected_ticker = st.sidebar.selectbox("Select Stock", options=available_tickers, index=default_idx)

train_ratio = st.sidebar.slider("Chronological Train Split (%)", 60, 85, 70, 5) / 100.0
artifacts = train_models(train_ratio=train_ratio)

st.title("📈 Stock Market Risk & Portfolio Dashboard")
st.caption("Risk Classification, Volatility Forecasting, and Portfolio Optimization (MPT & VaR) — Educational Use Only.")

best_cls = artifacts["cls_results_df"].iloc[0]
best_reg = artifacts["reg_results_df"].iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Stocks Analyzed", f"{filtered_df['Ticker'].nunique()}")
k2.metric("Median Annual Volatility", f"{filtered_df['Rolling_Volatility_10'].median():.3f}")
k3.metric(f"Best Classifier ({best_cls['Model']})", f"{best_cls['Accuracy (%)']:.1f}% Acc", f"Macro F1: {best_cls['Macro F1 (%)']:.1f}%")
k4.metric(f"Best Regressor ({best_reg['Model'].replace(' Regressor', '')})", f"RMSE: {best_reg['RMSE']:.4f}", f"MAE: {best_reg['MAE']:.4f}")

tab_trends, tab_eda, tab_cls, tab_reg, tab_port = st.tabs([
    "📊 Stock Trends & Volume",
    "⚡ Risk & Market EDA",
    "🎯 Classification & Regimes",
    "🔮 Volatility Forecasting",
    "💼 Portfolio Optimizer (MPT & VaR)",
])


# =============================================================================
# TAB 1: Stock Price, Trading Volume & Rolling Volatility Trends
# =============================================================================
with tab_trends:
    stock_df = filtered_df[filtered_df["Ticker"] == selected_ticker].sort_values("Date")
    latest = stock_df.iloc[-1]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Latest Close", f"${latest['Close Price']:,.2f}", f"{latest['Daily_Return']*100:+.2f}%")
    m2.metric("10-Day SMA", f"${latest['SMA_10']:,.2f}")
    m3.metric("Rolling Volatility", f"{latest['Rolling_Volatility_10']:.4f}")
    m4.metric("Current Risk Tier", latest["Risk_Category"])
    m5.metric("P/E Ratio", f"{latest['PE Ratio']:.2f}")

    c1, c2 = st.columns(2)
    with c1:
        fig_price = go.Figure()
        fig_price.add_trace(go.Scatter(x=stock_df["Date"], y=stock_df["Close Price"], mode="lines+markers", name="Close Price"))
        fig_price.add_trace(go.Scatter(x=stock_df["Date"], y=stock_df["SMA_10"], mode="lines", name="10-Day SMA", line=dict(dash="dash")))
        fig_price.update_layout(title=f"{selected_ticker}: Stock Price Trend & 10-Day SMA", xaxis_title="Date", yaxis_title="Price ($)", height=380)
        st.plotly_chart(fig_price, use_container_width=True)

    with c2:
        fig_vol_line = go.Figure()
        fig_vol_line.add_trace(go.Scatter(x=stock_df["Date"], y=stock_df["Rolling_Volatility_10"], mode="lines+markers", fill="tozeroy", name="Rolling Volatility", line=dict(color="#d62728")))
        fig_vol_line.add_hline(y=artifacts["low_thresh"], line_dash="dot", line_color="#2ca02c", annotation_text="Low/Med Cutoff")
        fig_vol_line.add_hline(y=artifacts["high_thresh"], line_dash="dot", line_color="#d62728", annotation_text="Med/High Cutoff")
        fig_vol_line.update_layout(title=f"{selected_ticker}: Rolling Volatility Line Chart", xaxis_title="Date", yaxis_title="Annualized Volatility", height=380)
        st.plotly_chart(fig_vol_line, use_container_width=True)

    # Trading Volume Trend (§26.6)
    fig_volume = px.bar(
        stock_df,
        x="Date",
        y="Volume Traded",
        title=f"{selected_ticker}: Trading Volume Trend",
        labels={"Volume Traded": "Shares Traded"},
        color_discrete_sequence=["#1f77b4"],
        height=320,
    )
    st.plotly_chart(fig_volume, use_container_width=True)


# =============================================================================
# TAB 2: Risk & Market Exploratory Data Analysis
# =============================================================================
with tab_eda:
    r1, r2 = st.columns(2)
    with r1:
        risk_counts = filtered_df["Risk_Category"].value_counts().reindex(RISK_ORDER, fill_value=0).reset_index()
        risk_counts.columns = ["Risk Category", "Observations"]
        fig_rc = px.bar(
            risk_counts, x="Risk Category", y="Observations", color="Risk Category",
            color_discrete_map=RISK_COLORS, text="Observations", title="Risk Category Distribution", height=380,
        )
        fig_rc.update_layout(showlegend=False)
        st.plotly_chart(fig_rc, use_container_width=True)

    with r2:
        fig_ret = px.histogram(
            x=filtered_df["Daily_Return"] * 100, nbins=40,
            title="Daily Return Distribution (%)", labels={"x": "Daily Return (%)", "y": "Count"},
            color_discrete_sequence=["#2ca02c"], height=380,
        )
        fig_ret.add_vline(x=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_ret, use_container_width=True)

    r3, r4 = st.columns(2)
    with r3:
        stock_rr = filtered_df.groupby(["Ticker", "Sector"]).agg(
            Mean_Return=("Daily_Return", lambda s: s.mean() * 100),
            Mean_Volatility=("Rolling_Volatility_10", "mean"),
            Market_Cap=("Market Cap", "mean"),
        ).reset_index()
        fig_rr = px.scatter(
            stock_rr, x="Mean_Volatility", y="Mean_Return", color="Sector", size="Market_Cap",
            hover_name="Ticker", title="Risk vs. Return Scatter Plot",
            labels={"Mean_Volatility": "Mean Annualized Volatility (Risk)", "Mean_Return": "Mean Daily Return (%)"},
            height=420,
        )
        fig_rr.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_rr, use_container_width=True)

    with r4:
        corr_cols = ["Close Price", "Volume Traded", "Daily_Return", "SMA_10", "Rolling_Volatility_10", "Momentum_5", "Market Cap", "PE Ratio"]
        fig_corr = px.imshow(
            filtered_df[corr_cols].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, title="Correlation Heatmap of Financial Indicators", height=420,
        )
        st.plotly_chart(fig_corr, use_container_width=True)


# =============================================================================
# TAB 3: Classification Models & Performance Across Market Conditions
# =============================================================================
with tab_cls:
    st.info(
        f"**Chronological Split:** Training on past data before `{artifacts['split_date'].date()}` "
        f"({len(artifacts['train_df']):,} rows) and testing on recent data ({len(artifacts['test_df']):,} rows)."
    )

    cls_df = artifacts["cls_results_df"]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Classification Metrics")
        st.dataframe(
            cls_df.style.format({
                "Accuracy (%)": "{:.2f}%",
                "Macro Precision (%)": "{:.2f}%",
                "Macro Recall (%)": "{:.2f}%",
                "Macro F1 (%)": "{:.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )
        chosen_cls = st.selectbox("Select Classifier to Inspect", options=cls_df["Model"].tolist(), index=0)
        preds_cls = artifacts["cls_preds"][chosen_cls]

        # Evaluate across Low, Medium, High market volatility conditions (§26.5 step 7)
        cond_rows = []
        test_labels = artifacts["test_df"]["Target_Risk_Label"].values
        for regime in RISK_ORDER:
            mask = test_labels == regime
            cond_rows.append({
                "Market Volatility Condition": regime,
                "Test Samples": int(mask.sum()),
                "Accuracy (%)": accuracy_score(artifacts["y_test_cls"][mask], preds_cls[mask]) * 100,
            })
        st.subheader(f"Performance Across Market Conditions ({chosen_cls})")
        st.dataframe(pd.DataFrame(cond_rows).style.format({"Accuracy (%)": "{:.2f}%"}), use_container_width=True, hide_index=True)

    with c2:
        cm = confusion_matrix(artifacts["y_test_cls"], preds_cls)
        fig_cm = px.imshow(
            cm, text_auto=True, x=RISK_ORDER, y=RISK_ORDER, color_continuous_scale="Blues",
            title=f"Confusion Matrix — {chosen_cls}", labels=dict(x="Predicted Risk", y="Actual Risk"), height=400,
        )
        st.plotly_chart(fig_cm, use_container_width=True)


# =============================================================================
# TAB 4: Volatility Forecasting & Interactive Predictor
# =============================================================================
with tab_reg:
    reg_df = artifacts["reg_results_df"]
    chosen_reg = st.selectbox("Select Regression Model", options=reg_df["Model"].tolist(), index=0)
    reg_model = artifacts["regressors"][chosen_reg]
    reg_preds = artifacts["reg_preds"][chosen_reg]
    y_test_reg = artifacts["y_test_reg"]

    r_left, r_right = st.columns([1, 1.3])
    with r_left:
        st.subheader("Regression Metrics (MAE & RMSE)")
        st.dataframe(reg_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}"}), use_container_width=True, hide_index=True)

    with r_right:
        scatter_df = pd.DataFrame({
            "Actual Volatility": y_test_reg,
            "Predicted Volatility": reg_preds,
            "Ticker": artifacts["test_df"]["Ticker"].values,
        })
        fig_sc = px.scatter(
            scatter_df, x="Actual Volatility", y="Predicted Volatility", hover_name="Ticker",
            opacity=0.6, title=f"Predicted vs. Actual Volatility ({chosen_reg})", height=380,
        )
        lims = [float(min(y_test_reg.min(), reg_preds.min())), float(max(y_test_reg.max(), reg_preds.max()))]
        fig_sc.add_trace(go.Scatter(x=lims, y=lims, mode="lines", name="Ideal (y = x)", line=dict(color="red", dash="dash")))
        st.plotly_chart(fig_sc, use_container_width=True)

    st.divider()
    st.subheader(f"Interactive What-If Risk Predictor ({selected_ticker})")
    base_row = df[df["Ticker"] == selected_ticker].sort_values("Date").iloc[-1].copy()
    s1, s2, s3 = st.columns(3)
    sim_ret = s1.slider("Daily Return (%)", -15.0, 15.0, float(round(base_row["Daily_Return"] * 100, 2)), 0.1)
    sim_vol = s2.slider("Current 10-Day Volatility", 0.05, 2.0, float(round(base_row["Rolling_Volatility_10"], 3)), 0.01)
    sim_pe = s3.number_input("P/E Ratio", min_value=0.0, value=float(round(base_row["PE Ratio"], 2)), step=0.5)

    sim_row = base_row.copy()
    sim_row["Daily_Return"] = sim_ret / 100.0
    sim_row["Rolling_Volatility_10"] = sim_vol
    sim_row["PE Ratio"] = sim_pe

    X_sim = build_feature_row(sim_row, artifacts["feature_cols"], artifacts["scaler"])
    pred_risk_id = int(artifacts["classifiers"][best_cls["Model"]].predict(X_sim)[0])
    pred_vol = float(reg_model.predict(X_sim)[0])

    p1, p2 = st.columns(2)
    p1.metric("Predicted Next-Day Risk Category", RISK_ORDER[pred_risk_id])
    p2.metric("Predicted Next-Day Volatility", f"{pred_vol:.4f}")


# =============================================================================
# TAB 5: Advanced Extension — Portfolio Optimization (MPT & VaR)
# =============================================================================
with tab_port:
    st.subheader("Portfolio Risk Optimization (Modern Portfolio Theory & Value at Risk)")
    default_port = filtered_df.groupby("Ticker")["Market Cap"].mean().nlargest(5).index.tolist()
    port_tickers = st.multiselect("Select Portfolio Stocks (at least 2)", options=available_tickers, default=default_port)
    investment = st.number_input("Portfolio Investment Amount ($)", min_value=1000, value=10000, step=1000)

    if len(port_tickers) < 2:
        st.warning("Please select at least 2 stocks to optimize a portfolio.")
    else:
        returns_matrix = df[df["Ticker"].isin(port_tickers)].pivot(index="Date", columns="Ticker", values="Daily_Return").dropna()
        mean_annual = returns_matrix.mean() * 252
        cov_annual = returns_matrix.cov() * 252

        # Monte Carlo simulation of 3,000 portfolios
        np.random.seed(42)
        n_sims = 3000
        sim_vol = np.zeros(n_sims)
        sim_ret = np.zeros(n_sims)
        sim_sharpe = np.zeros(n_sims)
        all_weights = []

        for i in range(n_sims):
            w = np.random.random(len(port_tickers))
            w /= np.sum(w)
            all_weights.append(w)
            r = float(np.sum(w * mean_annual))
            v = float(np.sqrt(np.dot(w.T, np.dot(cov_annual, w))))
            sim_ret[i] = r
            sim_vol[i] = v
            sim_sharpe[i] = r / v if v > 0 else 0.0

        max_sharpe_idx = int(np.argmax(sim_sharpe))
        min_vol_idx = int(np.argmin(sim_vol))
        opt_weights = all_weights[max_sharpe_idx]

        # Historical Value at Risk (VaR) for optimal portfolio
        port_daily_ret = returns_matrix.values @ opt_weights
        var_95_pct = float(-np.percentile(port_daily_ret, 5) * 100)
        var_99_pct = float(-np.percentile(port_daily_ret, 1) * 100)

        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Optimal Annual Return", f"{sim_ret[max_sharpe_idx]*100:.2f}%")
        v2.metric("Optimal Volatility (Risk)", f"{sim_vol[max_sharpe_idx]*100:.2f}%")
        v3.metric("1-Day 95% VaR", f"{var_95_pct:.2f}%", f"-${investment * var_95_pct / 100:,.2f}")
        v4.metric("1-Day 99% VaR", f"{var_99_pct:.2f}%", f"-${investment * var_99_pct / 100:,.2f}")

        col_ef, col_wt = st.columns([1.4, 1])
        with col_ef:
            ef_df = pd.DataFrame({
                "Volatility (%)": sim_vol * 100,
                "Expected Return (%)": sim_ret * 100,
                "Sharpe Ratio": sim_sharpe,
            })
            fig_ef = px.scatter(
                ef_df, x="Volatility (%)", y="Expected Return (%)", color="Sharpe Ratio",
                color_continuous_scale="Viridis", title="Modern Portfolio Theory: Efficient Frontier", height=400,
            )
            fig_ef.add_trace(go.Scatter(
                x=[sim_vol[max_sharpe_idx] * 100], y=[sim_ret[max_sharpe_idx] * 100],
                mode="markers", name="Max Sharpe Portfolio", marker=dict(color="red", size=14, symbol="star"),
            ))
            fig_ef.add_trace(go.Scatter(
                x=[sim_vol[min_vol_idx] * 100], y=[sim_ret[min_vol_idx] * 100],
                mode="markers", name="Min Volatility Portfolio", marker=dict(color="blue", size=12, symbol="diamond"),
            ))
            st.plotly_chart(fig_ef, use_container_width=True)

        with col_wt:
            weights_df = pd.DataFrame({
                "Stock": returns_matrix.columns,
                "Optimal Weight (%)": np.round(opt_weights * 100, 2),
                "Allocation ($)": np.round(opt_weights * investment, 2),
            }).sort_values("Optimal Weight (%)", ascending=False)
            fig_wt = px.pie(weights_df, names="Stock", values="Optimal Weight (%)", title="Optimal Portfolio Weights (Max Sharpe)", height=280)
            st.plotly_chart(fig_wt, use_container_width=True)
            st.dataframe(weights_df, use_container_width=True, hide_index=True)
