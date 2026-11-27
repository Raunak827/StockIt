"""Interactive Streamlit dashboard for Stock Market Risk Classification & Volatility Forecasting."""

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
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


# =============================================================================
# Page Configuration & Styling
# =============================================================================
st.set_page_config(
    page_title="Stock Market Risk & Volatility Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_ORDER = ["Low Risk", "Medium Risk", "High Risk"]
RISK_COLORS = {
    "Low Risk": "#2ca02c",
    "Medium Risk": "#ff7f0e",
    "High Risk": "#d62728",
}
FEATURE_NUM_COLS = [
    "Open Price",
    "Close Price",
    "High Price",
    "Low Price",
    "Volume Traded",
    "Market Cap",
    "PE Ratio",
    "Dividend Yield",
    "EPS",
    "52 Week High",
    "52 Week Low",
    "Daily_Return",
    "SMA_10",
    "Rolling_Volatility_10",
]

BASE_DIR = Path(__file__).resolve().parent
FEATURED_DATA_PATH = BASE_DIR / "data" / "processed" / "featured_stock_data.csv"
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "stock_data_july_2025.csv"


# =============================================================================
# Data Loading & Feature Preparation
# =============================================================================
@st.cache_data(show_spinner=False)
def load_featured_data() -> pd.DataFrame:
    """Load engineered stock dataset, computing features from raw CSV if needed."""
    if FEATURED_DATA_PATH.exists():
        df = pd.read_csv(FEATURED_DATA_PATH)
    elif RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(by=["Ticker", "Date"]).reset_index(drop=True)
        df["Daily_Return"] = df.groupby("Ticker")["Close Price"].pct_change()
        df["SMA_10"] = df.groupby("Ticker")["Close Price"].transform(
            lambda x: x.rolling(window=10).mean()
        )
        df["Rolling_Volatility_10"] = df.groupby("Ticker")["Daily_Return"].transform(
            lambda x: x.rolling(window=10).std() * np.sqrt(252)
        )
        df = df.dropna().reset_index(drop=True)
    else:
        raise FileNotFoundError(
            f"Could not find dataset at {FEATURED_DATA_PATH} or {RAW_DATA_PATH}."
        )

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by=["Ticker", "Date"]).reset_index(drop=True)

    low_q = df["Rolling_Volatility_10"].quantile(0.33)
    high_q = df["Rolling_Volatility_10"].quantile(0.67)
    df["Risk_Category"] = np.where(
        df["Rolling_Volatility_10"] <= low_q,
        "Low Risk",
        np.where(df["Rolling_Volatility_10"] <= high_q, "Medium Risk", "High Risk"),
    )
    return df


# =============================================================================
# Leak-Free Chronological Split & Model Training
# =============================================================================
@st.cache_resource(show_spinner="Training classification and regression models...")
def train_chronological_models(train_ratio: float = 0.70) -> dict:
    """Split chronologically and train classification & regression models without leakage."""
    df_ts = load_featured_data().copy()
    df_ts["Target_Volatility"] = df_ts.groupby("Ticker")["Rolling_Volatility_10"].shift(-1)
    df_ts = df_ts.dropna(subset=["Target_Volatility"]).reset_index(drop=True)

    unique_dates = np.sort(df_ts["Date"].unique())
    split_idx = min(max(int(len(unique_dates) * train_ratio), 1), len(unique_dates) - 1)
    split_date = pd.Timestamp(unique_dates[split_idx])

    train_df = df_ts[df_ts["Date"] < split_date].copy()
    test_df = df_ts[df_ts["Date"] >= split_date].copy()

    # Quantile thresholds strictly from training set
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

    train_enc = pd.get_dummies(train_df, columns=["Sector"], drop_first=True)
    test_enc = pd.get_dummies(test_df, columns=["Sector"], drop_first=True)
    sector_cols = [c for c in train_enc.columns if c.startswith("Sector_")]
    test_enc = test_enc.reindex(columns=train_enc.columns, fill_value=0)

    feature_cols = FEATURE_NUM_COLS + sector_cols
    scaler = StandardScaler()
    X_train = train_enc[feature_cols].copy()
    X_test = test_enc[feature_cols].copy()
    X_train[FEATURE_NUM_COLS] = scaler.fit_transform(X_train[FEATURE_NUM_COLS])
    X_test[FEATURE_NUM_COLS] = scaler.transform(X_test[FEATURE_NUM_COLS])

    y_train_cls, y_test_cls = train_df["Target_Risk"].values, test_df["Target_Risk"].values
    y_train_reg, y_test_reg = (
        train_df["Target_Volatility"].values,
        test_df["Target_Volatility"].values,
    )

    if HAS_XGBOOST:
        xgb_cls = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="mlogloss",
        )
        xgb_cls_name = "XGBoost"
        xgb_reg = XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        xgb_reg_name = "XGBoost Regressor"
    else:
        xgb_cls = GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
        )
        xgb_cls_name = "XGBoost (GB Fallback)"
        xgb_reg = GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
        )
        xgb_reg_name = "XGBoost Regressor (GB Fallback)"

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        ),
        xgb_cls_name: xgb_cls,
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    }

    cls_metrics, cls_preds = [], {}
    for name, model in classifiers.items():
        model.fit(X_train, y_train_cls)
        preds = model.predict(X_test)
        cls_preds[name] = preds
        cls_metrics.append(
            {
                "Model": name,
                "Accuracy (%)": accuracy_score(y_test_cls, preds) * 100,
                "Macro Precision (%)": precision_score(
                    y_test_cls, preds, average="macro", zero_division=0
                )
                * 100,
                "Macro Recall (%)": recall_score(
                    y_test_cls, preds, average="macro", zero_division=0
                )
                * 100,
                "Macro F1 (%)": f1_score(
                    y_test_cls, preds, average="macro", zero_division=0
                )
                * 100,
            }
        )

    cls_results_df = (
        pd.DataFrame(cls_metrics)
        .sort_values(by="Macro F1 (%)", ascending=False)
        .reset_index(drop=True)
    )

    regressors = {
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        ),
        xgb_reg_name: xgb_reg,
    }

    reg_metrics, reg_preds = [], {}
    for name, model in regressors.items():
        model.fit(X_train, y_train_reg)
        preds = model.predict(X_test)
        reg_preds[name] = preds
        reg_metrics.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test_reg, preds),
                "RMSE": float(np.sqrt(mean_squared_error(y_test_reg, preds))),
            }
        )

    reg_results_df = (
        pd.DataFrame(reg_metrics).sort_values(by="RMSE").reset_index(drop=True)
    )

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
    """Encode and scale a single raw observation to match training features."""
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
# Dashboard Layout & Sidebar Filters
# =============================================================================
df = load_featured_data()

st.sidebar.title("Dashboard Controls")
all_sectors = sorted(df["Sector"].unique())
selected_sectors = st.sidebar.multiselect(
    "Filter Sectors", options=all_sectors, default=all_sectors
)
if not selected_sectors:
    selected_sectors = all_sectors

sector_df = df[df["Sector"].isin(selected_sectors)].copy()

min_date, max_date = sector_df["Date"].min().date(), sector_df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Date Window", value=(min_date, max_date), min_value=min_date, max_value=max_date
)
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_date, end_date = pd.Timestamp(min_date), pd.Timestamp(max_date)

filtered_df = sector_df[
    (sector_df["Date"] >= start_date) & (sector_df["Date"] <= end_date)
].copy()

available_tickers = sorted(filtered_df["Ticker"].unique())
default_ticker_idx = available_tickers.index("AAPL") if "AAPL" in available_tickers else 0
selected_ticker = st.sidebar.selectbox(
    "Spotlight Stock", options=available_tickers, index=default_ticker_idx
)

train_ratio = st.sidebar.slider(
    "Chronological Train Split (%)", min_value=60, max_value=85, value=70, step=5
) / 100.0

artifacts = train_chronological_models(train_ratio=train_ratio)

# Header & Top KPI Row
st.title("📈 Stock Market Risk & Volatility Dashboard")
st.caption(
    "Interactive explorer for stock price trends, rolling volatility indicators, "
    "chronological risk classification, and next-day volatility forecasting. "
    "For educational and research purposes only."
)

best_cls = artifacts["cls_results_df"].iloc[0]
best_reg = artifacts["reg_results_df"].iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Stocks Tracked", f"{filtered_df['Ticker'].nunique()}")
k2.metric("Observations", f"{len(filtered_df):,}")
k3.metric("Median Volatility", f"{filtered_df['Rolling_Volatility_10'].median():.3f}")
k4.metric(
    f"Best Classifier ({best_cls['Model']})",
    f"{best_cls['Accuracy (%)']:.1f}% Acc",
    f"Macro F1: {best_cls['Macro F1 (%)']:.1f}%",
)
k5.metric(
    f"Best Regressor ({best_reg['Model'].replace(' Regressor', '')})",
    f"RMSE {best_reg['RMSE']:.4f}",
    f"MAE {best_reg['MAE']:.4f}",
)

tab_trends, tab_risk, tab_cls, tab_reg = st.tabs(
    [
        "📊 Stock Trends",
        "⚡ Risk Indicators & EDA",
        "🎯 Risk Classification Models",
        "🔮 Volatility Forecasting & Predictor",
    ]
)

# =============================================================================
# TAB 1: Stock Trends
# =============================================================================
with tab_trends:
    st.subheader(f"Stock Deep Dive: {selected_ticker}")
    stock_df = filtered_df[filtered_df["Ticker"] == selected_ticker].sort_values("Date")
    latest = stock_df.iloc[-1]

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Latest Close", f"${latest['Close Price']:,.2f}", f"{latest['Daily_Return']*100:+.2f}%")
    m2.metric("10-Day SMA", f"${latest['SMA_10']:,.2f}")
    m3.metric("Rolling Volatility", f"{latest['Rolling_Volatility_10']:.4f}")
    m4.metric("Risk Tier", latest["Risk_Category"])
    m5.metric("P/E Ratio", f"{latest['PE Ratio']:.2f}")
    m6.metric("Market Cap", f"${latest['Market Cap']/1e9:,.1f}B")

    c1, c2 = st.columns(2)
    with c1:
        fig_price = go.Figure()
        fig_price.add_trace(
            go.Scatter(
                x=stock_df["Date"],
                y=stock_df["Close Price"],
                mode="lines+markers",
                name="Close Price",
                line=dict(color="#1f77b4", width=2.5),
            )
        )
        fig_price.add_trace(
            go.Scatter(
                x=stock_df["Date"],
                y=stock_df["SMA_10"],
                mode="lines",
                name="10-Day SMA",
                line=dict(color="#ff7f0e", width=2, dash="dash"),
            )
        )
        fig_price.update_layout(
            title=f"{selected_ticker}: Close Price vs. 10-Day SMA",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            hovermode="x unified",
            height=400,
        )
        st.plotly_chart(fig_price, use_container_width=True)

    with c2:
        fig_vol = go.Figure()
        fig_vol.add_trace(
            go.Scatter(
                x=stock_df["Date"],
                y=stock_df["Rolling_Volatility_10"],
                mode="lines+markers",
                fill="tozeroy",
                name="10-Day Volatility",
                line=dict(color="#d62728", width=2.5),
            )
        )
        fig_vol.add_hline(
            y=artifacts["low_thresh"],
            line_dash="dot",
            line_color="#2ca02c",
            annotation_text=f"Low/Med Cutoff ({artifacts['low_thresh']:.2f})",
        )
        fig_vol.add_hline(
            y=artifacts["high_thresh"],
            line_dash="dot",
            line_color="#d62728",
            annotation_text=f"Med/High Cutoff ({artifacts['high_thresh']:.2f})",
        )
        fig_vol.update_layout(
            title=f"{selected_ticker}: Annualized 10-Day Rolling Volatility",
            xaxis_title="Date",
            yaxis_title="Annualized Volatility",
            hovermode="x unified",
            height=400,
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    st.subheader("Multi-Stock Normalized Performance Comparison (%)")
    top_default = (
        filtered_df.groupby("Ticker")["Market Cap"].mean().nlargest(5).index.tolist()
    )
    if selected_ticker not in top_default:
        top_default = [selected_ticker] + top_default[:4]
    compare_tickers = st.multiselect(
        "Select Stocks to Compare",
        options=available_tickers,
        default=top_default,
    )
    if compare_tickers:
        cmp_frames = []
        for t in compare_tickers:
            sub = filtered_df[filtered_df["Ticker"] == t].sort_values("Date").copy()
            if not sub.empty:
                sub["Cumulative Return (%)"] = (
                    sub["Close Price"] / sub["Close Price"].iloc[0] - 1.0
                ) * 100.0
                cmp_frames.append(sub)
        cmp_df = pd.concat(cmp_frames, ignore_index=True)
        fig_cmp = px.line(
            cmp_df,
            x="Date",
            y="Cumulative Return (%)",
            color="Ticker",
            title="Cumulative Price Change (%) From Window Start",
            height=420,
        )
        fig_cmp.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_cmp, use_container_width=True)


# =============================================================================
# TAB 2: Risk Indicators & Market EDA
# =============================================================================
with tab_risk:
    r1, r2 = st.columns(2)
    with r1:
        risk_counts = (
            filtered_df["Risk_Category"]
            .value_counts()
            .reindex(RISK_ORDER, fill_value=0)
            .reset_index()
        )
        risk_counts.columns = ["Risk Category", "Trading Days"]
        fig_rc = px.bar(
            risk_counts,
            x="Risk Category",
            y="Trading Days",
            color="Risk Category",
            color_discrete_map=RISK_COLORS,
            text="Trading Days",
            title="Distribution of Risk Categories",
            height=400,
        )
        fig_rc.update_layout(showlegend=False)
        st.plotly_chart(fig_rc, use_container_width=True)

    with r2:
        sector_order = (
            filtered_df.groupby("Sector")["Rolling_Volatility_10"]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )
        fig_box = px.box(
            filtered_df,
            x="Sector",
            y="Rolling_Volatility_10",
            color="Sector",
            category_orders={"Sector": sector_order},
            title="Annualized Rolling Volatility Across Market Sectors",
            labels={"Rolling_Volatility_10": "Annualized Volatility"},
            height=400,
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    r3, r4 = st.columns(2)
    with r3:
        ret_series = filtered_df["Daily_Return"] * 100
        fig_ret = px.histogram(
            x=ret_series,
            nbins=45,
            marginal="box",
            title="Daily Return Distribution (%)",
            labels={"x": "Daily Return (%)", "y": "Trading Days"},
            color_discrete_sequence=["#2ca02c"],
            height=420,
        )
        fig_ret.add_vline(x=0, line_dash="dash", line_color="black")
        fig_ret.add_vline(
            x=float(ret_series.mean()),
            line_dash="dot",
            line_color="#d62728",
            annotation_text=f"Mean: {ret_series.mean():.3f}%",
        )
        st.plotly_chart(fig_ret, use_container_width=True)

    with r4:
        stock_rr = (
            filtered_df.groupby(["Ticker", "Sector"])
            .agg(
                Mean_Return=("Daily_Return", lambda s: s.mean() * 100),
                Mean_Volatility=("Rolling_Volatility_10", "mean"),
                Market_Cap=("Market Cap", "mean"),
                PE_Ratio=("PE Ratio", "mean"),
            )
            .reset_index()
        )
        fig_rr = px.scatter(
            stock_rr,
            x="Mean_Volatility",
            y="Mean_Return",
            color="Sector",
            size="Market_Cap",
            hover_name="Ticker",
            hover_data={"PE_Ratio": ":.2f", "Market_Cap": ":,.0f"},
            title="Risk-Return Scatter Plot (Per-Stock Mean Return vs. Volatility)",
            labels={
                "Mean_Volatility": "Mean Annualized Volatility (Risk)",
                "Mean_Return": "Mean Daily Return (%)",
            },
            height=420,
        )
        fig_rr.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_rr, use_container_width=True)

    corr_cols = [
        "Open Price",
        "Close Price",
        "Volume Traded",
        "Market Cap",
        "PE Ratio",
        "Daily_Return",
        "SMA_10",
        "Rolling_Volatility_10",
    ]
    corr = filtered_df[corr_cols].corr().round(2)
    fig_corr = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap",
        height=520,
    )
    st.plotly_chart(fig_corr, use_container_width=True)


# =============================================================================
# TAB 3: Risk Classification Models
# =============================================================================
with tab_cls:
    train_df = artifacts["train_df"]
    test_df = artifacts["test_df"]
    st.info(
        f"**Chronological Split (Zero Future Leakage):** Cutoff `{artifacts['split_date'].date()}` — "
        f"Training on **{len(train_df):,}** past rows (`{train_df['Date'].min().date()}` to "
        f"`{train_df['Date'].max().date()}`), testing on **{len(test_df):,}** recent rows "
        f"(`{test_df['Date'].min().date()}` to `{test_df['Date'].max().date()}`)."
    )

    cls_df = artifacts["cls_results_df"]
    c_left, c_right = st.columns([1.15, 1])
    with c_left:
        st.subheader("Model Metrics (Accuracy, Macro Precision, Macro Recall, Macro F1)")
        st.dataframe(
            cls_df.style.format(
                {
                    "Accuracy (%)": "{:.2f}%",
                    "Macro Precision (%)": "{:.2f}%",
                    "Macro Recall (%)": "{:.2f}%",
                    "Macro F1 (%)": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        melted_cls = cls_df.melt(
            id_vars="Model", var_name="Metric", value_name="Score (%)"
        )
        fig_cls = px.bar(
            melted_cls,
            x="Model",
            y="Score (%)",
            color="Metric",
            barmode="group",
            text_auto=".1f",
            title="Classification Performance Comparison",
            height=400,
        )
        fig_cls.update_layout(yaxis_range=[0, 110])
        st.plotly_chart(fig_cls, use_container_width=True)

    with c_right:
        chosen_cls = st.selectbox(
            "Inspect Confusion Matrix & Class Report",
            options=cls_df["Model"].tolist(),
            index=0,
        )
        preds_cls = artifacts["cls_preds"][chosen_cls]
        cm = confusion_matrix(artifacts["y_test_cls"], preds_cls)
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=RISK_ORDER,
            y=RISK_ORDER,
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {chosen_cls}",
            labels=dict(x="Predicted Risk", y="Actual Risk"),
            height=360,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        report_dict = classification_report(
            artifacts["y_test_cls"],
            preds_cls,
            target_names=RISK_ORDER,
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report_dict).T.loc[
            RISK_ORDER, ["precision", "recall", "f1-score", "support"]
        ]
        st.dataframe(
            report_df.style.format(
                {"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}
            ),
            use_container_width=True,
        )


# =============================================================================
# TAB 4: Volatility Forecasting & Interactive Predictor
# =============================================================================
with tab_reg:
    reg_df = artifacts["reg_results_df"]
    chosen_reg = st.selectbox(
        "Select Regression Model", options=reg_df["Model"].tolist(), index=0
    )
    reg_model = artifacts["regressors"][chosen_reg]
    reg_preds = artifacts["reg_preds"][chosen_reg]
    y_test_reg = artifacts["y_test_reg"]

    r_top1, r_top2 = st.columns([1, 1.2])
    with r_top1:
        st.subheader("Regression Metrics (MAE & RMSE)")
        st.dataframe(
            reg_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )
        melted_reg = reg_df.melt(
            id_vars="Model", var_name="Metric", value_name="Error"
        )
        fig_reg_err = px.bar(
            melted_reg,
            x="Model",
            y="Error",
            color="Metric",
            barmode="group",
            text_auto=".4f",
            title="Volatility Forecasting Error (Lower is Better)",
            height=340,
        )
        st.plotly_chart(fig_reg_err, use_container_width=True)

    with r_top2:
        scatter_df = pd.DataFrame(
            {
                "Actual Volatility": y_test_reg,
                "Predicted Volatility": reg_preds,
                "Ticker": artifacts["test_df"]["Ticker"].values,
                "Sector": artifacts["test_df"]["Sector"].values,
            }
        )
        fig_sc = px.scatter(
            scatter_df,
            x="Actual Volatility",
            y="Predicted Volatility",
            color="Sector",
            hover_name="Ticker",
            opacity=0.6,
            title=f"{chosen_reg}: Actual vs. Predicted Next-Day Volatility",
            height=420,
        )
        lims = [
            float(min(y_test_reg.min(), reg_preds.min())),
            float(max(y_test_reg.max(), reg_preds.max())),
        ]
        fig_sc.add_trace(
            go.Scatter(
                x=lims,
                y=lims,
                mode="lines",
                name="Ideal (y = x)",
                line=dict(color="red", dash="dash", width=2),
            )
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        test_tickers = sorted(artifacts["test_df"]["Ticker"].unique())
        fc_default = test_tickers.index(selected_ticker) if selected_ticker in test_tickers else 0
        forecast_ticker = st.selectbox(
            "Inspect Test-Period Forecast for Stock", options=test_tickers, index=fc_default
        )
        mask = (artifacts["test_df"]["Ticker"] == forecast_ticker).values
        fc_df = pd.DataFrame(
            {
                "Date": artifacts["test_df"].loc[mask, "Date"],
                "Actual Volatility": y_test_reg[mask],
                "Predicted Volatility": reg_preds[mask],
            }
        )
        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=fc_df["Date"],
                y=fc_df["Actual Volatility"],
                mode="lines+markers",
                name="Actual Volatility",
                line=dict(color="#1f77b4", width=2.5),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=fc_df["Date"],
                y=fc_df["Predicted Volatility"],
                mode="lines+markers",
                name="Predicted Volatility",
                line=dict(color="#ff7f0e", width=2.5, dash="dash"),
            )
        )
        fig_fc.update_layout(
            title=f"{forecast_ticker}: Actual vs. Forecasted Volatility (Test Window)",
            xaxis_title="Date",
            yaxis_title="Annualized Volatility",
            hovermode="x unified",
            height=380,
        )
        st.plotly_chart(fig_fc, use_container_width=True)

    with f_col2:
        importances = (
            pd.Series(reg_model.feature_importances_, index=artifacts["feature_cols"])
            .nlargest(10)
            .sort_values(ascending=True)
            .reset_index()
        )
        importances.columns = ["Feature", "Importance"]
        fig_imp = px.bar(
            importances,
            x="Importance",
            y="Feature",
            orientation="h",
            title=f"Top 10 Features Driving Volatility ({chosen_reg})",
            color="Importance",
            color_continuous_scale="Viridis",
            height=420,
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()
    st.subheader("Interactive What-If Risk & Volatility Simulator")
    st.caption(
        f"Starts from the latest observation of **{selected_ticker}** — adjust key indicators "
        "to preview how the trained models react."
    )
    base_row = df[df["Ticker"] == selected_ticker].sort_values("Date").iloc[-1].copy()
    s1, s2, s3, s4 = st.columns(4)
    sim_close = s1.number_input(
        "Close Price ($)",
        min_value=1.0,
        value=float(round(base_row["Close Price"], 2)),
        step=1.0,
    )
    sim_ret = s2.slider(
        "Daily Return (%)",
        min_value=-15.0,
        max_value=15.0,
        value=float(round(base_row["Daily_Return"] * 100, 2)),
        step=0.1,
    )
    sim_vol = s3.slider(
        "Current 10-Day Volatility",
        min_value=0.05,
        max_value=2.0,
        value=float(round(base_row["Rolling_Volatility_10"], 3)),
        step=0.01,
    )
    sim_pe = s4.number_input(
        "P/E Ratio",
        min_value=0.0,
        value=float(round(base_row["PE Ratio"], 2)),
        step=0.5,
    )

    sim_row = base_row.copy()
    sim_row["Close Price"] = sim_close
    sim_row["Daily_Return"] = sim_ret / 100.0
    sim_row["Rolling_Volatility_10"] = sim_vol
    sim_row["PE Ratio"] = sim_pe

    X_sim = build_feature_row(sim_row, artifacts["feature_cols"], artifacts["scaler"])
    sim_cls_model = artifacts["classifiers"][best_cls["Model"]]
    pred_risk_id = int(sim_cls_model.predict(X_sim)[0])
    pred_risk_label = RISK_ORDER[pred_risk_id]
    pred_vol = float(reg_model.predict(X_sim)[0])

    p1, p2, p3 = st.columns([1, 1, 1.5])
    p1.metric("Predicted Next-Day Risk", pred_risk_label)
    p2.metric("Predicted Next-Day Volatility", f"{pred_vol:.4f}")
    if hasattr(sim_cls_model, "predict_proba"):
        probs = sim_cls_model.predict_proba(X_sim)[0] * 100
        prob_df = pd.DataFrame({"Risk Category": RISK_ORDER, "Probability (%)": probs})
        fig_prob = px.bar(
            prob_df,
            x="Risk Category",
            y="Probability (%)",
            color="Risk Category",
            color_discrete_map=RISK_COLORS,
            text_auto=".1f",
            title=f"Class Probabilities ({best_cls['Model']})",
            height=260,
        )
        fig_prob.update_layout(showlegend=False, yaxis_range=[0, 105])
        p3.plotly_chart(fig_prob, use_container_width=True)
