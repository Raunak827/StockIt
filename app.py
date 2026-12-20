"""
StockIt — Stock Risk & Portfolio Terminal
===============================================
A trading-terminal style Streamlit app built on the original risk-classification
project. Market-style visuals (candlesticks, market carpet, sector heatmaps,
breadth and momentum charts) sit alongside the original ML workflow:

- Next-day risk classification (Logistic Regression, Random Forest, XGBoost, SVM)
- Next-day volatility forecasting (persistence, Random Forest and XGBoost)
- Performance across market volatility regimes
- Portfolio optimization (Modern Portfolio Theory & Value at Risk)

Educational use only — not investment advice.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sklearn.metrics import accuracy_score, confusion_matrix

from market import CARPET_SCALE, build_market_carpet, fmt_cap, fmt_volume
from portfolio import render_portfolio
from stock_data import compute_rsi, load_stock_data
from models import PERSISTENCE, build_feature_row, train_models

# =============================================================================
# 1. Page Setup & Project Constants
# =============================================================================
st.set_page_config(
    page_title="StockIt — Risk Terminal",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_ORDER = ["Low Risk", "Medium Risk", "High Risk"]
RISK_COLORS = {
    "Low Risk": "#2ca02c",
    "Medium Risk": "#f5a524",
    "High Risk": "#ef4444",
}
UP_COLOR = "#26a269"
DOWN_COLOR = "#ef4444"

# =============================================================================
# 2. Theme & Shared Chart Helpers
# =============================================================================
# Sidebar toggle is placed before the CSS/theme variables are resolved.
with st.sidebar:
    st.header("Terminal Settings")
    dark_mode = st.toggle("Dark trading theme", value=True)

CHART_TEMPLATE = "plotly_dark" if dark_mode else "plotly_white"
TEXT_COLOR = "#e6edf3" if dark_mode else "#1f2937"
GRID_COLOR = "#252c35" if dark_mode else "#e5e7eb"
SURFACE_COLOR = "#161b22" if dark_mode else "#ffffff"
HOVER_BG = "#0d1117" if dark_mode else "#ffffff"
BORDER_COLOR = "#30363d" if dark_mode else "#d1d5db"

st.markdown(
    f"""
    <style>
    :root {{
        --bg: {'#0b0f14' if dark_mode else '#f5f7fa'};
        --panel: {SURFACE_COLOR};
        --text: {TEXT_COLOR};
        --muted: {'#8b949e' if dark_mode else '#4b5563'};
        --border: {BORDER_COLOR};
        --up: {UP_COLOR};
        --down: {DOWN_COLOR};
    }}
    .stApp {{ background: var(--bg); color: var(--text); }}
    [data-testid="stSidebar"] {{ background: var(--panel); border-right: 1px solid var(--border); }}
    [data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ padding-top: 1.2rem; max-width: 96%; }}
    h1, h2, h3, h4 {{ letter-spacing: -0.02em; }}

    .masthead {{
        display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
        padding: 0.7rem 1.1rem; margin-bottom: 0.7rem;
        background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    }}
    .brand {{ font-size: 1.5rem; font-weight: 800; letter-spacing: 0.08em; }}
    .brand .accent {{ color: var(--up); }}
    .tag {{
        font-size: 0.65rem; font-weight: 700; letter-spacing: 0.18em; color: var(--muted);
        border: 1px solid var(--border); border-radius: 4px; padding: 0.2rem 0.45rem; margin-left: 0.6rem;
    }}
    .session {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; color: var(--muted); }}
    .dot {{
        display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        background: var(--up); margin-right: 0.5rem; box-shadow: 0 0 8px var(--up);
    }}

    .tape {{
        overflow: hidden; white-space: nowrap; background: var(--panel);
        border: 1px solid var(--border); border-radius: 8px; padding: 0.45rem 0; margin-bottom: 1rem;
    }}
    .tape-track {{ display: inline-flex; gap: 2rem; width: max-content; animation: ticker 70s linear infinite; }}
    .tape:hover .tape-track {{ animation-play-state: paused; }}
    @keyframes ticker {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
    .quote {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; }}
    .quote .sym {{ font-weight: 700; color: var(--text); }}
    .quote .up {{ color: var(--up); }}
    .quote .down {{ color: var(--down); }}

    .section-label {{
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.7rem;
        letter-spacing: 0.16em; color: var(--muted); text-transform: uppercase;
        border-left: 3px solid var(--up); padding-left: 0.6rem; margin: 0.6rem 0 0.8rem 0;
    }}
    .footnote {{ font-size: 0.75rem; color: var(--muted); margin-top: 1.5rem; }}
    div[data-testid="stMetric"] {{
        background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 0.7rem 0.85rem;
    }}
    div[data-testid="stMetricValue"] {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 0.35rem; }}
    .stTabs [data-baseweb="tab"] {{ font-size: 0.85rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def show_chart(fig: go.Figure, height: int | None = None) -> None:
    """Apply the active terminal theme and render a Plotly figure."""
    fig.update_layout(
        template=CHART_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color=TEXT_COLOR, size=12),
        hoverlabel=dict(bgcolor=HOVER_BG, font_color=TEXT_COLOR, bordercolor=BORDER_COLOR),
        margin=dict(l=45, r=20, t=55, b=40),
        legend=dict(orientation="h", y=1.08, x=0),
    )
    if height is not None:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    st.plotly_chart(
        fig,
        width="stretch",
        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )


# =============================================================================
# 3. Sidebar Filters, Header & Ticker Tape
# =============================================================================
df = load_stock_data()

with st.sidebar:
    st.divider()
    st.subheader("Market Filters")
    all_sectors = sorted(df["Sector"].unique())
    selected_sectors = st.multiselect("Sectors", options=all_sectors, default=all_sectors)
    if not selected_sectors:
        selected_sectors = all_sectors

    filtered_df = df[df["Sector"].isin(selected_sectors)].copy()
    available_tickers = sorted(filtered_df["Ticker"].unique())
    default_idx = available_tickers.index("AAPL") if "AAPL" in available_tickers else 0
    selected_ticker = st.selectbox("Select Stock", options=available_tickers, index=default_idx)

    st.divider()
    train_ratio = st.slider("Chronological Train Split (%)", 60, 85, 70, 5) / 100.0
    st.caption("Training excludes targets on or after the test cutoff.")

artifacts = train_models(train_ratio=train_ratio)

latest_session = df["Date"].max()
snapshot_all = df[df["Date"] == latest_session].copy()

st.markdown(
    f"""
    <div class="masthead">
        <div><span class="brand">STOCK<span class="accent">IT</span></span>
             <span class="tag">RISK TERMINAL</span></div>
        <div class="session"><span class="dot"></span>SIMULATED SESSION CLOSED ·
             {latest_session:%A, %d %b %Y} · {df['Ticker'].nunique()} LISTINGS · {df['Sector'].nunique()} SECTORS</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tape_rows = snapshot_all.sort_values("Daily_Return_Pct", ascending=False).head(22)
tape_items = "".join(
    f"<span class='quote'><span class='sym'>{r['Ticker']}</span> ${r['Close Price']:,.2f} "
    f"<span class='{'up' if r['Daily_Return_Pct'] >= 0 else 'down'}'>{r['Daily_Return_Pct']:+.2f}%</span></span>"
    for _, r in tape_rows.iterrows()
)
st.markdown(
    f'<div class="tape"><div class="tape-track">{tape_items}{tape_items}</div></div>',
    unsafe_allow_html=True,
)

st.title("Stock Risk Prediction & Portfolio Terminal")
st.caption(
    "Risk Classification · Volatility Forecasting · Market Carpet · Portfolio Optimization (MPT & VaR) — Educational Use Only."
)

best_cls = artifacts["cls_results_df"].iloc[0]
best_reg = artifacts["reg_results_df"].iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Stocks Analyzed", f"{filtered_df['Ticker'].nunique()}")
k2.metric("Median Annual Volatility", f"{filtered_df['Rolling_Volatility_10'].median():.3f}")
k3.metric(
    f"Best Classifier ({best_cls['Model']})",
    f"{best_cls['Accuracy (%)']:.1f}% Acc",
    f"Macro F1: {best_cls['Macro F1 (%)']:.1f}%",
)
k4.metric(
    f"Lowest RMSE ({best_reg['Model'].replace(' Regressor', '')})",
    f"{best_reg['RMSE']:.5f}",
    f"MAE: {best_reg['MAE']:.5f}",
)

(
    tab_market,
    tab_stock,
    tab_eda,
    tab_cls,
    tab_reg,
    tab_port,
) = st.tabs(
    [
        "🌐 Market Overview",
        "🕯️ Stock Terminal",
        "⚡ Risk & Market EDA",
        "🎯 Classification & Regimes",
        "🔮 Volatility Forecasting",
        "💼 Portfolio Optimizer (MPT & VaR)",
    ]
)


# =============================================================================
# TAB 1: Market Overview — Carpet, Breadth, Sector Moves, Movers
# =============================================================================
with tab_market:
    snapshot = filtered_df[filtered_df["Date"] == latest_session].copy()
    advancers = int((snapshot["Daily_Return_Pct"] > 0).sum())
    decliners = int((snapshot["Daily_Return_Pct"] < 0).sum())
    unchanged = len(snapshot) - advancers - decliners
    cap_weighted_move = float(
        np.average(snapshot["Daily_Return_Pct"], weights=snapshot["Market Cap"])
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Advancers", f"{advancers}", f"{advancers / len(snapshot) * 100:.1f}% of tape")
    s2.metric("Decliners", f"{decliners}", f"{decliners / len(snapshot) * 100:.1f}% of tape")
    s3.metric("Cap-Weighted Move", f"{cap_weighted_move:+.2f}%", "Market-cap weighted")
    s4.metric("Session Volume", fmt_volume(snapshot["Volume Traded"].sum()), f"{unchanged} unchanged")

    st.markdown('<div class="section-label">Market Carpet · Session Heatmap</div>', unsafe_allow_html=True)
    if snapshot.empty:
        st.warning("No stocks match the selected sectors.")
    else:
        show_chart(build_market_carpet(snapshot, SURFACE_COLOR), height=520)

    left, right = st.columns([1.3, 1])
    with left:
        st.markdown('<div class="section-label">Sector Performance · Cap-Weighted</div>', unsafe_allow_html=True)
        sec = (
            snapshot.groupby("Sector")
            .apply(
                lambda g: pd.Series(
                    {
                        "Move (%)": np.average(g["Daily_Return_Pct"], weights=g["Market Cap"]),
                        "Cap": g["Market Cap"].sum(),
                    }
                ),
                include_groups=False,
            )
            .reset_index()
            .sort_values("Move (%)")
        )
        fig_sec = go.Figure(
            go.Bar(
                x=sec["Move (%)"],
                y=sec["Sector"],
                orientation="h",
                marker_color=np.where(sec["Move (%)"] >= 0, UP_COLOR, DOWN_COLOR),
                customdata=sec["Cap"].map(fmt_cap),
                hovertemplate="<b>%{y}</b><br>Move: %{x:+.2f}%<br>Cap: %{customdata}<extra></extra>",
            )
        )
        fig_sec.add_vline(x=0, line_color=GRID_COLOR)
        fig_sec.update_layout(title="Sector Tape — Daily % Change", height=420)
        show_chart(fig_sec)

    with right:
        st.markdown('<div class="section-label">Market Breadth</div>', unsafe_allow_html=True)
        breadth = pd.DataFrame(
            {
                "Side": ["Advancers", "Decliners", "Unchanged"],
                "Count": [advancers, decliners, unchanged],
            }
        )
        fig_breadth = go.Figure(
            go.Pie(
                labels=breadth["Side"],
                values=breadth["Count"],
                hole=0.62,
                marker_colors=[UP_COLOR, DOWN_COLOR, "#6b7280"],
                textinfo="label+percent",
                hovertemplate="%{label}: %{value} stocks<extra></extra>",
            )
        )
        fig_breadth.update_layout(title="Advance / Decline Donut", height=420)
        show_chart(fig_breadth)

    st.markdown('<div class="section-label">Movers & Volume Leaders</div>', unsafe_allow_html=True)
    mover_left, mover_right = st.columns(2)
    mover_cols = ["Ticker", "Sector", "Close Price", "Daily_Return_Pct", "Volume Traded"]

    def mover_table(frame: pd.DataFrame) -> None:
        table = frame[mover_cols].head(8).copy()
        table.columns = ["Ticker", "Sector", "Close ($)", "Change (%)", "Volume"]
        table["Volume"] = table["Volume"].map(fmt_volume)
        st.dataframe(
            table.style.format({"Close ($)": "{:,.2f}", "Change (%)": "{:+.2f}"}),
            width="stretch",
            hide_index=True,
        )

    with mover_left:
        st.caption("⬆ Top Gainers")
        mover_table(snapshot.sort_values("Daily_Return_Pct", ascending=False))
    with mover_right:
        st.caption("⬇ Top Losers")
        mover_table(snapshot.sort_values("Daily_Return_Pct"))

    vol_leaders = snapshot.nlargest(12, "Volume Traded").sort_values("Volume Traded")
    fig_vol_lead = go.Figure(
        go.Bar(
            x=vol_leaders["Volume Traded"],
            y=vol_leaders["Ticker"],
            orientation="h",
            marker_color=vol_leaders["Daily_Return_Pct"],
            marker_colorscale=CARPET_SCALE,
            marker_cmin=-3,
            marker_cmid=0,
            marker_cmax=3,
            customdata=np.stack([vol_leaders["Daily_Return_Pct"], vol_leaders["Close Price"]], axis=-1),
            hovertemplate="<b>%{y}</b><br>Volume: %{x:,.0f}<br>Move: %{customdata[0]:+.2f}%<br>Close: $%{customdata[1]:,.2f}<extra></extra>",
        )
    )
    fig_vol_lead.update_layout(title="Volume Leaders — Colour = Daily Move", height=360)
    show_chart(fig_vol_lead)


# =============================================================================
# TAB 2: Stock Terminal — Candlesticks, Volume, RSI, Volatility
# =============================================================================
with tab_stock:
    stock_df = filtered_df[filtered_df["Ticker"] == selected_ticker].sort_values("Date").copy()
    latest = stock_df.iloc[-1]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Last Close", f"${latest['Close Price']:,.2f}", f"{latest['Daily_Return_Pct']:+.2f}%")
    m2.metric("Session Change", f"${latest['Session_Change']:+,.2f}")
    m3.metric("10-Day SMA", f"${latest['SMA_10']:,.2f}")
    m4.metric("Rolling Volatility", f"{latest['Rolling_Volatility_10']:.4f}")
    m5.metric("Risk Tier", latest["Risk_Category"])

    st.markdown('<div class="section-label">Price Action · OHLC Candles, Volume & RSI</div>', unsafe_allow_html=True)
    stock_df["SMA_20"] = stock_df["Close Price"].rolling(20).mean()
    stock_df["RSI_14"] = compute_rsi(stock_df["Close Price"])

    candles = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.62, 0.20, 0.18],
    )
    candles.add_trace(
        go.Candlestick(
            x=stock_df["Date"],
            open=stock_df["Open Price"],
            high=stock_df["High Price"],
            low=stock_df["Low Price"],
            close=stock_df["Close Price"],
            name="OHLC",
            increasing_line_color=UP_COLOR,
            increasing_fillcolor=UP_COLOR,
            decreasing_line_color=DOWN_COLOR,
            decreasing_fillcolor=DOWN_COLOR,
        ),
        row=1,
        col=1,
    )
    candles.add_trace(
        go.Scatter(
            x=stock_df["Date"], y=stock_df["SMA_10"], mode="lines", name="SMA 10",
            line=dict(color="#58a6ff", width=2),
        ),
        row=1,
        col=1,
    )
    candles.add_trace(
        go.Scatter(
            x=stock_df["Date"], y=stock_df["SMA_20"], mode="lines", name="SMA 20",
            line=dict(color="#f5a524", width=2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    vol_colors = np.where(stock_df["Daily_Return"] >= 0, UP_COLOR, DOWN_COLOR)
    candles.add_trace(
        go.Bar(
            x=stock_df["Date"], y=stock_df["Volume Traded"], name="Volume",
            marker_color=vol_colors, showlegend=False,
            hovertemplate="%{x|%d %b}<br>Volume: %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    candles.add_trace(
        go.Scatter(
            x=stock_df["Date"], y=stock_df["RSI_14"], mode="lines", name="RSI (14)",
            line=dict(color="#bc8cff", width=2),
            hovertemplate="%{x|%d %b}<br>RSI: %{y:.1f}<extra></extra>",
        ),
        row=3,
        col=1,
    )
    candles.add_hline(y=70, line_dash="dot", line_color=DOWN_COLOR, row=3, col=1)
    candles.add_hline(y=30, line_dash="dot", line_color=UP_COLOR, row=3, col=1)
    candles.add_hrect(y0=70, y1=100, fillcolor=DOWN_COLOR, opacity=0.06, line_width=0, row=3, col=1)
    candles.add_hrect(y0=0, y1=30, fillcolor=UP_COLOR, opacity=0.06, line_width=0, row=3, col=1)
    candles.update_layout(
        title=f"{selected_ticker} — Daily Candlesticks with Volume & Momentum",
        xaxis_rangeslider_visible=False,
        barmode="relative",
        height=650,
    )
    candles.update_yaxes(title_text="Price ($)", row=1, col=1)
    candles.update_yaxes(title_text="Shares", row=2, col=1)
    candles.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    show_chart(candles)

    chart_left, chart_right = st.columns([1.4, 1])
    with chart_left:
        st.markdown('<div class="section-label">Volatility Bands</div>', unsafe_allow_html=True)
        fig_vol_line = go.Figure()
        fig_vol_line.add_trace(
            go.Scatter(
                x=stock_df["Date"], y=stock_df["Rolling_Volatility_10"], mode="lines", fill="tozeroy",
                name="10-Day Volatility", line=dict(color="#f5a524", width=2),
                fillcolor="rgba(245,165,36,0.15)",
            )
        )
        fig_vol_line.add_hline(
            y=artifacts["low_thresh"], line_dash="dot", line_color=UP_COLOR, annotation_text="Low / Med Cutoff"
        )
        fig_vol_line.add_hline(
            y=artifacts["high_thresh"], line_dash="dot", line_color=DOWN_COLOR, annotation_text="Med / High Cutoff"
        )
        fig_vol_line.update_layout(
            title=f"{selected_ticker}: Rolling Annualized Volatility", xaxis_title="Date", yaxis_title="Volatility", height=360
        )
        show_chart(fig_vol_line)

    with chart_right:
        st.markdown('<div class="section-label">52-Week Range Position</div>', unsafe_allow_html=True)
        low_52 = float(latest["52 Week Low"])
        high_52 = float(latest["52 Week High"])
        fig_range = go.Figure(
            go.Indicator(
                mode="number+gauge",
                value=float(latest["Close Price"]),
                number=dict(font=dict(size=30), valueformat="$,.2f"),
                gauge=dict(
                    shape="bullet",
                    axis=dict(range=[low_52, high_52], tickvals=[low_52, high_52], ticktext=["52W Low", "52W High"]),
                    bar=dict(color=UP_COLOR if latest["Daily_Return"] >= 0 else DOWN_COLOR),
                ),
                title=dict(text=f"{selected_ticker} · Last Close", font=dict(size=13)),
            )
        )
        fig_range.update_layout(height=360)
        show_chart(fig_range)

    st.markdown('<div class="section-label">Recent Sessions</div>', unsafe_allow_html=True)
    recent = stock_df.tail(10)[["Date", "Open Price", "High Price", "Low Price", "Close Price", "Daily_Return_Pct", "Volume Traded"]].copy()
    recent["Date"] = recent["Date"].dt.strftime("%d %b")
    recent.columns = ["Date", "Open", "High", "Low", "Close", "Change (%)", "Volume"]
    recent["Volume"] = recent["Volume"].map(fmt_volume)
    st.dataframe(
        recent.style.format({"Open": "{:,.2f}", "High": "{:,.2f}", "Low": "{:,.2f}", "Close": "{:,.2f}", "Change (%)": "{:+.2f}"}),
        width="stretch",
        hide_index=True,
    )


# =============================================================================
# TAB 3: Risk & Market Exploratory Data Analysis
# =============================================================================
with tab_eda:
    r1, r2 = st.columns(2)
    with r1:
        st.markdown('<div class="section-label">Risk Mix</div>', unsafe_allow_html=True)
        risk_counts = filtered_df["Risk_Category"].value_counts().reindex(RISK_ORDER, fill_value=0)
        fig_rc = go.Figure(
            go.Pie(
                labels=risk_counts.index,
                values=risk_counts.values,
                hole=0.62,
                marker_colors=[RISK_COLORS[k] for k in risk_counts.index],
                textinfo="label+percent",
                hovertemplate="%{label}: %{value} observations<extra></extra>",
            )
        )
        fig_rc.update_layout(title="Risk Category Distribution (Donut)", height=380)
        show_chart(fig_rc)

    with r2:
        st.markdown('<div class="section-label">Return Distribution</div>', unsafe_allow_html=True)
        fig_ret = px.histogram(
            x=filtered_df["Daily_Return_Pct"], nbins=50,
            title="Daily Return Distribution (%)", labels={"x": "Daily Return (%)", "y": "Count"},
            color_discrete_sequence=["#58a6ff"],
        )
        fig_ret.add_vline(x=0, line_dash="dash", line_color=TEXT_COLOR)
        fig_ret.add_vline(
            x=float(filtered_df["Daily_Return_Pct"].std()), line_dash="dot", line_color=DOWN_COLOR,
            annotation_text="+1σ",
        )
        fig_ret.add_vline(
            x=float(-filtered_df["Daily_Return_Pct"].std()), line_dash="dot", line_color=UP_COLOR,
            annotation_text="-1σ",
        )
        show_chart(fig_ret, height=380)

    r3, r4 = st.columns(2)
    with r3:
        st.markdown('<div class="section-label">Risk vs Return</div>', unsafe_allow_html=True)
        stock_rr = filtered_df.groupby(["Ticker", "Sector"]).agg(
            Mean_Return=("Daily_Return", lambda s: s.mean() * 100),
            Mean_Volatility=("Rolling_Volatility_10", "mean"),
            Market_Cap=("Market Cap", "mean"),
        ).reset_index()
        fig_rr = px.scatter(
            stock_rr, x="Mean_Volatility", y="Mean_Return", color="Sector", size="Market_Cap",
            hover_name="Ticker", labels={
                "Mean_Volatility": "Mean Annualized Volatility (Risk)", "Mean_Return": "Mean Daily Return (%)"
            },
        )
        fig_rr.add_hline(y=0, line_dash="dash", line_color=GRID_COLOR)
        fig_rr.update_layout(title="Risk vs. Return Bubble Scatter", height=420)
        show_chart(fig_rr)

    with r4:
        st.markdown('<div class="section-label">Indicator Correlation</div>', unsafe_allow_html=True)
        corr_cols = [
            "Close Price", "Volume Traded", "Daily_Return", "SMA_10",
            "Rolling_Volatility_10", "Momentum_5", "Market Cap", "PE Ratio",
        ]
        fig_corr = px.imshow(
            filtered_df[corr_cols].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
        )
        fig_corr.update_layout(title="Correlation Heatmap of Financial Indicators", height=420)
        show_chart(fig_corr)

    r5, r6 = st.columns(2)
    with r5:
        st.markdown('<div class="section-label">Sector × Risk Map</div>', unsafe_allow_html=True)
        sector_risk = (
            filtered_df.groupby(["Sector", "Risk_Category"]).size().unstack(fill_value=0)
            .reindex(columns=RISK_ORDER, fill_value=0)
        )
        sector_pct = sector_risk.div(sector_risk.sum(axis=1), axis=0)
        fig_sr = px.imshow(
            sector_pct.T, text_auto=".0%", color_continuous_scale="YlOrRd", zmin=0, zmax=1,
            labels=dict(x="Sector", y="Risk Tier", color="Share"),
        )
        fig_sr.update_layout(title="Share of Observations by Sector & Risk Tier", height=400)
        show_chart(fig_sr)

    with r6:
        st.markdown('<div class="section-label">Return Spread by Risk Tier</div>', unsafe_allow_html=True)
        fig_box = px.box(
            filtered_df, x="Risk_Category", y="Daily_Return_Pct", color="Risk_Category",
            color_discrete_map=RISK_COLORS, points="outliers",
            category_orders={"Risk_Category": RISK_ORDER},
            labels={"Daily_Return_Pct": "Daily Return (%)", "Risk_Category": "Risk Tier"},
        )
        fig_box.update_layout(title="Daily Returns by Volatility Risk Tier", height=400, showlegend=False)
        show_chart(fig_box)


# =============================================================================
# TAB 4: Classification Models & Performance Across Market Conditions
# =============================================================================
with tab_cls:
    st.info(
        f"**Chronological Split:** Training on targets before `{artifacts['split_date'].date()}` "
        f"({len(artifacts['train_df']):,} rows) and testing on recent data ({len(artifacts['test_df']):,} rows)."
    )

    cls_df = artifacts["cls_results_df"]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown('<div class="section-label">Model Scoreboard</div>', unsafe_allow_html=True)
        st.dataframe(
            cls_df.style.format(
                {
                    "Accuracy (%)": "{:.2f}%",
                    "Macro Precision (%)": "{:.2f}%",
                    "Macro Recall (%)": "{:.2f}%",
                    "Macro F1 (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        chosen_cls = st.selectbox("Select Classifier to Inspect", options=cls_df["Model"].tolist(), index=0)
        preds_cls = artifacts["cls_preds"][chosen_cls]

        # Evaluate across Low, Medium, High market volatility conditions (§26.5 step 7)
        cond_rows = []
        test_labels = artifacts["test_df"]["Target_Risk_Label"].values
        for regime in RISK_ORDER:
            mask = test_labels == regime
            cond_rows.append(
                {
                    "Market Volatility Condition": regime,
                    "Test Samples": int(mask.sum()),
                    "Accuracy (%)": accuracy_score(artifacts["y_test_cls"][mask], preds_cls[mask]) * 100,
                }
            )
        st.subheader(f"Performance Across Market Conditions ({chosen_cls})")
        st.dataframe(
            pd.DataFrame(cond_rows).style.format({"Accuracy (%)": "{:.2f}%"}), width="stretch", hide_index=True
        )

    with c2:
        st.markdown('<div class="section-label">Metric Comparison</div>', unsafe_allow_html=True)
        metric_long = cls_df.melt(
            id_vars="Model",
            value_vars=["Accuracy (%)", "Macro Precision (%)", "Macro Recall (%)", "Macro F1 (%)"],
            var_name="Metric",
            value_name="Score",
        )
        metric_long["Metric"] = metric_long["Metric"].str.replace(" (%)", "", regex=False)
        fig_metrics = px.bar(
            metric_long, x="Model", y="Score", color="Metric", barmode="group",
            title="Classifier Metric Comparison", labels={"Score": "Score (%)"},
        )
        fig_metrics.update_yaxes(range=[0, 100])
        show_chart(fig_metrics, height=400)

    st.markdown('<div class="section-label">Confusion Matrix</div>', unsafe_allow_html=True)
    cm = confusion_matrix(artifacts["y_test_cls"], preds_cls)
    fig_cm = px.imshow(
        cm, text_auto=True, x=RISK_ORDER, y=RISK_ORDER, color_continuous_scale="Blues",
        labels=dict(x="Predicted Risk", y="Actual Risk"),
    )
    fig_cm.update_layout(title=f"Confusion Matrix — {chosen_cls}", height=400)
    show_chart(fig_cm)


# =============================================================================
# TAB 5: Volatility Forecasting & Interactive Predictor
# =============================================================================
with tab_reg:
    reg_df = artifacts["reg_results_df"]
    chosen_reg = st.selectbox("Select Forecast Method", options=reg_df["Model"].tolist(), index=0)
    st.caption("Persistence uses today’s 10-day volatility as the next observation’s forecast.")
    reg_preds = artifacts["reg_preds"][chosen_reg]
    y_test_reg = artifacts["y_test_reg"]

    r_left, r_right = st.columns([1, 1.3])
    with r_left:
        st.markdown('<div class="section-label">Forecast Scores</div>', unsafe_allow_html=True)
        st.dataframe(
            reg_df.style.format({"MAE": "{:.5f}", "RMSE": "{:.5f}"}), width="stretch", hide_index=True
        )

    with r_right:
        st.markdown('<div class="section-label">Forecast Accuracy</div>', unsafe_allow_html=True)
        scatter_df = pd.DataFrame(
            {
                "Actual Volatility": y_test_reg,
                "Predicted Volatility": reg_preds,
                "Ticker": artifacts["test_df"]["Ticker"].values,
            }
        )
        fig_sc = px.scatter(
            scatter_df, x="Actual Volatility", y="Predicted Volatility", hover_name="Ticker", opacity=0.65,
        )
        lims = [float(min(y_test_reg.min(), reg_preds.min())), float(max(y_test_reg.max(), reg_preds.max()))]
        fig_sc.add_trace(
            go.Scatter(x=lims, y=lims, mode="lines", name="Ideal (y = x)", line=dict(color=DOWN_COLOR, dash="dash"))
        )
        fig_sc.update_layout(title=f"Predicted vs. Actual Volatility ({chosen_reg})", height=380)
        show_chart(fig_sc)

    st.markdown('<div class="section-label">Out-of-Sample Forecast Track</div>', unsafe_allow_html=True)
    track = artifacts["test_df"][["Date", "Ticker", "Rolling_Volatility_10"]].copy()
    track["Actual"] = y_test_reg
    track["Predicted"] = reg_preds
    track = track.groupby("Date")[["Actual", "Predicted"]].mean().reset_index()
    fig_track = go.Figure()
    fig_track.add_trace(
        go.Scatter(x=track["Date"], y=track["Actual"], mode="lines", name="Actual Next-Day Volatility",
                   line=dict(color="#58a6ff", width=2))
    )
    fig_track.add_trace(
        go.Scatter(x=track["Date"], y=track["Predicted"], mode="lines", name=f"{chosen_reg} Forecast",
                   line=dict(color="#f5a524", width=2, dash="dash"))
    )
    fig_track.update_layout(title="Mean Next-Day Volatility — Actual vs. Forecast", height=340)
    show_chart(fig_track)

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
    best_model = artifacts["classifiers"][best_cls["Model"]]
    pred_risk_id = int(best_model.predict(X_sim)[0])
    if chosen_reg == PERSISTENCE:
        pred_vol = sim_vol
    else:
        pred_vol = float(artifacts["regressors"][chosen_reg].predict(X_sim)[0])

    p1, p2 = st.columns(2)
    p1.metric("Predicted Next-Day Risk Category", RISK_ORDER[pred_risk_id])
    p2.metric("Predicted Next-Day Volatility", f"{pred_vol:.4f}")

    proba = best_model.predict_proba(X_sim)[0]
    prob_map = {RISK_ORDER[int(cls_id)]: float(p) for cls_id, p in zip(best_model.classes_, proba)}
    prob_df = pd.DataFrame(
        {"Risk Tier": RISK_ORDER, "Probability (%)": [prob_map.get(k, 0.0) * 100 for k in RISK_ORDER]}
    )
    fig_prob = px.bar(
        prob_df, x="Risk Tier", y="Probability (%)", color="Risk Tier",
        color_discrete_map=RISK_COLORS, text="Probability (%)",
        title=f"Predicted Risk Probabilities — {best_cls['Model']}",
    )
    fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_prob.update_yaxes(range=[0, 105])
    show_chart(fig_prob, height=320)


# =============================================================================
# TAB 6: Advanced Extension — Portfolio Optimization (MPT & VaR)
# =============================================================================
with tab_port:
    render_portfolio(filtered_df, show_chart, UP_COLOR)


st.markdown(
    '<div class="footnote">StockIt is a research/educational dashboard built on synthetic session data. '
    'Nothing here is investment advice.</div>',
    unsafe_allow_html=True,
)
