"""Portfolio simulation, allocation and historical risk views."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_portfolio(filtered_df: pd.DataFrame, show_chart, up_color: str) -> None:
    available_tickers = sorted(filtered_df["Ticker"].unique())
    st.subheader("Portfolio Risk Optimization (Modern Portfolio Theory & Value at Risk)")
    default_port = filtered_df.groupby("Ticker")["Market Cap"].mean().nlargest(5).index.tolist()
    port_tickers = st.multiselect("Select Portfolio Stocks (at least 2)", options=available_tickers, default=default_port)
    investment = st.number_input("Portfolio Investment Amount ($)", min_value=1000, value=10000, step=1000)

    if len(port_tickers) < 2:
        st.warning("Please select at least 2 stocks to optimize a portfolio.")
    else:
        returns_matrix = filtered_df[filtered_df["Ticker"].isin(port_tickers)].pivot(
            index="Date", columns="Ticker", values="Daily_Return"
        ).dropna()
        mean_annual = returns_matrix.mean() * 252
        cov_annual = returns_matrix.cov() * 252

        # Monte Carlo simulation of 3,000 portfolios
        rng = np.random.RandomState(42)
        n_sims = 3000
        sim_vol = np.zeros(n_sims)
        sim_ret = np.zeros(n_sims)
        sim_sharpe = np.zeros(n_sims)
        all_weights = []

        for i in range(n_sims):
            w = rng.random(len(port_tickers))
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
        v1.metric("Optimal Annual Return", f"{sim_ret[max_sharpe_idx] * 100:.2f}%")
        v2.metric("Optimal Volatility (Risk)", f"{sim_vol[max_sharpe_idx] * 100:.2f}%")
        v3.metric("1-Day 95% VaR", f"{var_95_pct:.2f}%", f"-${investment * var_95_pct / 100:,.2f}")
        v4.metric("1-Day 99% VaR", f"{var_99_pct:.2f}%", f"-${investment * var_99_pct / 100:,.2f}")

        col_ef, col_wt = st.columns([1.4, 1])
        with col_ef:
            st.markdown('<div class="section-label">Efficient Frontier</div>', unsafe_allow_html=True)
            ef_df = pd.DataFrame(
                {
                    "Volatility (%)": sim_vol * 100,
                    "Expected Return (%)": sim_ret * 100,
                    "Sharpe Ratio": sim_sharpe,
                }
            )
            fig_ef = px.scatter(
                ef_df, x="Volatility (%)", y="Expected Return (%)", color="Sharpe Ratio",
                color_continuous_scale="Viridis",
            )
            fig_ef.add_trace(
                go.Scatter(
                    x=[sim_vol[max_sharpe_idx] * 100], y=[sim_ret[max_sharpe_idx] * 100],
                    mode="markers", name="Max Sharpe Portfolio",
                    marker=dict(color="#f5a524", size=16, symbol="star"),
                )
            )
            fig_ef.add_trace(
                go.Scatter(
                    x=[sim_vol[min_vol_idx] * 100], y=[sim_ret[min_vol_idx] * 100],
                    mode="markers", name="Min Volatility Portfolio",
                    marker=dict(color="#58a6ff", size=13, symbol="diamond"),
                )
            )
            fig_ef.update_layout(title="Modern Portfolio Theory: Efficient Frontier", height=400)
            show_chart(fig_ef)

        with col_wt:
            st.markdown('<div class="section-label">Optimal Allocation</div>', unsafe_allow_html=True)
            weights_df = pd.DataFrame(
                {
                    "Stock": returns_matrix.columns,
                    "Optimal Weight (%)": np.round(opt_weights * 100, 2),
                    "Allocation ($)": np.round(opt_weights * investment, 2),
                }
            ).sort_values("Optimal Weight (%)", ascending=False)
            fig_wt = px.pie(weights_df, names="Stock", values="Optimal Weight (%)", hole=0.45)
            fig_wt.update_layout(title="Max-Sharpe Weights (Donut)", height=280)
            show_chart(fig_wt)
            st.dataframe(weights_df, width="stretch", hide_index=True)

        st.markdown('<div class="section-label">Backtest · Optimal vs Equal Weight</div>', unsafe_allow_html=True)
        equal_ret = returns_matrix.mean(axis=1)
        optimal_ret = returns_matrix.values @ opt_weights
        perf = pd.DataFrame(
            {
                "Date": returns_matrix.index,
                "Max Sharpe": (1 + optimal_ret).cumprod(),
                "Equal Weight": (1 + equal_ret).cumprod(),
            }
        )
        fig_perf = go.Figure()
        fig_perf.add_trace(
            go.Scatter(x=perf["Date"], y=perf["Max Sharpe"], mode="lines", name="Max Sharpe",
                       line=dict(color=up_color, width=2))
        )
        fig_perf.add_trace(
            go.Scatter(x=perf["Date"], y=perf["Equal Weight"], mode="lines", name="Equal Weight",
                       line=dict(color="#58a6ff", width=2, dash="dash"))
        )
        fig_perf.update_layout(title="Growth of $1 — In-Sample Backtest", height=340)
        show_chart(fig_perf)
