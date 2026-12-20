"""Market map and compact labels used across dashboard charts."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

CARPET_SCALE = [
    [0.0, "#b4232b"],
    [0.25, "#7d2b30"],
    [0.5, "#30363d"],
    [0.75, "#1f7a54"],
    [1.0, "#2ecc71"],
]


def fmt_cap(value: float) -> str:
    """Compact market-cap formatter for hover labels."""
    if value >= 1e12:
        return f"${value / 1e12:.2f}T"
    if value >= 1e9:
        return f"${value / 1e9:.1f}B"
    if value >= 1e6:
        return f"${value / 1e6:.1f}M"
    return f"${value:,.0f}"


def fmt_volume(value: float) -> str:
    if value >= 1e9:
        return f"{value / 1e9:.2f}B"
    if value >= 1e6:
        return f"{value / 1e6:.1f}M"
    if value >= 1e3:
        return f"{value / 1e3:.1f}K"
    return f"{value:,.0f}"


# =============================================================================
# 5. Market Carpet (Treemap) Builder
# =============================================================================
def build_market_carpet(snapshot: pd.DataFrame, surface_color: str) -> go.Figure:
    """Finviz-style market carpet: tile size = market cap, colour = daily move."""
    carpet_df = snapshot.sort_values("Market Cap", ascending=False).copy()
    sectors = sorted(carpet_df["Sector"].unique())
    sector_caps = carpet_df.groupby("Sector")["Market Cap"].sum()
    sector_counts = carpet_df.groupby("Sector").size()
    sector_moves = carpet_df.groupby("Sector").apply(
        lambda g: np.average(g["Daily_Return_Pct"], weights=g["Market Cap"]), include_groups=False
    )

    labels = ["MARKET"] + sectors + carpet_df["Ticker"].tolist()
    parents = [""] + ["MARKET"] * len(sectors) + carpet_df["Sector"].tolist()
    values = [float(carpet_df["Market Cap"].sum())] + [float(sector_caps[s]) for s in sectors] + carpet_df[
        "Market Cap"
    ].tolist()
    colors = [0.0] + [float(sector_moves[s]) for s in sectors] + carpet_df["Daily_Return_Pct"].tolist()

    hover = [
        f"<b>WHOLE MARKET</b><br>Cap: {fmt_cap(values[0])}<br>Stocks: {len(carpet_df)}<br>Session: {carpet_df['Date'].iloc[0]:%d %b %Y}"
    ]
    hover += [
        f"<b>{s}</b><br>Cap-weighted move: {sector_moves[s]:+.2f}%<br>Cap: {fmt_cap(sector_caps[s])}<br>Stocks: {sector_counts[s]}"
        for s in sectors
    ]
    hover += [
        f"<b>{row['Ticker']}</b> · {row['Sector']}<br>Move: {row['Daily_Return_Pct']:+.2f}%<br>"
        f"Close: ${row['Close Price']:,.2f}<br>Cap: {fmt_cap(row['Market Cap'])}<br>Vol: {fmt_volume(row['Volume Traded'])}"
        for _, row in carpet_df.iterrows()
    ]

    fig = go.Figure(
        go.Treemap(
            labels=labels,
            parents=parents,
            values=values,
            text=labels,
            textinfo="label",
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
            marker=dict(
                colors=colors,
                colorscale=CARPET_SCALE,
                cmin=-3,
                cmid=0,
                cmax=3,
                showscale=True,
                line=dict(width=1, color=surface_color),
                colorbar=dict(title="% Move", thickness=12, len=0.8, x=1.01),
            ),
            branchvalues="total",
            tiling=dict(packing="squarify", pad=3),
            pathbar=dict(visible=True, thickness=24),
            maxdepth=3,
        )
    )
    fig.update_layout(title="Market Carpet — Tile Size = Market Cap, Colour = Daily Move")
    return fig
