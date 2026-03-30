import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from options.monte_carlo import MonteCarlo

st.set_page_config(page_title="Predictions", page_icon="🔮", layout="wide")

ticker = st.session_state.get("ticker")
current_price = st.session_state.get("current_price")
risk_free = st.session_state.get("risk_free", 0.05)
price_history = st.session_state.get("price_history")
fundamentals = st.session_state.get("fundamentals", {}) or {}

if not ticker or not current_price or price_history is None:
    st.warning("Go to the Overview page, enter a ticker, and click Analyze first.")
    st.stop()

st.title(f"Price Predictions — {ticker}")

with st.sidebar:
    st.subheader("Simulation Settings")
    n_paths = st.select_slider("Simulation Paths", options=[1_000, 5_000, 10_000, 50_000], value=10_000)
    horizon = st.radio("Forecast Horizon", [30, 60, 90], index=0, format_func=lambda x: f"{x} days")
    vol_source = st.radio("Volatility Source", ["Historical (1Y)", "Custom"])
    if vol_source == "Custom":
        sigma = st.slider("Custom Volatility (σ)", 0.05, 2.0, 0.25, step=0.01)
    else:
        returns = price_history["Close"].pct_change().dropna()
        sigma = float(returns.std() * np.sqrt(252))
        st.metric("Historical Volatility", f"{sigma*100:.1f}%")
    q = float(fundamentals.get("dividend_yield", 0.0) or 0.0)

mc = MonteCarlo(n_paths=n_paths, seed=42)

with st.spinner(f"Running {n_paths:,} simulations..."):
    result = mc.forecast_price(S=current_price, r=risk_free, sigma=sigma, q=q, days=horizon)

paths = result["paths"]

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Current Price", f"${current_price:.2f}")
col2.metric("P10 (Pessimistic)", f"${result['p10']:.2f}", delta=f"{(result['p10']/current_price - 1)*100:+.1f}%")
col3.metric("P50 (Median)", f"${result['p50']:.2f}", delta=f"{(result['p50']/current_price - 1)*100:+.1f}%")
col4.metric("P90 (Optimistic)", f"${result['p90']:.2f}", delta=f"{(result['p90']/current_price - 1)*100:+.1f}%")
col5.metric("Expected Value", f"${result['mean']:.2f}", delta=f"{(result['mean']/current_price - 1)*100:+.1f}%")

st.subheader(f"Monte Carlo Fan Chart — {horizon}-Day Forecast ({n_paths:,} paths)")

date_labels = pd.date_range(start=pd.Timestamp.today(), periods=horizon + 1, freq="B")
sample_idx = np.random.choice(n_paths, min(200, n_paths), replace=False)
sample_paths = paths[sample_idx]

fig = go.Figure()
for path in sample_paths:
    fig.add_trace(go.Scatter(
        x=date_labels, y=path, mode="lines",
        line=dict(color="rgba(0,212,170,0.05)", width=0.5),
        showlegend=False, hoverinfo="skip",
    ))

p10_series = np.percentile(paths, 10, axis=0)
p25_series = np.percentile(paths, 25, axis=0)
p50_series = np.percentile(paths, 50, axis=0)
p75_series = np.percentile(paths, 75, axis=0)
p90_series = np.percentile(paths, 90, axis=0)

fig.add_trace(go.Scatter(x=date_labels, y=p90_series, mode="lines",
                          line=dict(color="rgba(0,212,170,0)", width=0), showlegend=False))
fig.add_trace(go.Scatter(x=date_labels, y=p10_series, mode="lines",
                          line=dict(color="rgba(0,212,170,0)", width=0),
                          fill="tonexty", fillcolor="rgba(0,212,170,0.10)", name="P10–P90 Range"))
fig.add_trace(go.Scatter(x=date_labels, y=p75_series, mode="lines",
                          line=dict(color="rgba(0,212,170,0)", width=0), showlegend=False))
fig.add_trace(go.Scatter(x=date_labels, y=p25_series, mode="lines",
                          line=dict(color="rgba(0,212,170,0)", width=0),
                          fill="tonexty", fillcolor="rgba(0,212,170,0.15)", name="P25–P75 Range"))
fig.add_trace(go.Scatter(x=date_labels, y=p50_series, mode="lines",
                          line=dict(color="#00D4AA", width=2.5), name="Median Path"))
fig.add_hline(y=current_price, line_dash="dot", line_color="#FFD700",
              annotation_text=f"Current ${current_price:.2f}")

fig.update_layout(
    height=480, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color="#FAFAFA", margin=dict(t=20, b=20),
    xaxis_title="Date", yaxis_title="Price ($)",
    legend=dict(orientation="h", y=-0.12),
)
fig.update_xaxes(gridcolor="#2A2D3A")
fig.update_yaxes(gridcolor="#2A2D3A")
st.plotly_chart(fig, use_container_width=True, config={"responsive": True})

st.divider()
st.subheader("Probability Analysis")

price_targets = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
terminal = paths[:, -1]

prob_rows = []
for mult in price_targets:
    target = current_price * mult
    p_above = float(np.mean(terminal > target))
    prob_rows.append({
        "Price Target": f"${target:.2f}",
        "Change": f"{(mult - 1)*100:+.0f}%",
        f"P(above in {horizon}d)": f"{p_above*100:.1f}%",
        f"P(below in {horizon}d)": f"{(1 - p_above)*100:.1f}%",
    })
st.dataframe(pd.DataFrame(prob_rows), use_container_width=True, hide_index=True)

st.divider()
st.subheader("Terminal Price Distribution")

fig_hist = go.Figure()
fig_hist.add_trace(go.Histogram(
    x=terminal, nbinsx=100, name="Simulated terminal prices",
    marker_color="#00D4AA", opacity=0.7,
))
fig_hist.add_vline(x=current_price, line_dash="dot", line_color="#FFD700", annotation_text="Current")
fig_hist.add_vline(x=result["p50"], line_dash="dash", line_color="#00D4AA", annotation_text="Median")
fig_hist.update_layout(
    height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color="#FAFAFA", margin=dict(t=20, b=20),
    xaxis_title=f"Price in {horizon} days ($)", yaxis_title="Frequency",
)
fig_hist.update_xaxes(gridcolor="#2A2D3A")
fig_hist.update_yaxes(gridcolor="#2A2D3A")
st.plotly_chart(fig_hist, use_container_width=True, config={"responsive": True})
