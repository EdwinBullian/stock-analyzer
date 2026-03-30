import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import pandas_ta as ta

st.set_page_config(page_title="Technicals", page_icon="📉", layout="wide")

ticker = st.session_state.get("ticker")
price_history = st.session_state.get("price_history")

if ticker is None or price_history is None:
    st.warning("Go to the Overview page, enter a ticker, and click Analyze first.")
    st.stop()

st.title(f"Technicals — {ticker}")

df = price_history.copy()
df.ta.sma(length=50, append=True)
df.ta.sma(length=200, append=True)
df.ta.ema(length=20, append=True)
df.ta.bbands(length=20, std=2, append=True)
df.ta.rsi(length=14, append=True)
df.ta.macd(fast=12, slow=26, signal=9, append=True)

with st.sidebar:
    st.subheader("Overlay Controls")
    show_sma50 = st.checkbox("SMA 50", value=True)
    show_sma200 = st.checkbox("SMA 200", value=True)
    show_ema20 = st.checkbox("EMA 20", value=False)
    show_bb = st.checkbox("Bollinger Bands", value=True)

bbu_col = next((c for c in df.columns if c.startswith("BBU_")), None)
bbl_col = next((c for c in df.columns if c.startswith("BBL_")), None)
macd_col = next((c for c in df.columns if c.startswith("MACD_") and "h" not in c.lower() and "s" not in c.lower()), None)
macdh_col = next((c for c in df.columns if c.startswith("MACDh_")), None)
macds_col = next((c for c in df.columns if c.startswith("MACDs_")), None)

fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    row_heights=[0.55, 0.22, 0.23], vertical_spacing=0.02,
    subplot_titles=("Price", "RSI (14)", "MACD (12, 26, 9)")
)

fig.add_trace(go.Candlestick(
    x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
    name="Price", increasing_line_color="#00D4AA", decreasing_line_color="#FF4B4B",
    showlegend=False,
), row=1, col=1)

if show_sma50 and "SMA_50" in df:
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                             line=dict(color="#FFD700", width=1.5)), row=1, col=1)
if show_sma200 and "SMA_200" in df:
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_200"], name="SMA 200",
                             line=dict(color="#FF8C42", width=1.5)), row=1, col=1)
if show_ema20 and "EMA_20" in df:
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA_20"], name="EMA 20",
                             line=dict(color="#A8DAFF", width=1.5)), row=1, col=1)
if show_bb and bbu_col and bbl_col:
    fig.add_trace(go.Scatter(x=df.index, y=df[bbu_col], name="BB Upper",
                             line=dict(color="#8888FF", width=1, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df[bbl_col], name="BB Lower",
                             line=dict(color="#8888FF", width=1, dash="dot"),
                             fill="tonexty", fillcolor="rgba(136,136,255,0.05)", showlegend=False), row=1, col=1)

if "RSI_14" in df:
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI",
                             line=dict(color="#00D4AA", width=1.5)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#FF4B4B", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00D4AA", row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)

if macd_col and macds_col and macdh_col:
    fig.add_trace(go.Scatter(x=df.index, y=df[macd_col], name="MACD",
                             line=dict(color="#00D4AA", width=1.5)), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df[macds_col], name="Signal",
                             line=dict(color="#FF8C42", width=1.5)), row=3, col=1)
    colors = ["#00D4AA" if v >= 0 else "#FF4B4B" for v in df[macdh_col].fillna(0)]
    fig.add_trace(go.Bar(x=df.index, y=df[macdh_col], name="Histogram",
                         marker_color=colors, opacity=0.7), row=3, col=1)

fig.update_layout(
    height=700, xaxis_rangeslider_visible=False,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color="#FAFAFA", margin=dict(t=40, b=20),
)
fig.update_xaxes(gridcolor="#2A2D3A")
fig.update_yaxes(gridcolor="#2A2D3A")

st.plotly_chart(fig, use_container_width=True, config={"responsive": True})

st.divider()
st.subheader("Signal Summary")

rsi_val = df["RSI_14"].dropna().iloc[-1] if "RSI_14" in df else None
sma50 = df["SMA_50"].dropna().iloc[-1] if "SMA_50" in df else None
sma200 = df["SMA_200"].dropna().iloc[-1] if "SMA_200" in df else None
last_close = df["Close"].iloc[-1]
macdh = df[macdh_col].dropna().iloc[-1] if macdh_col else None

signals_data = []
if sma50 is not None and sma200 is not None:
    verdict = "Bullish" if sma50 > sma200 else "Bearish"
    signals_data.append({"Indicator": "Golden/Death Cross", "Value": f"SMA50={sma50:.2f}, SMA200={sma200:.2f}", "Signal": verdict})
if rsi_val is not None:
    if rsi_val < 30:
        verdict = "Bullish (Oversold)"
    elif rsi_val > 70:
        verdict = "Bearish (Overbought)"
    else:
        verdict = "Neutral"
    signals_data.append({"Indicator": "RSI (14)", "Value": f"{rsi_val:.1f}", "Signal": verdict})
if macdh is not None:
    verdict = "Bullish" if macdh > 0 else "Bearish"
    signals_data.append({"Indicator": "MACD Histogram", "Value": f"{macdh:.4f}", "Signal": verdict})
if bbu_col and bbl_col:
    bb_pct = (last_close - df[bbl_col].iloc[-1]) / (df[bbu_col].iloc[-1] - df[bbl_col].iloc[-1])
    if bb_pct < 0.2:
        verdict = "Bullish (Near Lower Band)"
    elif bb_pct > 0.8:
        verdict = "Bearish (Near Upper Band)"
    else:
        verdict = "Neutral"
    signals_data.append({"Indicator": "Bollinger Bands", "Value": f"{bb_pct*100:.0f}%ile", "Signal": verdict})

if signals_data:
    st.dataframe(pd.DataFrame(signals_data), use_container_width=True, hide_index=True)
