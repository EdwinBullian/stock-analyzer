import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from data.fetcher import DataFetcher
from analysis.fundamentals import FundamentalAnalyzer
from analysis.technicals import TechnicalAnalyzer
from analysis.signal import SignalAggregator
from options.monte_carlo import MonteCarlo

st.set_page_config(
    page_title="Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

fetcher = DataFetcher()
fund_analyzer = FundamentalAnalyzer()
tech_analyzer = TechnicalAnalyzer()
aggregator = SignalAggregator()
mc = MonteCarlo(n_paths=10_000)


def color_for_label(label: str) -> str:
    return {
        "Strong Buy": "#00D4AA",
        "Buy": "#7FEBA2",
        "Hold": "#FFD700",
        "Sell": "#FF8C42",
        "Strong Sell": "#FF4B4B",
    }.get(label, "#FFFFFF")


def gauge_chart(score: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": title, "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#00D4AA"},
            "steps": [
                {"range": [0, 20], "color": "#FF4B4B"},
                {"range": [20, 40], "color": "#FF8C42"},
                {"range": [40, 60], "color": "#FFD700"},
                {"range": [60, 80], "color": "#7FEBA2"},
                {"range": [80, 100], "color": "#00D4AA"},
            ],
        },
        number={"font": {"size": 28}},
    ))
    fig.update_layout(height=200, margin=dict(t=40, b=0, l=20, r=20),
                      paper_bgcolor="rgba(0,0,0,0)", font_color="#FAFAFA")
    return fig


with st.sidebar:
    st.title("Stock Analyzer")
    ticker = st.text_input("Ticker Symbol", value="AAPL", max_chars=10).upper().strip()
    analyze_btn = st.button("Analyze", type="primary", use_container_width=True)
    st.divider()
    st.caption("Data: Yahoo Finance · FRED · FMP")
    st.caption("Models: Black-Scholes · Monte Carlo · Binomial")

if not ticker or not analyze_btn:
    st.title("Stock Analyzer")
    st.markdown("Enter a ticker symbol in the sidebar and click **Analyze** to get started.")
    st.stop()

with st.spinner(f"Loading data for {ticker}..."):
    price_history = fetcher.get_price_history(ticker, period="1y")
    current_price = fetcher.get_current_price(ticker)
    fundamentals = fetcher.get_fundamentals(ticker)
    risk_free = fetcher.get_risk_free_rate()

if price_history is None:
    st.error(f"Could not find ticker **{ticker}**. Check the symbol and try again.")
    st.stop()

st.session_state["ticker"] = ticker
st.session_state["price_history"] = price_history
st.session_state["current_price"] = current_price
st.session_state["fundamentals"] = fundamentals
st.session_state["risk_free"] = risk_free

fund_score, fund_breakdown = fund_analyzer.score(fundamentals or {})
tech_score, tech_breakdown = tech_analyzer.score(price_history)

hist_vol = float(price_history["Close"].pct_change().dropna().std() * np.sqrt(252))
mc_result = mc.forecast_price(S=current_price, r=risk_free, sigma=hist_vol, q=0.0, days=30)
mc_score = aggregator.mc_outlook_to_score(current_price, mc_result["p50"])

options_chain = fetcher.get_options_chain(ticker)
if options_chain:
    calls_vol = options_chain["calls"]["volume"].fillna(0).sum()
    puts_vol = options_chain["puts"]["volume"].fillna(0).sum()
    pcr = puts_vol / calls_vol if calls_vol > 0 else 1.0
    iv_pct = 50.0
    opts_score = aggregator.options_sentiment_to_score(pcr, iv_pct)
else:
    opts_score = 50.0

signal = aggregator.aggregate(fund_score, tech_score, opts_score, mc_score)
label_color = color_for_label(signal["label"])

name = (fundamentals or {}).get("name", ticker)
st.title(f"{name} ({ticker})")

prev_close = float(price_history["Close"].iloc[-2]) if len(price_history) > 1 else current_price
day_change = current_price - prev_close
day_pct = day_change / prev_close * 100
arrow = "▲" if day_change >= 0 else "▼"

col1, col2, col3, col4 = st.columns(4)
col1.metric("Price", f"${current_price:.2f}", f"{arrow} {abs(day_pct):.2f}%")
col2.metric("52W High", f"${(fundamentals or {}).get('52w_high', 'N/A')}")
col3.metric("52W Low", f"${(fundamentals or {}).get('52w_low', 'N/A')}")
col4.metric("Risk-Free Rate", f"{risk_free*100:.2f}%")

st.divider()
sig_col1, sig_col2 = st.columns([1, 3])
with sig_col1:
    st.markdown(
        f"""<div style='background:{label_color}22; border:2px solid {label_color};
        border-radius:12px; padding:24px; text-align:center;'>
        <div style='font-size:36px; font-weight:700; color:{label_color};'>
        {signal["label"]}</div>
        <div style='font-size:18px; color:#FAFAFA;'>Score: {signal["score"]}/100</div>
        <div style='font-size:14px; color:#AAAAAA;'>Confidence: {signal["confidence"]}%</div>
        </div>""",
        unsafe_allow_html=True
    )
with sig_col2:
    g1, g2, g3, g4 = st.columns(4)
    g1.plotly_chart(gauge_chart(fund_score, "Fundamental"), use_container_width=True)
    g2.plotly_chart(gauge_chart(tech_score, "Technical"), use_container_width=True)
    g3.plotly_chart(gauge_chart(opts_score, "Options Sentiment"), use_container_width=True)
    g4.plotly_chart(gauge_chart(mc_score, "MC Outlook"), use_container_width=True)

st.divider()
st.subheader("Price History")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.75, 0.25], vertical_spacing=0.03)

fig.add_trace(go.Candlestick(
    x=price_history.index,
    open=price_history["Open"], high=price_history["High"],
    low=price_history["Low"], close=price_history["Close"],
    name="Price", increasing_line_color="#00D4AA", decreasing_line_color="#FF4B4B",
), row=1, col=1)

fig.add_trace(go.Bar(
    x=price_history.index, y=price_history["Volume"],
    name="Volume", marker_color="#444466",
), row=2, col=1)

fig.update_layout(
    height=500, xaxis_rangeslider_visible=False,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color="#FAFAFA", margin=dict(t=20, b=20),
    legend=dict(orientation="h"),
)
fig.update_xaxes(gridcolor="#2A2D3A", showgrid=True)
fig.update_yaxes(gridcolor="#2A2D3A", showgrid=True)

st.plotly_chart(fig, use_container_width=True, config={"responsive": True})
