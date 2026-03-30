import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from datetime import datetime
from data.fetcher import DataFetcher
from options.black_scholes import BlackScholes
from options.monte_carlo import MonteCarlo
from options.binomial import BinomialTree

st.set_page_config(page_title="Options Lab", page_icon="⚗️", layout="wide")

fetcher = DataFetcher()
bs_model = BlackScholes()
mc_model = MonteCarlo(n_paths=10_000, seed=42)
bt_model = BinomialTree(n_steps=100)

ticker = st.session_state.get("ticker")
current_price = st.session_state.get("current_price")
risk_free = st.session_state.get("risk_free", 0.05)
fundamentals = st.session_state.get("fundamentals", {}) or {}

if not ticker or not current_price:
    st.warning("Go to the Overview page, enter a ticker, and click Analyze first.")
    st.stop()

st.title(f"Options Lab — {ticker}")

chain_data = fetcher.get_options_chain(ticker)
if not chain_data:
    st.error(f"No options chain available for {ticker}.")
    st.stop()

with st.sidebar:
    st.subheader("Option Parameters")
    model = st.radio("Pricing Model", ["Black-Scholes", "Monte Carlo", "Binomial Tree"])
    flag = st.radio("Option Type", ["Call", "Put"]).lower()[0]
    option_style = "european"
    if model == "Binomial Tree":
        option_style = st.radio("Exercise Style", ["European", "American"]).lower()

    expiry = st.selectbox("Expiration", chain_data["expirations"])
    chain = fetcher.get_options_for_expiry(ticker, expiry)
    option_df = chain["calls"] if flag == 'c' else chain["puts"]
    strikes = sorted(option_df["strike"].dropna().tolist())
    default_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - current_price))
    strike = st.selectbox("Strike Price", strikes, index=default_idx)

    expiry_date = datetime.strptime(expiry, "%Y-%m-%d")
    T = max((expiry_date - datetime.now()).days / 365, 0.001)
    st.metric("Time to Expiry", f"{(expiry_date - datetime.now()).days} days")

    row = option_df[option_df["strike"] == strike]
    market_iv = float(row["impliedVolatility"].iloc[0]) if not row.empty and row["impliedVolatility"].notna().any() else 0.25
    sigma = st.slider("Volatility (σ)", 0.05, 1.50, float(round(market_iv, 2)), step=0.01)
    r = st.slider("Risk-Free Rate", 0.0, 0.15, float(round(risk_free, 4)), step=0.001, format="%.3f")
    q = st.slider("Dividend Yield (q)", 0.0, 0.10, float(fundamentals.get("dividend_yield", 0.0) or 0.0), step=0.001)

params = dict(S=current_price, K=strike, T=T, r=r, sigma=sigma, q=q, flag=flag)

try:
    if model == "Black-Scholes":
        price = bs_model.price(**params)
        greeks = bs_model.greeks(**params)
    elif model == "Monte Carlo":
        price = mc_model.price(**params)
        greeks = mc_model.greeks(**params)
    else:
        price = bt_model.price(**params, option_type=option_style)
        greeks = bs_model.greeks(**params)
    error = None
except Exception as e:
    price, greeks, error = None, {}, str(e)

market_price = float(row["lastPrice"].iloc[0]) if not row.empty and row["lastPrice"].notna().any() else None
bid = float(row["bid"].iloc[0]) if not row.empty and "bid" in row and row["bid"].notna().any() else None
ask = float(row["ask"].iloc[0]) if not row.empty and "ask" in row and row["ask"].notna().any() else None

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader(f"{model} Price")
    if error:
        st.error(f"Pricing error: {error}")
    elif price is not None:
        st.metric("Model Price", f"${price:.4f}")
        if market_price:
            diff = price - market_price
            st.metric("Market Price", f"${market_price:.4f}", delta=f"{diff:+.4f} vs model")
        if bid and ask:
            st.metric("Bid / Ask", f"${bid:.2f} / ${ask:.2f}")
    st.divider()
    st.subheader("Greeks")
    if greeks:
        st.metric("Delta (Δ)", f"{greeks.get('delta', 0):.4f}")
        st.metric("Gamma (Γ)", f"{greeks.get('gamma', 0):.6f}")
        st.metric("Theta (Θ)", f"{greeks.get('theta', 0):.4f} /day")
        st.metric("Vega (ν)", f"{greeks.get('vega', 0):.4f} /1%σ")
        st.metric("Rho (ρ)", f"{greeks.get('rho', 0):.4f} /1%r")

with col2:
    st.subheader("Model Comparison")
    try:
        bs_p = bs_model.price(**params)
        mc_p = mc_model.price(**params)
        bt_p = bt_model.price(**params, option_type='european')
        comp_data = {
            "Model": ["Black-Scholes", "Monte Carlo (10k paths)", "Binomial Tree (100 steps)"],
            "Price": [f"${bs_p:.4f}", f"${mc_p:.4f}", f"${bt_p:.4f}"],
            "vs Market": [
                f"{bs_p - market_price:+.4f}" if market_price else "N/A",
                f"{mc_p - market_price:+.4f}" if market_price else "N/A",
                f"{bt_p - market_price:+.4f}" if market_price else "N/A",
            ]
        }
        st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)
    except Exception as e:
        st.warning(f"Could not compute all models: {e}")

    st.subheader("Payoff at Expiry")
    spot_range = np.linspace(strike * 0.5, strike * 1.5, 200)
    if flag == 'c':
        payoff = np.maximum(spot_range - strike, 0) - (price or 0)
    else:
        payoff = np.maximum(strike - spot_range, 0) - (price or 0)

    fig_payoff = go.Figure()
    fig_payoff.add_trace(go.Scatter(
        x=spot_range, y=payoff, mode="lines",
        line=dict(color="#00D4AA", width=2), name="P&L at Expiry",
        fill="tozeroy", fillcolor="rgba(0,212,170,0.08)"
    ))
    fig_payoff.add_hline(y=0, line_color="#FFFFFF", line_width=1)
    fig_payoff.add_vline(x=current_price, line_dash="dot", line_color="#FFD700",
                         annotation_text=f"Current ${current_price:.2f}")
    fig_payoff.update_layout(
        height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#FAFAFA", margin=dict(t=20, b=20),
        xaxis_title="Stock Price at Expiry", yaxis_title="P&L ($)",
    )
    fig_payoff.update_xaxes(gridcolor="#2A2D3A")
    fig_payoff.update_yaxes(gridcolor="#2A2D3A")
    st.plotly_chart(fig_payoff, use_container_width=True, config={"responsive": True})

st.divider()
st.subheader("Implied Volatility Surface")

with st.spinner("Building IV surface..."):
    try:
        iv_data = []
        for exp in chain_data["expirations"][:6]:
            exp_chain = fetcher.get_options_for_expiry(ticker, exp)
            if not exp_chain:
                continue
            exp_df = exp_chain["calls"] if flag == 'c' else exp_chain["puts"]
            T_exp = max((datetime.strptime(exp, "%Y-%m-%d") - datetime.now()).days / 365, 0.001)
            for _, row_iv in exp_df.iterrows():
                iv_val = row_iv.get("impliedVolatility")
                if iv_val and iv_val > 0.01 and iv_val < 3.0:
                    iv_data.append({"expiry": exp, "T": T_exp, "strike": row_iv["strike"], "iv": float(iv_val)})

        if len(iv_data) > 10:
            iv_df = pd.DataFrame(iv_data)
            fig_iv = go.Figure(data=go.Scatter3d(
                x=iv_df["strike"], y=iv_df["T"] * 365, z=iv_df["iv"] * 100,
                mode="markers",
                marker=dict(size=3, color=iv_df["iv"] * 100, colorscale="Viridis", colorbar=dict(title="IV %")),
            ))
            fig_iv.update_layout(
                height=450, paper_bgcolor="rgba(0,0,0,0)",
                font_color="#FAFAFA", margin=dict(t=20, b=20),
                scene=dict(xaxis_title="Strike", yaxis_title="Days to Expiry", zaxis_title="IV (%)", bgcolor="rgba(0,0,0,0)")
            )
            st.plotly_chart(fig_iv, use_container_width=True, config={"responsive": True})
        else:
            st.info("Not enough options data to build IV surface.")
    except Exception as e:
        st.warning(f"Could not build IV surface: {e}")
