import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from data.fetcher import DataFetcher
from analysis.fundamentals import FundamentalAnalyzer, score_metric

st.set_page_config(page_title="Fundamentals", page_icon="📊", layout="wide")

fetcher = DataFetcher()
analyzer = FundamentalAnalyzer()

ticker = st.session_state.get("ticker")
fundamentals = st.session_state.get("fundamentals")

if not ticker or not fundamentals:
    st.warning("Go to the Overview page, enter a ticker, and click Analyze first.")
    st.stop()

st.title(f"Fundamentals — {ticker}")

score, breakdown = analyzer.score(fundamentals)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Overall", f"{score}/100")
col2.metric("Valuation", f"{breakdown['valuation']}/100")
col3.metric("Profitability", f"{breakdown['profitability']}/100")
col4.metric("Growth", f"{breakdown['growth']}/100")
col5.metric("Health", f"{breakdown['health']}/100")

st.divider()
st.subheader("Key Ratios")

ratio_rows = [
    ("P/E Ratio", fundamentals.get("pe_ratio"), True, 5, 60, "Lower is more attractively valued"),
    ("P/B Ratio", fundamentals.get("pb_ratio"), True, 0.5, 15, "Lower = more book value"),
    ("P/S Ratio", fundamentals.get("ps_ratio"), True, 0.5, 20, "Lower = cheaper on sales"),
    ("EV/EBITDA", fundamentals.get("ev_ebitda"), True, 4, 40, "Lower = better enterprise value"),
    ("ROE", fundamentals.get("roe"), False, -0.2, 0.6, "Higher = better return on equity"),
    ("ROA", fundamentals.get("roa"), False, -0.1, 0.3, "Higher = better return on assets"),
    ("Gross Margin", fundamentals.get("gross_margin"), False, 0, 0.8, "Higher is better"),
    ("Net Margin", fundamentals.get("net_margin"), False, -0.2, 0.4, "Higher is better"),
    ("Revenue Growth", fundamentals.get("revenue_growth"), False, -0.3, 0.4, "Higher is better"),
    ("Earnings Growth", fundamentals.get("earnings_growth"), False, -0.5, 0.5, "Higher is better"),
    ("Debt/Equity", fundamentals.get("debt_to_equity"), True, 0, 300, "Lower = less leverage"),
    ("Current Ratio", fundamentals.get("current_ratio"), False, 0.5, 3.0, "Higher = more liquid"),
]

table_data = []
for name, value, low_good, mn, mx, note in ratio_rows:
    s = score_metric(value, low_good, mn, mx)
    if value is None:
        display = "N/A"
    elif name in ("ROE", "ROA", "Gross Margin", "Net Margin", "Revenue Growth", "Earnings Growth"):
        display = f"{value * 100:.1f}%"
    elif name == "Debt/Equity":
        display = f"{value:.1f}%"
    else:
        display = f"{value:.2f}"
    table_data.append({"Metric": name, "Value": display, "Score": f"{s:.0f}/100", "Note": note})

df_ratios = pd.DataFrame(table_data)
st.dataframe(df_ratios, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Intrinsic Value Estimate (Simplified DCF)")

eps = fundamentals.get("eps")
growth = fundamentals.get("earnings_growth") or 0.07
current_price = st.session_state.get("current_price", 0)
risk_free = st.session_state.get("risk_free", 0.05)

if eps and eps > 0:
    wacc = risk_free + 0.05
    terminal_growth = 0.03
    years = 10
    discount_rate = wacc

    dcf_value = 0
    e = eps
    for y in range(1, years + 1):
        e *= (1 + growth * max(0, 1 - y * 0.06))
        dcf_value += e / (1 + discount_rate) ** y

    terminal_value = e * (1 + terminal_growth) / (discount_rate - terminal_growth)
    terminal_pv = terminal_value / (1 + discount_rate) ** years
    dcf_value += terminal_pv

    upside = (dcf_value - current_price) / current_price * 100

    dcf_col1, dcf_col2, dcf_col3 = st.columns(3)
    dcf_col1.metric("DCF Fair Value", f"${dcf_value:.2f}")
    dcf_col2.metric("Current Price", f"${current_price:.2f}")
    dcf_col3.metric("Upside / Downside", f"{upside:+.1f}%",
                    delta_color="normal" if upside >= 0 else "inverse")
    st.caption(f"Assumptions: EPS ${eps:.2f}, growth rate {growth*100:.1f}% (fading), WACC {wacc*100:.1f}%, terminal growth {terminal_growth*100:.1f}%")
else:
    st.info("DCF estimate unavailable (negative or missing EPS).")
