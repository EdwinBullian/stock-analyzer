# Stock Analyzer — Design Spec
**Date:** 2026-03-29
**Status:** Approved

---

## Overview

An interactive stock analysis dashboard accessible from any device (Windows PC, MacBook, phone) that combines fundamental analysis, technical analysis, stock price predictions, and options pricing across three models (Black-Scholes, Monte Carlo, Binomial Tree) into a single actionable long/short recommendation engine.

---

## Goals

- Input any ticker and immediately see whether it is a strong long, long, hold, short, or strong short
- Price real options contracts using all three models side-by-side so you can compare them
- Use Monte Carlo simulation to forecast stock price distribution over 30/60/90 days
- Accessible from any device without installing anything — hosted on Streamlit Cloud

---

## Non-Goals

- Real-time sub-second streaming (15-min delayed data is fine)
- Portfolio management or trade execution
- Crypto or forex (equities only for v1)
- User authentication / multi-user accounts

---

## Tech Stack

| Layer | Choice | Reason |
|-------|--------|--------|
| Dashboard | Streamlit | Python-only, free cloud hosting, cross-device |
| Charts | Plotly | Candlestick, fan charts, 3D IV surface |
| Primary data | yfinance | Free, options + price + fundamentals in one lib |
| Risk-free rate | FRED (`fredapi`) | Official source, authoritative for option pricing |
| Financials | FMP (`fmpsdk`) | SEC EDGAR quality, 250 req/day free |
| Option pricing | `py_vollib` + NumPy | Black-Scholes + Monte Carlo + Binomial |
| Technical indicators | `pandas-ta` | 130+ indicators, works cleanly on Windows |
| Deployment | Streamlit Cloud | Free, one-click deploy from GitHub, public URL |

---

## Architecture

The app is divided into four independent modules that all feed a central Signal Aggregator:

```
┌─────────────┐  ┌──────────────┐  ┌─────────────────┐  ┌──────────────┐
│  Data       │  │ Fundamental  │  │   Technical     │  │   Options    │
│  Engine     │→ │  Analysis    │  │   Analysis      │  │   Pricing    │
│             │  │  Module      │  │   Module        │  │   Engine     │
└─────────────┘  └──────┬───────┘  └────────┬────────┘  └──────┬───────┘
                        │                   │                   │
                        └───────────────────┼───────────────────┘
                                            ▼
                                  ┌─────────────────┐
                                  │ Signal          │
                                  │ Aggregator      │
                                  │ (Long/Short rec)│
                                  └─────────────────┘
```

### Data Engine (`data/`)
- `fetcher.py` — wraps yfinance, FMP, FRED with a unified interface
- `cache.py` — file-based cache (JSON/parquet) to avoid re-fetching on every refresh
- Cache TTL: 15 minutes for prices, 24 hours for fundamentals, 1 hour for risk-free rate
- Returns standard data types: `pd.DataFrame` for OHLCV, `dict` for fundamentals, `float` for risk-free rate

### Fundamental Analysis Module (`analysis/fundamentals.py`)
Computes from financial statements pulled via FMP:
- Valuation: P/E, P/B, EV/EBITDA, P/S
- Profitability: ROE, ROA, net margin, gross margin
- Growth: revenue YoY, EPS YoY
- Health: debt-to-equity, current ratio, interest coverage
- Each metric scored 0–10 vs sector median (overvalued = low score, undervalued = high score)
- Weighted composite → **Fundamental Score (0–100)**

### Technical Analysis Module (`analysis/technicals.py`)
Uses `pandas-ta` on OHLCV history:
- Trend: 50/200 SMA crossover, EMA slope
- Momentum: RSI(14), MACD signal line crossover
- Volatility: Bollinger Band position, ATR
- Volume: OBV direction, volume vs 20-day average
- Each signal: bullish (+1), neutral (0), bearish (-1)
- Sum normalized → **Technical Score (0–100)**

### Options Pricing Engine (`options/`)

**Shared inputs for all three models:**
- `S` — current stock price (yfinance)
- `K` — strike price (user-selected from options chain)
- `T` — time to expiry in years (computed from selected expiration)
- `r` — risk-free rate (FRED `DGS1`, 1-year Treasury)
- `σ` — volatility (implied volatility from market, or historical if IV unavailable)
- `q` — dividend yield (yfinance)

**Black-Scholes** (`options/black_scholes.py`)
- Library: `py_vollib` (`py_vollib.black_scholes.black_scholes`)
- Analytical closed-form solution
- Greeks: delta, gamma, theta, vega, rho via `py_vollib.black_scholes.greeks.analytical`
- Implied volatility solver: `py_vollib.black_scholes.implied_volatility`
- Only valid for European options

**Monte Carlo** (`options/monte_carlo.py`)
- Pure NumPy, no external pricing library
- Simulates 10,000 GBM paths: `S_T = S * exp((r - q - 0.5σ²)T + σ√T * Z)` where Z ~ N(0,1)
- Option price = `exp(-rT) * mean(payoff(S_T))`
- Also used for stock price forecasting (not just option pricing): run paths forward 30/60/90 days, output 10th/50th/90th percentile price cones
- Numerical Greeks via finite difference (bump-and-reprice)

**Binomial Tree** (`options/binomial.py`)
- Custom NumPy implementation (Cox-Ross-Rubinstein model)
- Up factor: `u = exp(σ√Δt)`, down factor: `d = 1/u`
- Risk-neutral probability: `p = (exp((r-q)Δt) - d) / (u - d)`
- Supports both European and American options (early exercise check at each node)
- Number of steps: 100 (configurable via slider)
- Returns tree array for optional visualization

**Options Sentiment** (from yfinance options chain)
- Put/Call ratio (volume and open interest)
- IV percentile vs 52-week IV range
- Unusual options activity flag (volume > 2× open interest)
- Combined → **Options Sentiment Score (0–100)**

### Signal Aggregator (`analysis/signal.py`)
Weights:
| Signal | Weight |
|--------|--------|
| Fundamental Score | 35% |
| Technical Score | 35% |
| Options Sentiment | 15% |
| Monte Carlo Outlook | 15% |

Monte Carlo Outlook: bullish if median 30-day path > current price + 2%, bearish if < current price - 2%, else neutral. Scaled 0–100.

Final composite score → recommendation:
| Score | Recommendation |
|-------|---------------|
| 80–100 | Strong Buy |
| 60–79 | Buy |
| 40–59 | Hold |
| 20–39 | Sell |
| 0–19 | Strong Sell |

Confidence = standard deviation of the four sub-scores (low spread = high confidence).

---

## Dashboard Pages

### Page 1 — Overview (`pages/1_Overview.py`)
- Ticker search input at the top
- Current price, 1-day change, 52-week high/low
- Candlestick chart (1Y default, time range selector)
- **Big composite signal card** — Strong Buy/Buy/Hold/Sell/Strong Sell with confidence %
- Four score gauges: Fundamental / Technical / Options Sentiment / MC Outlook

### Page 2 — Fundamentals (`pages/2_Fundamentals.py`)
- Key ratios table with color-coded scoring (green = favorable, red = unfavorable)
- Revenue and EPS growth bar charts (last 4 quarters + annual)
- Simple DCF intrinsic value estimate with upside/downside vs current price
- Financial statements (income statement, balance sheet) in collapsible sections

### Page 3 — Technicals (`pages/3_Technicals.py`)
- Candlestick chart with toggleable overlays: SMA50, SMA200, Bollinger Bands
- RSI panel below chart (overbought/oversold lines at 70/30)
- MACD panel (signal line + histogram)
- Signal summary table: each indicator's current state + bullish/bearish verdict

### Page 4 — Options Lab (`pages/4_Options_Lab.py`)
- Options chain browser (expiration date selector, calls/puts toggle)
- Model selector: radio button — Black-Scholes | Monte Carlo | Binomial Tree
- Parameter inputs: strike (auto-populated from chain), time to expiry (auto), volatility (editable), risk-free rate (auto from FRED, editable override)
- Side-by-side model price comparison table when all three are run
- Greeks display: delta, gamma, theta, vega, rho
- Option payoff diagram at expiry (Plotly line chart)
- IV surface heatmap (strike × expiry × IV) — 3D or 2D heatmap

### Page 5 — Predictions (`pages/5_Predictions.py`)
- Monte Carlo fan chart: 100 sample paths + 10th/50th/90th percentile cones for 30/60/90 days
- Probability table: P(price > X), P(price < X) at 30/60/90 days
- Simulation controls: number of paths (1k/10k/50k), volatility model (historical/implied), confidence interval selector

---

## Project Structure

```
stock-analyzer/
├── app.py                    # Streamlit entry point (Overview page)
├── pages/
│   ├── 2_Fundamentals.py
│   ├── 3_Technicals.py
│   ├── 4_Options_Lab.py
│   └── 5_Predictions.py
├── data/
│   ├── fetcher.py            # yfinance, FMP, FRED unified interface
│   └── cache.py              # file-based cache
├── analysis/
│   ├── fundamentals.py       # ratio computation + scoring
│   ├── technicals.py         # indicator signals + scoring
│   └── signal.py             # aggregator + recommendation
├── options/
│   ├── black_scholes.py      # py_vollib wrapper
│   ├── monte_carlo.py        # NumPy GBM simulation
│   └── binomial.py           # CRR binomial tree
├── requirements.txt
├── .env.example              # FRED_API_KEY, FMP_API_KEY placeholders
└── docs/
    └── superpowers/specs/
        └── 2026-03-29-stock-analyzer-design.md
```

---

## Error Handling

- **API failures**: All fetchers return `None` on failure; UI shows "Data unavailable" per section rather than crashing
- **Invalid tickers**: yfinance returns empty DataFrame; caught and shown as user-facing error message
- **Missing options data**: If no options chain exists for a ticker, Options Lab shows a notice
- **Model edge cases**: Black-Scholes guards against `T=0` (expired options), `σ=0` (zero volatility); both raise descriptive errors caught by the UI

---

## Deployment

1. Push to GitHub repo (`stock-analyzer`)
2. Connect to Streamlit Cloud at share.streamlit.io
3. Set secrets: `FRED_API_KEY`, `FMP_API_KEY` in Streamlit Cloud secrets manager
4. App live at `https://eddies-stock-analyzer.streamlit.app` (or similar)
5. Accessible from any browser — phone, MacBook, PC

---

## Dependencies

```
yfinance>=0.2.40
fredapi>=0.5.2
fmpsdk>=0.1.0
streamlit>=1.32.0
plotly>=5.20.0
pandas>=2.0.0
numpy>=1.26.0
scipy>=1.12.0
py_vollib>=1.0.1
pandas-ta>=0.3.14b
python-dotenv>=1.0.0
requests>=2.31.0
```
