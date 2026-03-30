# Stock Analyzer

Interactive stock analysis dashboard with fundamental analysis, technical indicators,
Monte Carlo price forecasting, and three-model options pricing.

## Features
- **Overview**: Composite long/short signal with confidence score
- **Fundamentals**: Ratio analysis, scoring, and DCF intrinsic value estimate
- **Technicals**: Interactive chart with RSI, MACD, Bollinger Bands
- **Options Lab**: Black-Scholes / Monte Carlo / Binomial Tree pricing with Greeks and IV surface
- **Predictions**: Monte Carlo fan chart with probability cones over 30/60/90 days

## Setup

1. Get free API keys:
   - FRED: https://fred.stlouisfed.org/docs/api/api_key.html
   - FMP: https://site.financialmodelingprep.com/developer/docs

2. Create `.env` file:
   ```
   FRED_API_KEY=your_key
   FMP_API_KEY=your_key
   ```

3. Install and run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Deploy to Streamlit Cloud
1. Push to GitHub
2. Connect at share.streamlit.io
3. Add FRED_API_KEY and FMP_API_KEY to Streamlit Cloud secrets
