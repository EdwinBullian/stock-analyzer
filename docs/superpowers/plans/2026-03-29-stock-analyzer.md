# Stock Analyzer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a cross-device stock analysis dashboard with fundamental/technical analysis, Monte Carlo price forecasting, and three-model options pricing (Black-Scholes, Monte Carlo, Binomial Tree).

**Architecture:** Streamlit multi-page app with four independent Python modules (data, fundamentals, technicals, options) feeding a signal aggregator that produces a Long/Short recommendation. All business logic is isolated from the UI layer and fully unit-tested.

**Tech Stack:** Python 3.11+, Streamlit, Plotly, yfinance, fredapi, fmpsdk, py_vollib, pandas-ta, NumPy, pytest

---

## File Map

```
stock-analyzer/
├── app.py                          # Page 1 - Overview (Streamlit entry point)
├── pages/
│   ├── 2_Fundamentals.py           # Page 2 - Fundamental analysis
│   ├── 3_Technicals.py             # Page 3 - Technical analysis
│   ├── 4_Options_Lab.py            # Page 4 - Options pricing engine
│   └── 5_Predictions.py            # Page 5 - Monte Carlo forecasting
├── data/
│   ├── __init__.py
│   ├── fetcher.py                  # Unified data interface (yfinance, FRED, FMP)
│   └── cache.py                    # File-based TTL cache
├── analysis/
│   ├── __init__.py
│   ├── fundamentals.py             # Ratio computation + 0-100 score
│   ├── technicals.py               # pandas-ta signals + 0-100 score
│   └── signal.py                   # Weighted aggregator → recommendation
├── options/
│   ├── __init__.py
│   ├── black_scholes.py            # py_vollib wrapper + Greeks
│   ├── monte_carlo.py              # NumPy GBM — options pricing + price forecasting
│   └── binomial.py                 # CRR binomial tree (European + American)
├── tests/
│   ├── __init__.py
│   ├── test_cache.py
│   ├── test_fetcher.py
│   ├── test_fundamentals.py
│   ├── test_technicals.py
│   ├── test_black_scholes.py
│   ├── test_monte_carlo.py
│   ├── test_binomial.py
│   └── test_signal.py
├── .streamlit/
│   ├── config.toml                 # Theme + layout settings
│   └── secrets.toml.example        # Secret keys template (not committed)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `.streamlit/config.toml`
- Create: `data/__init__.py`, `analysis/__init__.py`, `options/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: Create the project folder structure**

```bash
cd "C:/Users/edwin/OneDrive/Desktop/Claude/Coding/stock-analyzer"
mkdir -p pages data analysis options tests .streamlit
touch data/__init__.py analysis/__init__.py options/__init__.py tests/__init__.py
```

- [ ] **Step 2: Create requirements.txt**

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
pandas_ta>=0.3.14b
python-dotenv>=1.0.0
requests>=2.31.0
pytest>=8.0.0
pytest-mock>=3.12.0
```

- [ ] **Step 3: Create .env.example**

```
FRED_API_KEY=your_fred_api_key_here
FMP_API_KEY=your_fmp_api_key_here
```

Get FRED key free at: https://fred.stlouisfed.org/docs/api/api_key.html
Get FMP key free at: https://site.financialmodelingprep.com/developer/docs

- [ ] **Step 4: Create .gitignore**

```
.env
.streamlit/secrets.toml
__pycache__/
*.pyc
.pytest_cache/
.cache/
*.parquet
*.json.cache
.DS_Store
```

- [ ] **Step 5: Create .streamlit/config.toml**

```toml
[theme]
primaryColor = "#00D4AA"
backgroundColor = "#0E1117"
secondaryBackgroundColor = "#1A1F2E"
textColor = "#FAFAFA"
font = "sans serif"

[server]
headless = true
port = 8501

[browser]
gatherUsageStats = false
```

- [ ] **Step 6: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: All packages install without error. py_vollib may show a deprecation warning about `pkg_resources` — this is harmless.

- [ ] **Step 7: Commit**

```bash
git init
git add .
git commit -m "chore: project scaffold and dependencies"
```

---

## Task 2: Cache Module

**Files:**
- Create: `data/cache.py`
- Create: `tests/test_cache.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_cache.py`:
```python
import time
import pytest
from data.cache import Cache


def test_cache_miss_returns_none(tmp_path):
    cache = Cache(cache_dir=tmp_path)
    assert cache.get("AAPL", "price") is None


def test_cache_hit_returns_data(tmp_path):
    cache = Cache(cache_dir=tmp_path)
    cache.set("AAPL", "price", {"close": 150.0}, ttl_seconds=60)
    result = cache.get("AAPL", "price")
    assert result == {"close": 150.0}


def test_cache_expired_returns_none(tmp_path):
    cache = Cache(cache_dir=tmp_path)
    cache.set("AAPL", "price", {"close": 150.0}, ttl_seconds=1)
    time.sleep(1.1)
    assert cache.get("AAPL", "price") is None


def test_cache_different_keys_isolated(tmp_path):
    cache = Cache(cache_dir=tmp_path)
    cache.set("AAPL", "price", {"close": 150.0}, ttl_seconds=60)
    cache.set("MSFT", "price", {"close": 300.0}, ttl_seconds=60)
    assert cache.get("AAPL", "price") == {"close": 150.0}
    assert cache.get("MSFT", "price") == {"close": 300.0}
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd "C:/Users/edwin/OneDrive/Desktop/Claude/Coding/stock-analyzer"
pytest tests/test_cache.py -v
```

Expected: `ModuleNotFoundError: No module named 'data.cache'`

- [ ] **Step 3: Implement cache.py**

`data/cache.py`:
```python
import json
import time
import hashlib
from pathlib import Path


class Cache:
    def __init__(self, cache_dir: str | Path = ".cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, ticker: str, data_type: str) -> Path:
        key = hashlib.md5(f"{ticker}:{data_type}".encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def get(self, ticker: str, data_type: str):
        path = self._path(ticker, data_type)
        if not path.exists():
            return None
        with open(path) as f:
            entry = json.load(f)
        if time.time() > entry["expires_at"]:
            path.unlink(missing_ok=True)
            return None
        return entry["data"]

    def set(self, ticker: str, data_type: str, data, ttl_seconds: int):
        path = self._path(ticker, data_type)
        entry = {"expires_at": time.time() + ttl_seconds, "data": data}
        with open(path, "w") as f:
            json.dump(entry, f)
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_cache.py -v
```

Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add data/cache.py tests/test_cache.py
git commit -m "feat: file-based TTL cache"
```

---

## Task 3: Data Fetcher

**Files:**
- Create: `data/fetcher.py`
- Create: `tests/test_fetcher.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_fetcher.py`:
```python
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from data.fetcher import DataFetcher


@pytest.fixture
def fetcher(tmp_path):
    return DataFetcher(cache_dir=tmp_path)


def test_get_price_history_returns_dataframe(fetcher):
    mock_df = pd.DataFrame({
        "Open": [150.0], "High": [155.0], "Low": [149.0],
        "Close": [153.0], "Volume": [1000000]
    }, index=pd.DatetimeIndex(["2025-01-01"]))
    with patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = mock_df
        result = fetcher.get_price_history("AAPL", period="1y")
    assert isinstance(result, pd.DataFrame)
    assert "Close" in result.columns


def test_get_price_history_invalid_ticker_returns_none(fetcher):
    with patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = pd.DataFrame()
        result = fetcher.get_price_history("INVALIDXXX")
    assert result is None


def test_get_current_price_returns_float(fetcher):
    mock_df = pd.DataFrame({"Close": [153.0]})
    with patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = mock_df
        result = fetcher.get_current_price("AAPL")
    assert isinstance(result, float)
    assert result == 153.0


def test_get_options_chain_returns_dict(fetcher):
    mock_chain = MagicMock()
    mock_chain.calls = pd.DataFrame({"strike": [150.0, 155.0], "impliedVolatility": [0.2, 0.22]})
    mock_chain.puts = pd.DataFrame({"strike": [150.0, 145.0], "impliedVolatility": [0.21, 0.23]})
    with patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.options = ("2025-06-20",)
        mock_ticker.return_value.option_chain.return_value = mock_chain
        result = fetcher.get_options_chain("AAPL")
    assert "expirations" in result
    assert "calls" in result
    assert "puts" in result


def test_get_risk_free_rate_returns_float(fetcher):
    mock_series = MagicMock()
    mock_series.dropna.return_value.iloc.__getitem__.return_value = 5.0
    with patch("fredapi.Fred") as mock_fred:
        mock_fred.return_value.get_series.return_value = mock_series
        result = fetcher.get_risk_free_rate()
    assert isinstance(result, float)


def test_get_risk_free_rate_fallback_on_error(fetcher):
    with patch("fredapi.Fred") as mock_fred:
        mock_fred.return_value.get_series.side_effect = Exception("API error")
        result = fetcher.get_risk_free_rate()
    assert result == 0.05  # fallback to 5%


def test_get_fundamentals_returns_dict(fetcher):
    mock_info = {
        "trailingPE": 28.5, "priceToBook": 3.2, "returnOnEquity": 0.45,
        "revenueGrowth": 0.08, "debtToEquity": 1.2, "marketCap": 2500000000000,
        "grossMargins": 0.44, "profitMargins": 0.25, "currentRatio": 1.1,
        "trailingEps": 6.13, "dividendYield": 0.005, "sector": "Technology",
        "shortName": "Apple Inc."
    }
    with patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.info = mock_info
        result = fetcher.get_fundamentals("AAPL")
    assert result["pe_ratio"] == 28.5
    assert result["sector"] == "Technology"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_fetcher.py -v
```

Expected: `ModuleNotFoundError: No module named 'data.fetcher'`

- [ ] **Step 3: Implement fetcher.py**

`data/fetcher.py`:
```python
import os
from pathlib import Path
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from data.cache import Cache

load_dotenv()

# Cache TTLs in seconds
TTL_PRICE = 900       # 15 minutes
TTL_FUNDAMENTALS = 86400  # 24 hours
TTL_RISK_FREE = 3600  # 1 hour
TTL_OPTIONS = 900     # 15 minutes


class DataFetcher:
    def __init__(self, cache_dir: str | Path = ".cache"):
        self.cache = Cache(cache_dir)
        self._fred = None
        self._fmp_key = os.getenv("FMP_API_KEY", "")
        self._fred_key = os.getenv("FRED_API_KEY", "")

    def _fred_client(self):
        if self._fred is None:
            from fredapi import Fred
            self._fred = Fred(api_key=self._fred_key)
        return self._fred

    def get_price_history(self, ticker: str, period: str = "1y") -> pd.DataFrame | None:
        cached = self.cache.get(ticker, f"price_{period}")
        if cached is not None:
            return pd.DataFrame(cached)

        t = yf.Ticker(ticker)
        df = t.history(period=period)
        if df.empty:
            return None

        self.cache.set(ticker, f"price_{period}", df.reset_index().to_dict(orient="list"), TTL_PRICE)
        return df

    def get_current_price(self, ticker: str) -> float | None:
        df = self.get_price_history(ticker, period="5d")
        if df is None or df.empty:
            return None
        return float(df["Close"].iloc[-1])

    def get_options_chain(self, ticker: str) -> dict | None:
        cached = self.cache.get(ticker, "options")
        if cached is not None:
            return {
                "expirations": cached["expirations"],
                "calls": pd.DataFrame(cached["calls"]),
                "puts": pd.DataFrame(cached["puts"]),
            }

        t = yf.Ticker(ticker)
        expirations = t.options
        if not expirations:
            return None

        chain = t.option_chain(expirations[0])
        result = {
            "expirations": list(expirations),
            "calls": chain.calls,
            "puts": chain.puts,
        }
        self.cache.set(ticker, "options", {
            "expirations": result["expirations"],
            "calls": chain.calls.to_dict(orient="list"),
            "puts": chain.puts.to_dict(orient="list"),
        }, TTL_OPTIONS)
        return result

    def get_options_for_expiry(self, ticker: str, expiry: str) -> dict | None:
        t = yf.Ticker(ticker)
        try:
            chain = t.option_chain(expiry)
            return {"calls": chain.calls, "puts": chain.puts}
        except Exception:
            return None

    def get_risk_free_rate(self) -> float:
        cached = self.cache.get("MARKET", "risk_free_rate")
        if cached is not None:
            return cached

        try:
            fred = self._fred_client()
            series = fred.get_series("DGS1").dropna()
            rate = float(series.iloc[-1]) / 100
            self.cache.set("MARKET", "risk_free_rate", rate, TTL_RISK_FREE)
            return rate
        except Exception:
            return 0.05  # fallback: 5%

    def get_fundamentals(self, ticker: str) -> dict | None:
        cached = self.cache.get(ticker, "fundamentals")
        if cached is not None:
            return cached

        t = yf.Ticker(ticker)
        info = t.info
        if not info or "trailingPE" not in info:
            return None

        data = {
            "name": info.get("shortName", ticker),
            "sector": info.get("sector", "Unknown"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "pb_ratio": info.get("priceToBook"),
            "ps_ratio": info.get("priceToSalesTrailing12Months"),
            "ev_ebitda": info.get("enterpriseToEbitda"),
            "roe": info.get("returnOnEquity"),
            "roa": info.get("returnOnAssets"),
            "gross_margin": info.get("grossMargins"),
            "net_margin": info.get("profitMargins"),
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "debt_to_equity": info.get("debtToEquity"),
            "current_ratio": info.get("currentRatio"),
            "dividend_yield": info.get("dividendYield") or 0.0,
            "eps": info.get("trailingEps"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
        }
        self.cache.set(ticker, "fundamentals", data, TTL_FUNDAMENTALS)
        return data
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_fetcher.py -v
```

Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add data/fetcher.py tests/test_fetcher.py
git commit -m "feat: data fetcher with yfinance, FRED, and caching"
```

---

## Task 4: Fundamental Analysis Module

**Files:**
- Create: `analysis/fundamentals.py`
- Create: `tests/test_fundamentals.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_fundamentals.py`:
```python
import pytest
from analysis.fundamentals import FundamentalAnalyzer, score_metric


def test_score_metric_low_pe_scores_high():
    # Low P/E is good (undervalued) → high score
    assert score_metric(10.0, low_good=True, min_val=5, max_val=50) > 70


def test_score_metric_high_pe_scores_low():
    assert score_metric(45.0, low_good=True, min_val=5, max_val=50) < 30


def test_score_metric_high_roe_scores_high():
    # High ROE is good → high score
    assert score_metric(0.40, low_good=False, min_val=0, max_val=0.5) > 70


def test_score_metric_none_returns_50():
    # None = no data → neutral score
    assert score_metric(None, low_good=True, min_val=5, max_val=50) == 50


def sample_fundamentals():
    return {
        "pe_ratio": 20.0, "pb_ratio": 2.5, "ps_ratio": 3.0, "ev_ebitda": 12.0,
        "roe": 0.30, "roa": 0.15, "gross_margin": 0.45, "net_margin": 0.22,
        "revenue_growth": 0.10, "earnings_growth": 0.12,
        "debt_to_equity": 80.0, "current_ratio": 1.5,
        "sector": "Technology",
    }


def test_score_returns_0_to_100():
    analyzer = FundamentalAnalyzer()
    score, breakdown = analyzer.score(sample_fundamentals())
    assert 0 <= score <= 100


def test_score_returns_breakdown_dict():
    analyzer = FundamentalAnalyzer()
    score, breakdown = analyzer.score(sample_fundamentals())
    assert "valuation" in breakdown
    assert "profitability" in breakdown
    assert "growth" in breakdown
    assert "health" in breakdown


def test_score_empty_fundamentals_returns_50():
    analyzer = FundamentalAnalyzer()
    score, breakdown = analyzer.score({})
    assert score == 50


def test_high_quality_stock_scores_above_60():
    analyzer = FundamentalAnalyzer()
    good = {
        "pe_ratio": 12.0, "pb_ratio": 1.5, "ps_ratio": 1.5, "ev_ebitda": 8.0,
        "roe": 0.45, "roa": 0.20, "gross_margin": 0.55, "net_margin": 0.30,
        "revenue_growth": 0.20, "earnings_growth": 0.25,
        "debt_to_equity": 30.0, "current_ratio": 2.5,
        "sector": "Technology",
    }
    score, _ = analyzer.score(good)
    assert score > 60


def test_distressed_stock_scores_below_40():
    analyzer = FundamentalAnalyzer()
    bad = {
        "pe_ratio": 80.0, "pb_ratio": 10.0, "ps_ratio": 15.0, "ev_ebitda": 40.0,
        "roe": -0.10, "roa": -0.05, "gross_margin": 0.05, "net_margin": -0.15,
        "revenue_growth": -0.20, "earnings_growth": -0.30,
        "debt_to_equity": 500.0, "current_ratio": 0.5,
        "sector": "Technology",
    }
    score, _ = analyzer.score(bad)
    assert score < 40
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_fundamentals.py -v
```

Expected: `ModuleNotFoundError: No module named 'analysis.fundamentals'`

- [ ] **Step 3: Implement fundamentals.py**

`analysis/fundamentals.py`:
```python
from typing import Any


def score_metric(value: Any, low_good: bool, min_val: float, max_val: float) -> float:
    """Score a single metric on a 0-100 scale. low_good=True means lower values are better."""
    if value is None:
        return 50.0
    value = float(value)
    if max_val == min_val:
        return 50.0
    normalized = (value - min_val) / (max_val - min_val)
    normalized = max(0.0, min(1.0, normalized))
    score = (1.0 - normalized) * 100 if low_good else normalized * 100
    return round(score, 1)


class FundamentalAnalyzer:
    def score(self, fundamentals: dict) -> tuple[float, dict]:
        if not fundamentals:
            return 50.0, {"valuation": 50, "profitability": 50, "growth": 50, "health": 50}

        # Valuation (lower is better for all)
        pe = score_metric(fundamentals.get("pe_ratio"), low_good=True, min_val=5, max_val=60)
        pb = score_metric(fundamentals.get("pb_ratio"), low_good=True, min_val=0.5, max_val=15)
        ps = score_metric(fundamentals.get("ps_ratio"), low_good=True, min_val=0.5, max_val=20)
        ev_ebitda = score_metric(fundamentals.get("ev_ebitda"), low_good=True, min_val=4, max_val=40)
        valuation = round((pe + pb + ps + ev_ebitda) / 4, 1)

        # Profitability (higher is better for all)
        roe = score_metric(fundamentals.get("roe"), low_good=False, min_val=-0.2, max_val=0.6)
        roa = score_metric(fundamentals.get("roa"), low_good=False, min_val=-0.1, max_val=0.3)
        gross_m = score_metric(fundamentals.get("gross_margin"), low_good=False, min_val=0, max_val=0.8)
        net_m = score_metric(fundamentals.get("net_margin"), low_good=False, min_val=-0.2, max_val=0.4)
        profitability = round((roe + roa + gross_m + net_m) / 4, 1)

        # Growth (higher is better)
        rev_growth = score_metric(fundamentals.get("revenue_growth"), low_good=False, min_val=-0.3, max_val=0.4)
        earn_growth = score_metric(fundamentals.get("earnings_growth"), low_good=False, min_val=-0.5, max_val=0.5)
        growth = round((rev_growth + earn_growth) / 2, 1)

        # Financial health
        de = score_metric(fundamentals.get("debt_to_equity"), low_good=True, min_val=0, max_val=300)
        cr = score_metric(fundamentals.get("current_ratio"), low_good=False, min_val=0.5, max_val=3.0)
        health = round((de + cr) / 2, 1)

        # Weighted composite
        composite = round(
            valuation * 0.30 +
            profitability * 0.35 +
            growth * 0.20 +
            health * 0.15,
            1
        )

        breakdown = {
            "valuation": valuation,
            "profitability": profitability,
            "growth": growth,
            "health": health,
        }
        return composite, breakdown
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_fundamentals.py -v
```

Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add analysis/fundamentals.py tests/test_fundamentals.py
git commit -m "feat: fundamental analysis scorer"
```

---

## Task 5: Technical Analysis Module

**Files:**
- Create: `analysis/technicals.py`
- Create: `tests/test_technicals.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_technicals.py`:
```python
import pandas as pd
import numpy as np
import pytest
from analysis.technicals import TechnicalAnalyzer


def make_trending_up_df(n=250):
    """250 days of steadily rising prices — should score bullish."""
    dates = pd.date_range("2024-01-01", periods=n)
    prices = np.linspace(100, 160, n) + np.random.default_rng(42).normal(0, 0.5, n)
    return pd.DataFrame({
        "Open": prices * 0.999,
        "High": prices * 1.005,
        "Low": prices * 0.995,
        "Close": prices,
        "Volume": np.full(n, 5_000_000),
    }, index=dates)


def make_trending_down_df(n=250):
    """250 days of steadily falling prices — should score bearish."""
    dates = pd.date_range("2024-01-01", periods=n)
    prices = np.linspace(160, 100, n) + np.random.default_rng(42).normal(0, 0.5, n)
    return pd.DataFrame({
        "Open": prices * 1.001,
        "High": prices * 1.005,
        "Low": prices * 0.995,
        "Close": prices,
        "Volume": np.full(n, 5_000_000),
    }, index=dates)


def test_score_returns_0_to_100():
    analyzer = TechnicalAnalyzer()
    score, signals = analyzer.score(make_trending_up_df())
    assert 0 <= score <= 100


def test_score_returns_signals_dict():
    analyzer = TechnicalAnalyzer()
    score, signals = analyzer.score(make_trending_up_df())
    assert "trend" in signals
    assert "momentum" in signals
    assert "volatility" in signals


def test_trending_up_scores_above_55():
    analyzer = TechnicalAnalyzer()
    score, _ = analyzer.score(make_trending_up_df())
    assert score > 55


def test_trending_down_scores_below_45():
    analyzer = TechnicalAnalyzer()
    score, _ = analyzer.score(make_trending_down_df())
    assert score < 45


def test_insufficient_data_returns_50():
    analyzer = TechnicalAnalyzer()
    short_df = make_trending_up_df(n=10)  # not enough for 200-day SMA
    score, _ = analyzer.score(short_df)
    assert score == 50
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_technicals.py -v
```

Expected: `ModuleNotFoundError: No module named 'analysis.technicals'`

- [ ] **Step 3: Implement technicals.py**

`analysis/technicals.py`:
```python
import pandas as pd
import numpy as np

MIN_BARS = 50  # minimum history needed for any signal


class TechnicalAnalyzer:
    def score(self, df: pd.DataFrame) -> tuple[float, dict]:
        if df is None or len(df) < MIN_BARS:
            return 50.0, {"trend": 50, "momentum": 50, "volatility": 50}

        try:
            import pandas_ta as ta
        except ImportError:
            return 50.0, {"trend": 50, "momentum": 50, "volatility": 50}

        df = df.copy()

        # -- Trend signals --
        trend_signals = []

        # SMA 50/200 crossover
        if len(df) >= 200:
            df.ta.sma(length=50, append=True)
            df.ta.sma(length=200, append=True)
            sma50 = df["SMA_50"].iloc[-1]
            sma200 = df["SMA_200"].iloc[-1]
            if pd.notna(sma50) and pd.notna(sma200):
                trend_signals.append(1 if sma50 > sma200 else -1)

        # EMA slope (5-day change in EMA20)
        df.ta.ema(length=20, append=True)
        ema20 = df["EMA_20"].dropna()
        if len(ema20) >= 5:
            slope = (ema20.iloc[-1] - ema20.iloc[-5]) / ema20.iloc[-5]
            trend_signals.append(1 if slope > 0.01 else (-1 if slope < -0.01 else 0))

        # -- Momentum signals --
        momentum_signals = []

        # RSI
        df.ta.rsi(length=14, append=True)
        rsi = df["RSI_14"].dropna()
        if len(rsi) > 0:
            last_rsi = rsi.iloc[-1]
            if last_rsi < 30:
                momentum_signals.append(1)   # oversold → bullish
            elif last_rsi > 70:
                momentum_signals.append(-1)  # overbought → bearish
            else:
                momentum_signals.append(0)

        # MACD signal line crossover
        df.ta.macd(fast=12, slow=26, signal=9, append=True)
        macd_cols = [c for c in df.columns if c.startswith("MACD_")]
        macdh_cols = [c for c in df.columns if c.startswith("MACDh_")]
        if macdh_cols:
            hist = df[macdh_cols[0]].dropna()
            if len(hist) >= 2:
                # Histogram crossing zero
                if hist.iloc[-2] < 0 and hist.iloc[-1] > 0:
                    momentum_signals.append(1)
                elif hist.iloc[-2] > 0 and hist.iloc[-1] < 0:
                    momentum_signals.append(-1)
                else:
                    momentum_signals.append(1 if hist.iloc[-1] > 0 else -1)

        # -- Volatility signals (Bollinger Bands) --
        volatility_signals = []
        df.ta.bbands(length=20, std=2, append=True)
        bbu_cols = [c for c in df.columns if c.startswith("BBU_")]
        bbl_cols = [c for c in df.columns if c.startswith("BBL_")]
        if bbu_cols and bbl_cols:
            close = df["Close"].iloc[-1]
            bbu = df[bbu_cols[0]].iloc[-1]
            bbl = df[bbl_cols[0]].iloc[-1]
            if pd.notna(bbu) and pd.notna(bbl):
                bb_pct = (close - bbl) / (bbu - bbl) if (bbu - bbl) > 0 else 0.5
                if bb_pct < 0.2:
                    volatility_signals.append(1)   # near lower band → mean reversion up
                elif bb_pct > 0.8:
                    volatility_signals.append(-1)  # near upper band → mean reversion down
                else:
                    volatility_signals.append(0)

        def signals_to_score(signals: list[int]) -> float:
            if not signals:
                return 50.0
            avg = np.mean(signals)  # avg in [-1, 1]
            return round(50.0 + avg * 50.0, 1)

        trend_score = signals_to_score(trend_signals)
        momentum_score = signals_to_score(momentum_signals)
        volatility_score = signals_to_score(volatility_signals)

        composite = round(
            trend_score * 0.40 +
            momentum_score * 0.40 +
            volatility_score * 0.20,
            1
        )

        return composite, {
            "trend": trend_score,
            "momentum": momentum_score,
            "volatility": volatility_score,
        }
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_technicals.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add analysis/technicals.py tests/test_technicals.py
git commit -m "feat: technical analysis with RSI, MACD, Bollinger, SMA signals"
```

---

## Task 6: Black-Scholes Option Pricing

**Files:**
- Create: `options/black_scholes.py`
- Create: `tests/test_black_scholes.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_black_scholes.py`:
```python
import pytest
from options.black_scholes import BlackScholes


@pytest.fixture
def bs():
    return BlackScholes()


def test_call_price_positive(bs):
    price = bs.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert price > 0


def test_put_price_positive(bs):
    price = bs.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    assert price > 0


def test_call_put_parity(bs):
    """C - P = S*exp(-q*T) - K*exp(-r*T)  (put-call parity)"""
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.2, 0.0
    call = bs.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='c')
    put = bs.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='p')
    import math
    parity = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert abs((call - put) - parity) < 0.01


def test_call_delta_between_0_and_1(bs):
    greeks = bs.greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert 0 < greeks["delta"] < 1


def test_put_delta_between_minus1_and_0(bs):
    greeks = bs.greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    assert -1 < greeks["delta"] < 0


def test_greeks_dict_has_all_keys(bs):
    greeks = bs.greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert all(k in greeks for k in ["delta", "gamma", "theta", "vega", "rho"])


def test_expired_option_raises(bs):
    with pytest.raises(ValueError, match="expired"):
        bs.price(S=100, K=100, T=0.0, r=0.05, sigma=0.2, q=0.0, flag='c')


def test_zero_volatility_raises(bs):
    with pytest.raises(ValueError, match="volatility"):
        bs.price(S=100, K=100, T=1.0, r=0.05, sigma=0.0, q=0.0, flag='c')


def test_known_price_atm_1yr(bs):
    """ATM call, S=K=100, T=1, r=5%, sigma=20% → ~$10.45"""
    price = bs.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert abs(price - 10.45) < 0.5
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_black_scholes.py -v
```

Expected: `ModuleNotFoundError: No module named 'options.black_scholes'`

- [ ] **Step 3: Implement black_scholes.py**

`options/black_scholes.py`:
```python
from py_vollib.black_scholes import black_scholes as _bs_price
from py_vollib.black_scholes.greeks.analytical import (
    delta as _delta, gamma as _gamma,
    theta as _theta, vega as _vega, rho as _rho,
)


class BlackScholes:
    """Wrapper around py_vollib for Black-Scholes option pricing and Greeks."""

    def _validate(self, T: float, sigma: float):
        if T <= 0:
            raise ValueError("Option is expired (T must be > 0)")
        if sigma <= 0:
            raise ValueError("Volatility (sigma) must be > 0")

    def price(self, S: float, K: float, T: float, r: float,
              sigma: float, q: float, flag: str) -> float:
        """
        Price a European option.
        flag: 'c' = call, 'p' = put
        q: continuous dividend yield
        Returns option price in dollars.
        """
        self._validate(T, sigma)
        # py_vollib black_scholes does not natively support dividend yield q.
        # Adjust S by the dividend: use S * exp(-q*T) as the forward-adjusted spot.
        import math
        S_adj = S * math.exp(-q * T)
        return _bs_price(flag, S_adj, K, T, r, sigma)

    def greeks(self, S: float, K: float, T: float, r: float,
               sigma: float, q: float, flag: str) -> dict:
        """Returns dict of delta, gamma, theta, vega, rho."""
        self._validate(T, sigma)
        import math
        S_adj = S * math.exp(-q * T)
        return {
            "delta": _delta(flag, S_adj, K, T, r, sigma),
            "gamma": _gamma(flag, S_adj, K, T, r, sigma),
            "theta": _theta(flag, S_adj, K, T, r, sigma),
            "vega":  _vega(flag, S_adj, K, T, r, sigma),
            "rho":   _rho(flag, S_adj, K, T, r, sigma),
        }

    def implied_volatility(self, market_price: float, S: float, K: float,
                           T: float, r: float, q: float, flag: str) -> float | None:
        """Solve for implied volatility given a market price. Returns None on failure."""
        if T <= 0 or market_price <= 0:
            return None
        try:
            from py_vollib.black_scholes.implied_volatility import implied_volatility as _iv
            import math
            S_adj = S * math.exp(-q * T)
            return _iv(market_price, S_adj, K, T, r, flag)
        except Exception:
            return None
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_black_scholes.py -v
```

Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add options/black_scholes.py tests/test_black_scholes.py
git commit -m "feat: Black-Scholes option pricer with Greeks and IV solver"
```

---

## Task 7: Monte Carlo Option Pricing & Price Forecasting

**Files:**
- Create: `options/monte_carlo.py`
- Create: `tests/test_monte_carlo.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_monte_carlo.py`:
```python
import numpy as np
import pytest
from options.monte_carlo import MonteCarlo


@pytest.fixture
def mc():
    return MonteCarlo(n_paths=5000, seed=42)


def test_call_price_positive(mc):
    price = mc.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert price > 0


def test_put_price_positive(mc):
    price = mc.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    assert price > 0


def test_call_put_parity_approximate(mc):
    """Monte Carlo put-call parity within $0.50 tolerance."""
    import math
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.2, 0.0
    call = mc.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='c')
    put = mc.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='p')
    parity = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert abs((call - put) - parity) < 0.50


def test_known_price_approximate(mc):
    """ATM call S=K=100, T=1, r=5%, sigma=20% → ~$10.45 ±$1.00"""
    price = mc.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert abs(price - 10.45) < 1.00


def test_forecast_returns_dict(mc):
    result = mc.forecast_price(S=150.0, r=0.05, sigma=0.2, q=0.0, days=30)
    assert "paths" in result
    assert "p10" in result
    assert "p50" in result
    assert "p90" in result


def test_forecast_p10_lt_p50_lt_p90(mc):
    result = mc.forecast_price(S=150.0, r=0.05, sigma=0.2, q=0.0, days=30)
    assert result["p10"] < result["p50"] < result["p90"]


def test_forecast_paths_shape(mc):
    days = 30
    result = mc.forecast_price(S=150.0, r=0.05, sigma=0.2, q=0.0, days=days)
    # paths shape: (n_paths, days+1) — includes starting point
    assert result["paths"].shape[1] == days + 1


def test_forecast_starting_price(mc):
    S = 150.0
    result = mc.forecast_price(S=S, r=0.05, sigma=0.2, q=0.0, days=30)
    assert np.allclose(result["paths"][:, 0], S)


def test_probability_above(mc):
    prob = mc.probability_above(S=100.0, target=110.0, r=0.05, sigma=0.2, q=0.0, days=30)
    assert 0.0 < prob < 1.0


def test_probability_below(mc):
    prob = mc.probability_below(S=100.0, target=90.0, r=0.05, sigma=0.2, q=0.0, days=30)
    assert 0.0 < prob < 1.0
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_monte_carlo.py -v
```

Expected: `ModuleNotFoundError: No module named 'options.monte_carlo'`

- [ ] **Step 3: Implement monte_carlo.py**

`options/monte_carlo.py`:
```python
import numpy as np


class MonteCarlo:
    def __init__(self, n_paths: int = 10_000, seed: int | None = None):
        self.n_paths = n_paths
        self.rng = np.random.default_rng(seed)

    def _simulate_terminal(self, S: float, T: float, r: float,
                            sigma: float, q: float) -> np.ndarray:
        """Simulate terminal stock prices using GBM."""
        Z = self.rng.standard_normal(self.n_paths)
        return S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)

    def price(self, S: float, K: float, T: float, r: float,
              sigma: float, q: float, flag: str) -> float:
        """Price a European option via Monte Carlo simulation."""
        S_T = self._simulate_terminal(S, T, r, sigma, q)
        if flag == 'c':
            payoffs = np.maximum(S_T - K, 0)
        else:
            payoffs = np.maximum(K - S_T, 0)
        return float(np.exp(-r * T) * np.mean(payoffs))

    def greeks(self, S: float, K: float, T: float, r: float,
               sigma: float, q: float, flag: str, bump: float = 0.01) -> dict:
        """Numerical Greeks via finite difference (bump-and-reprice)."""
        base = self.price(S, K, T, r, sigma, q, flag)

        # Delta: dV/dS
        price_up = self.price(S * (1 + bump), K, T, r, sigma, q, flag)
        price_dn = self.price(S * (1 - bump), K, T, r, sigma, q, flag)
        delta = (price_up - price_dn) / (2 * S * bump)

        # Gamma: d²V/dS²
        gamma = (price_up - 2 * base + price_dn) / (S * bump) ** 2

        # Theta: -dV/dT (per day)
        dt = 1 / 365
        if T > dt:
            price_t = self.price(S, K, T - dt, r, sigma, q, flag)
            theta = (price_t - base) / dt * dt  # per day
        else:
            theta = 0.0

        # Vega: dV/dsigma (per 1% move in vol)
        dsigma = 0.01
        price_vs = self.price(S, K, T, r, sigma + dsigma, q, flag)
        vega = (price_vs - base) / dsigma * 0.01

        # Rho: dV/dr (per 1% move in r)
        dr = 0.01
        price_rr = self.price(S, K, T, r + dr, sigma, q, flag)
        rho = (price_rr - base) / dr * 0.01

        return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega, "rho": rho}

    def forecast_price(self, S: float, r: float, sigma: float,
                       q: float, days: int = 30) -> dict:
        """
        Simulate full price paths over `days` trading days.
        Returns paths array (n_paths × days+1) and percentile cones.
        """
        dt = 1 / 252  # trading day
        steps = days
        drift = (r - q - 0.5 * sigma ** 2) * dt
        diffusion = sigma * np.sqrt(dt)

        Z = self.rng.standard_normal((self.n_paths, steps))
        log_returns = drift + diffusion * Z
        # paths[i, 0] = S (starting price)
        log_paths = np.concatenate(
            [np.zeros((self.n_paths, 1)), np.cumsum(log_returns, axis=1)], axis=1
        )
        paths = S * np.exp(log_paths)

        terminal = paths[:, -1]
        return {
            "paths": paths,
            "p10": float(np.percentile(terminal, 10)),
            "p25": float(np.percentile(terminal, 25)),
            "p50": float(np.percentile(terminal, 50)),
            "p75": float(np.percentile(terminal, 75)),
            "p90": float(np.percentile(terminal, 90)),
            "mean": float(np.mean(terminal)),
        }

    def probability_above(self, S: float, target: float, r: float,
                          sigma: float, q: float, days: int) -> float:
        result = self.forecast_price(S, r, sigma, q, days)
        terminal = result["paths"][:, -1]
        return float(np.mean(terminal > target))

    def probability_below(self, S: float, target: float, r: float,
                          sigma: float, q: float, days: int) -> float:
        result = self.forecast_price(S, r, sigma, q, days)
        terminal = result["paths"][:, -1]
        return float(np.mean(terminal < target))
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_monte_carlo.py -v
```

Expected: 10 passed

- [ ] **Step 5: Commit**

```bash
git add options/monte_carlo.py tests/test_monte_carlo.py
git commit -m "feat: Monte Carlo option pricer and price forecasting with GBM paths"
```

---

## Task 8: Binomial Tree Option Pricing

**Files:**
- Create: `options/binomial.py`
- Create: `tests/test_binomial.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_binomial.py`:
```python
import pytest
from options.binomial import BinomialTree
from options.black_scholes import BlackScholes


@pytest.fixture
def bt():
    return BinomialTree(n_steps=200)


@pytest.fixture
def bs():
    return BlackScholes()


def test_call_price_positive(bt):
    price = bt.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert price > 0


def test_put_price_positive(bt):
    price = bt.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    assert price > 0


def test_european_call_matches_black_scholes(bt, bs):
    """European binomial should converge to Black-Scholes within $0.10 at n=200 steps."""
    params = dict(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    bt_price = bt.price(**params, option_type='european')
    bs_price = bs.price(**params)
    assert abs(bt_price - bs_price) < 0.10


def test_european_put_matches_black_scholes(bt, bs):
    params = dict(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    bt_price = bt.price(**params, option_type='european')
    bs_price = bs.price(**params)
    assert abs(bt_price - bs_price) < 0.10


def test_american_put_ge_european_put(bt):
    """American put must be worth at least as much as European put (early exercise premium)."""
    params = dict(S=100, K=105, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    american = bt.price(**params, option_type='american')
    european = bt.price(**params, option_type='european')
    assert american >= european - 0.001  # small tolerance for floating point


def test_call_put_parity_european(bt):
    import math
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.2, 0.0
    call = bt.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='c', option_type='european')
    put = bt.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='p', option_type='european')
    parity = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert abs((call - put) - parity) < 0.10


def test_expired_option_raises(bt):
    with pytest.raises(ValueError, match="expired"):
        bt.price(S=100, K=100, T=0.0, r=0.05, sigma=0.2, q=0.0, flag='c')
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_binomial.py -v
```

Expected: `ModuleNotFoundError: No module named 'options.binomial'`

- [ ] **Step 3: Implement binomial.py**

`options/binomial.py`:
```python
import math
import numpy as np


class BinomialTree:
    """Cox-Ross-Rubinstein binomial tree option pricer."""

    def __init__(self, n_steps: int = 100):
        self.n_steps = n_steps

    def price(self, S: float, K: float, T: float, r: float, sigma: float,
              q: float, flag: str, option_type: str = 'european') -> float:
        """
        Price an option using the CRR binomial tree.
        flag: 'c' = call, 'p' = put
        option_type: 'european' or 'american'
        q: continuous dividend yield
        """
        if T <= 0:
            raise ValueError("Option is expired (T must be > 0)")

        n = self.n_steps
        dt = T / n
        u = math.exp(sigma * math.sqrt(dt))
        d = 1.0 / u
        p = (math.exp((r - q) * dt) - d) / (u - d)
        discount = math.exp(-r * dt)

        # Build terminal stock prices: S * d^(n-j) * u^j for j in 0..n
        j = np.arange(0, n + 1)
        stock_T = S * (d ** (n - j)) * (u ** j)

        # Option values at expiry
        if flag == 'c':
            option = np.maximum(stock_T - K, 0.0)
        else:
            option = np.maximum(K - stock_T, 0.0)

        # Backward induction
        for i in range(n - 1, -1, -1):
            # Stock prices at step i
            j_i = np.arange(0, i + 1)
            stock_i = S * (d ** (i - j_i)) * (u ** j_i)

            # Continuation values
            option = discount * (p * option[1:i + 2] + (1 - p) * option[0:i + 1])

            # American early exercise check
            if option_type == 'american':
                if flag == 'c':
                    intrinsic = np.maximum(stock_i - K, 0.0)
                else:
                    intrinsic = np.maximum(K - stock_i, 0.0)
                option = np.maximum(option, intrinsic)

        return float(option[0])
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_binomial.py -v
```

Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add options/binomial.py tests/test_binomial.py
git commit -m "feat: CRR binomial tree for European and American options"
```

---

## Task 9: Signal Aggregator

**Files:**
- Create: `analysis/signal.py`
- Create: `tests/test_signal.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_signal.py`:
```python
import pytest
from analysis.signal import SignalAggregator, recommendation_label


def test_recommendation_label_strong_buy():
    assert recommendation_label(85) == "Strong Buy"


def test_recommendation_label_buy():
    assert recommendation_label(65) == "Buy"


def test_recommendation_label_hold():
    assert recommendation_label(50) == "Hold"


def test_recommendation_label_sell():
    assert recommendation_label(30) == "Sell"


def test_recommendation_label_strong_sell():
    assert recommendation_label(10) == "Strong Sell"


def test_aggregate_returns_score_and_label():
    agg = SignalAggregator()
    result = agg.aggregate(
        fundamental_score=70,
        technical_score=65,
        options_sentiment_score=60,
        mc_outlook_score=72,
    )
    assert "score" in result
    assert "label" in result
    assert "confidence" in result
    assert 0 <= result["score"] <= 100


def test_all_bullish_scores_strong_buy():
    agg = SignalAggregator()
    result = agg.aggregate(
        fundamental_score=90,
        technical_score=90,
        options_sentiment_score=85,
        mc_outlook_score=88,
    )
    assert result["label"] in ("Strong Buy", "Buy")


def test_all_bearish_scores_strong_sell():
    agg = SignalAggregator()
    result = agg.aggregate(
        fundamental_score=10,
        technical_score=12,
        options_sentiment_score=8,
        mc_outlook_score=15,
    )
    assert result["label"] in ("Strong Sell", "Sell")


def test_high_confidence_when_signals_agree():
    agg = SignalAggregator()
    result_agree = agg.aggregate(80, 82, 78, 81)
    result_disagree = agg.aggregate(80, 20, 78, 22)
    assert result_agree["confidence"] > result_disagree["confidence"]


def test_mc_outlook_score_bullish():
    agg = SignalAggregator()
    # median > current + 2% → bullish
    score = agg.mc_outlook_to_score(current_price=100, median_forecast=103)
    assert score > 55


def test_mc_outlook_score_bearish():
    agg = SignalAggregator()
    score = agg.mc_outlook_to_score(current_price=100, median_forecast=97)
    assert score < 45


def test_mc_outlook_score_neutral():
    agg = SignalAggregator()
    score = agg.mc_outlook_to_score(current_price=100, median_forecast=100.5)
    assert 40 <= score <= 60
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_signal.py -v
```

Expected: `ModuleNotFoundError: No module named 'analysis.signal'`

- [ ] **Step 3: Implement signal.py**

`analysis/signal.py`:
```python
import numpy as np

# Score thresholds for recommendation labels
THRESHOLDS = [
    (80, "Strong Buy"),
    (60, "Buy"),
    (40, "Hold"),
    (20, "Sell"),
    (0,  "Strong Sell"),
]

# Weights for the composite signal
WEIGHTS = {
    "fundamental": 0.35,
    "technical": 0.35,
    "options_sentiment": 0.15,
    "mc_outlook": 0.15,
}


def recommendation_label(score: float) -> str:
    for threshold, label in THRESHOLDS:
        if score >= threshold:
            return label
    return "Strong Sell"


class SignalAggregator:
    def mc_outlook_to_score(self, current_price: float, median_forecast: float) -> float:
        """
        Convert a Monte Carlo median forecast to a 0-100 score.
        > +2%: bullish (60-90 range), < -2%: bearish (10-40 range), else neutral (~50)
        """
        pct_change = (median_forecast - current_price) / current_price
        if pct_change > 0.02:
            # Scale from 60 to 90 over 2%-15% upside
            scaled = min((pct_change - 0.02) / 0.13, 1.0)
            return round(60 + scaled * 30, 1)
        elif pct_change < -0.02:
            # Scale from 40 to 10 over 2%-15% downside
            scaled = min((-pct_change - 0.02) / 0.13, 1.0)
            return round(40 - scaled * 30, 1)
        else:
            # Neutral zone: map [-2%, +2%] to [42, 58]
            return round(50 + pct_change * 400, 1)

    def options_sentiment_to_score(self, put_call_ratio: float, iv_percentile: float) -> float:
        """
        Convert put/call ratio and IV percentile to a 0-100 score.
        High put/call and high IV → bearish (low score).
        """
        # PCR: < 0.7 bullish, 0.7-1.0 neutral, > 1.0 bearish
        pcr_score = max(0, min(100, 100 - (put_call_ratio - 0.5) / 0.8 * 60))
        # IV percentile: < 30 = low IV (calm, bullish), > 70 = high IV (fear, bearish)
        iv_score = max(0, min(100, 100 - iv_percentile))
        return round((pcr_score * 0.6 + iv_score * 0.4), 1)

    def aggregate(
        self,
        fundamental_score: float,
        technical_score: float,
        options_sentiment_score: float,
        mc_outlook_score: float,
    ) -> dict:
        scores = np.array([
            fundamental_score,
            technical_score,
            options_sentiment_score,
            mc_outlook_score,
        ])
        composite = round(
            fundamental_score * WEIGHTS["fundamental"] +
            technical_score * WEIGHTS["technical"] +
            options_sentiment_score * WEIGHTS["options_sentiment"] +
            mc_outlook_score * WEIGHTS["mc_outlook"],
            1,
        )
        # Confidence = 100 - normalized std dev of the four scores
        std = float(np.std(scores))
        confidence = round(max(0, 100 - std * 2), 1)

        return {
            "score": composite,
            "label": recommendation_label(composite),
            "confidence": confidence,
            "breakdown": {
                "fundamental": fundamental_score,
                "technical": technical_score,
                "options_sentiment": options_sentiment_score,
                "mc_outlook": mc_outlook_score,
            },
        }
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_signal.py -v
```

Expected: 12 passed

- [ ] **Step 5: Commit**

```bash
git add analysis/signal.py tests/test_signal.py
git commit -m "feat: signal aggregator with weighted composite long/short recommendation"
```

---

## Task 10: Run Full Test Suite

**Files:** None (validation step)

- [ ] **Step 1: Run all tests**

```bash
pytest tests/ -v --tb=short
```

Expected: All tests pass (43+ tests across 7 test files). If any fail, fix them before proceeding to UI.

- [ ] **Step 2: Commit if any fixes were needed**

```bash
git add -A
git commit -m "fix: test suite passing before UI build"
```

---

## Task 11: Streamlit Overview Page (app.py)

**Files:**
- Create: `app.py`

- [ ] **Step 1: Create app.py**

`app.py`:
```python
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


# --- Sidebar ---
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

# --- Data loading ---
with st.spinner(f"Loading data for {ticker}..."):
    price_history = fetcher.get_price_history(ticker, period="1y")
    current_price = fetcher.get_current_price(ticker)
    fundamentals = fetcher.get_fundamentals(ticker)
    risk_free = fetcher.get_risk_free_rate()

if price_history is None:
    st.error(f"Could not find ticker **{ticker}**. Check the symbol and try again.")
    st.stop()

# Store ticker in session state for other pages
st.session_state["ticker"] = ticker
st.session_state["price_history"] = price_history
st.session_state["current_price"] = current_price
st.session_state["fundamentals"] = fundamentals
st.session_state["risk_free"] = risk_free

# --- Compute scores ---
fund_score, fund_breakdown = fund_analyzer.score(fundamentals or {})
tech_score, tech_breakdown = tech_analyzer.score(price_history)

# Monte Carlo 30-day outlook
hist_vol = float(price_history["Close"].pct_change().dropna().std() * np.sqrt(252))
mc_result = mc.forecast_price(S=current_price, r=risk_free, sigma=hist_vol, q=0.0, days=30)
mc_score = aggregator.mc_outlook_to_score(current_price, mc_result["p50"])

# Options sentiment (simplified: use put/call ratio from options chain if available)
options_chain = fetcher.get_options_chain(ticker)
if options_chain:
    calls_vol = options_chain["calls"]["volume"].fillna(0).sum()
    puts_vol = options_chain["puts"]["volume"].fillna(0).sum()
    pcr = puts_vol / calls_vol if calls_vol > 0 else 1.0
    iv_vals = options_chain["calls"]["impliedVolatility"].dropna()
    iv_pct = 50.0  # default neutral
    opts_score = aggregator.options_sentiment_to_score(pcr, iv_pct)
else:
    opts_score = 50.0

signal = aggregator.aggregate(fund_score, tech_score, opts_score, mc_score)
label_color = color_for_label(signal["label"])

# --- Header ---
name = (fundamentals or {}).get("name", ticker)
st.title(f"{name} ({ticker})")

prev_close = float(price_history["Close"].iloc[-2]) if len(price_history) > 1 else current_price
day_change = current_price - prev_close
day_pct = day_change / prev_close * 100
arrow = "▲" if day_change >= 0 else "▼"
change_color = "#00D4AA" if day_change >= 0 else "#FF4B4B"

col1, col2, col3, col4 = st.columns(4)
col1.metric("Price", f"${current_price:.2f}", f"{arrow} {abs(day_pct):.2f}%")
col2.metric("52W High", f"${(fundamentals or {}).get('52w_high', 'N/A')}")
col3.metric("52W Low", f"${(fundamentals or {}).get('52w_low', 'N/A')}")
col4.metric("Risk-Free Rate", f"{risk_free*100:.2f}%")

# --- Signal Card ---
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

# --- Price Chart ---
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
```

- [ ] **Step 2: Test the app runs**

```bash
streamlit run app.py
```

Open http://localhost:8501 in a browser. Type AAPL and click Analyze. Expected: Price chart, signal card, and four gauge charts render without error.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: overview page with candlestick chart and composite signal card"
```

---

## Task 12: Fundamentals Page

**Files:**
- Create: `pages/2_Fundamentals.py`

- [ ] **Step 1: Create pages/2_Fundamentals.py**

`pages/2_Fundamentals.py`:
```python
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from data.fetcher import DataFetcher
from analysis.fundamentals import FundamentalAnalyzer, score_metric

st.set_page_config(page_title="Fundamentals", page_icon="📊", layout="wide")

fetcher = DataFetcher()
analyzer = FundamentalAnalyzer()


def score_color(score: float) -> str:
    if score >= 65:
        return "#00D4AA"
    elif score >= 45:
        return "#FFD700"
    return "#FF4B4B"


ticker = st.session_state.get("ticker")
fundamentals = st.session_state.get("fundamentals")

if not ticker or not fundamentals:
    st.warning("Go to the Overview page, enter a ticker, and click Analyze first.")
    st.stop()

st.title(f"Fundamentals — {ticker}")

score, breakdown = analyzer.score(fundamentals)

# --- Score overview ---
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Overall", f"{score}/100")
col2.metric("Valuation", f"{breakdown['valuation']}/100")
col3.metric("Profitability", f"{breakdown['profitability']}/100")
col4.metric("Growth", f"{breakdown['growth']}/100")
col5.metric("Health", f"{breakdown['health']}/100")

st.divider()

# --- Ratio table ---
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
st.dataframe(df_ratios, use_container_width=True, hide_index=True,
             column_config={"Score": st.column_config.TextColumn("Score")})

st.divider()

# --- Simple DCF intrinsic value ---
st.subheader("Intrinsic Value Estimate (Simplified DCF)")

eps = fundamentals.get("eps")
growth = fundamentals.get("earnings_growth") or 0.07
current_price = st.session_state.get("current_price", 0)
risk_free = st.session_state.get("risk_free", 0.05)

if eps and eps > 0:
    wacc = risk_free + 0.05  # assume 5% equity risk premium
    terminal_growth = 0.03
    years = 10
    discount_rate = wacc

    dcf_value = 0
    e = eps
    for y in range(1, years + 1):
        e *= (1 + growth * max(0, 1 - y * 0.06))  # fade growth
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
```

- [ ] **Step 2: Verify page loads**

```bash
streamlit run app.py
```

Navigate to the Fundamentals page via the sidebar. Expected: Ratio table and DCF estimate display for a previously analyzed ticker.

- [ ] **Step 3: Commit**

```bash
git add pages/2_Fundamentals.py
git commit -m "feat: fundamentals page with ratio scoring and DCF estimate"
```

---

## Task 13: Technicals Page

**Files:**
- Create: `pages/3_Technicals.py`

- [ ] **Step 1: Create pages/3_Technicals.py**

`pages/3_Technicals.py`:
```python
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

# Compute indicators
df.ta.sma(length=50, append=True)
df.ta.sma(length=200, append=True)
df.ta.ema(length=20, append=True)
df.ta.bbands(length=20, std=2, append=True)
df.ta.rsi(length=14, append=True)
df.ta.macd(fast=12, slow=26, signal=9, append=True)

# --- Controls ---
with st.sidebar:
    st.subheader("Overlay Controls")
    show_sma50 = st.checkbox("SMA 50", value=True)
    show_sma200 = st.checkbox("SMA 200", value=True)
    show_ema20 = st.checkbox("EMA 20", value=False)
    show_bb = st.checkbox("Bollinger Bands", value=True)

# --- Price chart with overlays ---
bbu_col = next((c for c in df.columns if c.startswith("BBU_")), None)
bbl_col = next((c for c in df.columns if c.startswith("BBL_")), None)
bbm_col = next((c for c in df.columns if c.startswith("BBM_")), None)
macd_col = next((c for c in df.columns if c.startswith("MACD_") and "h" not in c.lower() and "s" not in c.lower()), None)
macdh_col = next((c for c in df.columns if c.startswith("MACDh_")), None)
macds_col = next((c for c in df.columns if c.startswith("MACDs_")), None)

fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    row_heights=[0.55, 0.22, 0.23], vertical_spacing=0.02,
    subplot_titles=("Price", "RSI (14)", "MACD (12, 26, 9)")
)

# Candlestick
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
                             line=dict(color="#8888FF", width=1, dash="dot"), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df[bbl_col], name="BB Lower",
                             line=dict(color="#8888FF", width=1, dash="dot"),
                             fill="tonexty", fillcolor="rgba(136,136,255,0.05)", showlegend=False), row=1, col=1)

# RSI
if "RSI_14" in df:
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI",
                             line=dict(color="#00D4AA", width=1.5)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#FF4B4B", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00D4AA", row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)

# MACD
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

# --- Signal Summary Table ---
st.divider()
st.subheader("Signal Summary")

rsi_val = df["RSI_14"].dropna().iloc[-1] if "RSI_14" in df else None
sma50 = df["SMA_50"].dropna().iloc[-1] if "SMA_50" in df else None
sma200 = df["SMA_200"].dropna().iloc[-1] if "SMA_200" in df else None
last_close = df["Close"].iloc[-1]
macdh = df[macdh_col].dropna().iloc[-1] if macdh_col else None

signals_data = []

if sma50 and sma200:
    verdict = "Bullish" if sma50 > sma200 else "Bearish"
    signals_data.append({"Indicator": "Golden/Death Cross", "Value": f"SMA50={sma50:.2f}, SMA200={sma200:.2f}", "Signal": verdict})

if rsi_val:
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
    sig_df = pd.DataFrame(signals_data)
    st.dataframe(sig_df, use_container_width=True, hide_index=True)
```

- [ ] **Step 2: Verify page loads and chart renders**

```bash
streamlit run app.py
```

Navigate to Technicals. Toggle Bollinger Bands and SMA checkboxes. Expected: Overlays appear/disappear on the chart.

- [ ] **Step 3: Commit**

```bash
git add pages/3_Technicals.py
git commit -m "feat: technicals page with interactive overlays and signal summary"
```

---

## Task 14: Options Lab Page

**Files:**
- Create: `pages/4_Options_Lab.py`

- [ ] **Step 1: Create pages/4_Options_Lab.py**

`pages/4_Options_Lab.py`:
```python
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

# --- Load options chain ---
chain_data = fetcher.get_options_chain(ticker)
if not chain_data:
    st.error(f"No options chain available for {ticker}.")
    st.stop()

# --- Sidebar Controls ---
with st.sidebar:
    st.subheader("Option Parameters")

    model = st.radio("Pricing Model", ["Black-Scholes", "Monte Carlo", "Binomial Tree"])
    flag = st.radio("Option Type", ["Call", "Put"]).lower()[0]  # 'c' or 'p'
    option_style = "european"
    if model == "Binomial Tree":
        option_style = st.radio("Exercise Style", ["European", "American"]).lower()

    expiry = st.selectbox("Expiration", chain_data["expirations"])

    chain = fetcher.get_options_for_expiry(ticker, expiry)
    option_df = chain["calls"] if flag == 'c' else chain["puts"]
    strikes = sorted(option_df["strike"].dropna().tolist())
    default_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - current_price))
    strike = st.selectbox("Strike Price", strikes, index=default_idx)

    # Time to expiry
    expiry_date = datetime.strptime(expiry, "%Y-%m-%d")
    T = max((expiry_date - datetime.now()).days / 365, 0.001)
    st.metric("Time to Expiry", f"{(expiry_date - datetime.now()).days} days")

    # Volatility
    row = option_df[option_df["strike"] == strike]
    market_iv = float(row["impliedVolatility"].iloc[0]) if not row.empty and row["impliedVolatility"].notna().any() else 0.25
    sigma = st.slider("Volatility (σ)", 0.05, 1.50, float(round(market_iv, 2)), step=0.01)

    r = st.slider("Risk-Free Rate", 0.0, 0.15, float(round(risk_free, 4)), step=0.001, format="%.3f")
    q = st.slider("Dividend Yield (q)", 0.0, 0.10, float(fundamentals.get("dividend_yield", 0.0) or 0.0), step=0.001)

# --- Price calculation ---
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
        greeks = bs_model.greeks(**params)  # use BS greeks for binomial display
    error = None
except Exception as e:
    price, greeks, error = None, {}, str(e)

# --- Market price comparison ---
market_price = float(row["lastPrice"].iloc[0]) if not row.empty and row["lastPrice"].notna().any() else None
bid = float(row["bid"].iloc[0]) if not row.empty and "bid" in row and row["bid"].notna().any() else None
ask = float(row["ask"].iloc[0]) if not row.empty and "ask" in row and row["ask"].notna().any() else None

# --- Main layout ---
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
    # --- All-model comparison ---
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

    # --- Payoff diagram ---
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

# --- IV Surface ---
st.divider()
st.subheader("Implied Volatility Surface")

with st.spinner("Building IV surface..."):
    try:
        iv_data = []
        for exp in chain_data["expirations"][:6]:  # limit to 6 expiries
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
                marker=dict(size=3, color=iv_df["iv"] * 100,
                            colorscale="Viridis", colorbar=dict(title="IV %")),
            ))
            fig_iv.update_layout(
                height=450, paper_bgcolor="rgba(0,0,0,0)",
                font_color="#FAFAFA", margin=dict(t=20, b=20),
                scene=dict(
                    xaxis_title="Strike", yaxis_title="Days to Expiry",
                    zaxis_title="Implied Volatility (%)",
                    bgcolor="rgba(0,0,0,0)",
                )
            )
            st.plotly_chart(fig_iv, use_container_width=True, config={"responsive": True})
        else:
            st.info("Not enough options data to build IV surface.")
    except Exception as e:
        st.warning(f"Could not build IV surface: {e}")
```

- [ ] **Step 2: Verify page loads**

Navigate to Options Lab. Change the model radio button. Expected: Model Comparison table and payoff diagram update. Greeks panel updates.

- [ ] **Step 3: Commit**

```bash
git add pages/4_Options_Lab.py
git commit -m "feat: options lab with 3-model comparison, Greeks, payoff diagram, IV surface"
```

---

## Task 15: Predictions Page

**Files:**
- Create: `pages/5_Predictions.py`

- [ ] **Step 1: Create pages/5_Predictions.py**

`pages/5_Predictions.py`:
```python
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

# --- Sidebar controls ---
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
days_axis = np.arange(0, horizon + 1)
date_labels = pd.date_range(start=pd.Timestamp.today(), periods=horizon + 1, freq="B")

# --- Summary metrics ---
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Current Price", f"${current_price:.2f}")
col2.metric("P10 (Pessimistic)", f"${result['p10']:.2f}",
            delta=f"{(result['p10']/current_price - 1)*100:+.1f}%")
col3.metric("P50 (Median)", f"${result['p50']:.2f}",
            delta=f"{(result['p50']/current_price - 1)*100:+.1f}%")
col4.metric("P90 (Optimistic)", f"${result['p90']:.2f}",
            delta=f"{(result['p90']/current_price - 1)*100:+.1f}%")
col5.metric("Expected Value", f"${result['mean']:.2f}",
            delta=f"{(result['mean']/current_price - 1)*100:+.1f}%")

# --- Fan chart ---
st.subheader(f"Monte Carlo Fan Chart — {horizon}-Day Forecast ({n_paths:,} paths)")

sample_idx = np.random.choice(n_paths, min(200, n_paths), replace=False)
sample_paths = paths[sample_idx]

fig = go.Figure()

# Draw 200 sample paths (faint)
for path in sample_paths:
    fig.add_trace(go.Scatter(
        x=date_labels, y=path, mode="lines",
        line=dict(color="rgba(0,212,170,0.05)", width=0.5),
        showlegend=False, hoverinfo="skip",
    ))

# Percentile cones
p10_series = np.percentile(paths, 10, axis=0)
p25_series = np.percentile(paths, 25, axis=0)
p50_series = np.percentile(paths, 50, axis=0)
p75_series = np.percentile(paths, 75, axis=0)
p90_series = np.percentile(paths, 90, axis=0)

fig.add_trace(go.Scatter(x=date_labels, y=p90_series, mode="lines",
                          line=dict(color="rgba(0,212,170,0)", width=0), showlegend=False))
fig.add_trace(go.Scatter(x=date_labels, y=p10_series, mode="lines",
                          line=dict(color="rgba(0,212,170,0)", width=0),
                          fill="tonexty", fillcolor="rgba(0,212,170,0.10)",
                          name="P10–P90 Range"))
fig.add_trace(go.Scatter(x=date_labels, y=p75_series, mode="lines",
                          line=dict(color="rgba(0,212,170,0)", width=0), showlegend=False))
fig.add_trace(go.Scatter(x=date_labels, y=p25_series, mode="lines",
                          line=dict(color="rgba(0,212,170,0)", width=0),
                          fill="tonexty", fillcolor="rgba(0,212,170,0.15)",
                          name="P25–P75 Range"))
fig.add_trace(go.Scatter(x=date_labels, y=p50_series, mode="lines",
                          line=dict(color="#00D4AA", width=2.5),
                          name="Median Path"))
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

# --- Probability Table ---
st.divider()
st.subheader("Probability Analysis")

price_targets = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
terminal = paths[:, -1]

prob_rows = []
for mult in price_targets:
    target = current_price * mult
    p_above = float(np.mean(terminal > target))
    p_below = 1.0 - p_above
    prob_rows.append({
        "Price Target": f"${target:.2f}",
        "Change": f"{(mult - 1)*100:+.0f}%",
        f"P(above in {horizon}d)": f"{p_above*100:.1f}%",
        f"P(below in {horizon}d)": f"{p_below*100:.1f}%",
    })

st.dataframe(pd.DataFrame(prob_rows), use_container_width=True, hide_index=True)

# --- Terminal distribution ---
st.divider()
st.subheader("Terminal Price Distribution")

fig_hist = go.Figure()
fig_hist.add_trace(go.Histogram(
    x=terminal, nbinsx=100, name="Simulated terminal prices",
    marker_color="#00D4AA", opacity=0.7,
))
fig_hist.add_vline(x=current_price, line_dash="dot", line_color="#FFD700",
                   annotation_text="Current")
fig_hist.add_vline(x=result["p50"], line_dash="dash", line_color="#00D4AA",
                   annotation_text="Median")
fig_hist.update_layout(
    height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color="#FAFAFA", margin=dict(t=20, b=20),
    xaxis_title=f"Price in {horizon} days ($)", yaxis_title="Frequency",
)
fig_hist.update_xaxes(gridcolor="#2A2D3A")
fig_hist.update_yaxes(gridcolor="#2A2D3A")

st.plotly_chart(fig_hist, use_container_width=True, config={"responsive": True})
```

- [ ] **Step 2: Verify page loads and fan chart renders**

Navigate to Predictions. Change path count to 5,000. Expected: Fan chart redraws with percentile cones and probability table updates.

- [ ] **Step 3: Commit**

```bash
git add pages/5_Predictions.py
git commit -m "feat: predictions page with Monte Carlo fan chart, probability table, terminal distribution"
```

---

## Task 16: Final Polish and Deployment Prep

**Files:**
- Create: `README.md`
- Update: `.claude/launch.json`
- Create: `.streamlit/secrets.toml.example`

- [ ] **Step 1: Create README.md**

`README.md`:
```markdown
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
```

- [ ] **Step 2: Update .claude/launch.json**

`C:/Users/edwin/OneDrive/Desktop/Claude/Coding/.claude/launch.json`:
```json
{
  "version": "0.0.1",
  "configurations": [
    {
      "name": "nba-predictor (Flask)",
      "runtimeExecutable": "python",
      "runtimeArgs": ["-m", "src.app"],
      "port": 5000
    },
    {
      "name": "stock-analyzer (Streamlit)",
      "runtimeExecutable": "streamlit",
      "runtimeArgs": ["run", "stock-analyzer/app.py", "--server.port", "8501"],
      "port": 8501
    }
  ]
}
```

- [ ] **Step 3: Run the final full test suite**

```bash
pytest tests/ -v
```

Expected: All 43+ tests pass.

- [ ] **Step 4: Final commit**

```bash
git add .
git commit -m "feat: complete stock analyzer — fundamentals, technicals, options pricing, Monte Carlo predictions"
```

---

## Self-Review Checklist

- [x] **Spec coverage**: All 5 pages covered (Tasks 11-15). All 3 option pricing models covered (Tasks 6-8). Signal aggregator covered (Task 9). Data engine covered (Tasks 2-3). Fundamental/technical analysis covered (Tasks 4-5).
- [x] **No placeholders**: All code blocks are complete. No TBD or TODO.
- [x] **Type consistency**: `DataFetcher` returned types match usage in pages. `BlackScholes.price()` signature is consistent across Tasks 6, 11, 14. `MonteCarlo.forecast_price()` return keys (`p10`, `p50`, `p90`, `paths`) match usage in Tasks 9 and 15. `FundamentalAnalyzer.score()` returns `(float, dict)` tuple — used correctly in Tasks 4 and 12.
- [x] **Dividend yield**: `q` parameter present in all three option pricing models and pulled from `fundamentals["dividend_yield"]` in pages.
- [x] **Error handling**: Each page checks `session_state` for ticker/data and stops gracefully if missing. API failures return `None` per spec.
