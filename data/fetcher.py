import os
import json
from pathlib import Path
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from data.cache import Cache


def _make_serializable(obj):
    """Convert a dict so all values are JSON-serializable (handles Timestamps, etc.)."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serializable(i) for i in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if hasattr(obj, 'item'):  # numpy scalar
        return obj.item()
    return obj

load_dotenv()

TTL_PRICE = 900
TTL_FUNDAMENTALS = 86400
TTL_RISK_FREE = 3600
TTL_OPTIONS = 900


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

        serializable = df.reset_index()
        serializable = serializable.assign(**{
            col: serializable[col].astype(str)
            for col in serializable.columns
            if pd.api.types.is_datetime64_any_dtype(serializable[col])
        })
        self.cache.set(ticker, f"price_{period}", serializable.to_dict(orient="list"), TTL_PRICE)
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
        self.cache.set(ticker, "options", _make_serializable({
            "expirations": result["expirations"],
            "calls": chain.calls.to_dict(orient="list"),
            "puts": chain.puts.to_dict(orient="list"),
        }), TTL_OPTIONS)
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
            return 0.05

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
