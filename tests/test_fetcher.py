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
    assert result == 0.05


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
