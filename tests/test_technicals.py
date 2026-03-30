import pandas as pd
import numpy as np
import pytest
from analysis.technicals import TechnicalAnalyzer


def make_trending_up_df(n=250):
    dates = pd.date_range("2024-01-01", periods=n)
    prices = np.linspace(100, 160, n) + np.random.default_rng(42).normal(0, 0.5, n)
    return pd.DataFrame({
        "Open": prices * 0.999, "High": prices * 1.005,
        "Low": prices * 0.995, "Close": prices,
        "Volume": np.full(n, 5_000_000),
    }, index=dates)


def make_trending_down_df(n=250):
    dates = pd.date_range("2024-01-01", periods=n)
    prices = np.linspace(160, 100, n) + np.random.default_rng(42).normal(0, 0.5, n)
    return pd.DataFrame({
        "Open": prices * 1.001, "High": prices * 1.005,
        "Low": prices * 0.995, "Close": prices,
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
    short_df = make_trending_up_df(n=10)
    score, _ = analyzer.score(short_df)
    assert score == 50
