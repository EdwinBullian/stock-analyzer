import pytest
from analysis.fundamentals import FundamentalAnalyzer, score_metric


def test_score_metric_low_pe_scores_high():
    assert score_metric(10.0, low_good=True, min_val=5, max_val=50) > 70


def test_score_metric_high_pe_scores_low():
    assert score_metric(45.0, low_good=True, min_val=5, max_val=50) < 30


def test_score_metric_high_roe_scores_high():
    assert score_metric(0.40, low_good=False, min_val=0, max_val=0.5) > 70


def test_score_metric_none_returns_50():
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
