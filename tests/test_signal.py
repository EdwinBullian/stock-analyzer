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
