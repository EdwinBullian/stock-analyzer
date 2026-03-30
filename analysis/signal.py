import numpy as np

THRESHOLDS = [
    (80, "Strong Buy"),
    (60, "Buy"),
    (40, "Hold"),
    (20, "Sell"),
    (0,  "Strong Sell"),
]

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
        pct_change = (median_forecast - current_price) / current_price
        if pct_change > 0.02:
            scaled = min((pct_change - 0.02) / 0.13, 1.0)
            return round(60 + scaled * 30, 1)
        elif pct_change < -0.02:
            scaled = min((-pct_change - 0.02) / 0.13, 1.0)
            return round(40 - scaled * 30, 1)
        else:
            return round(50 + pct_change * 400, 1)

    def options_sentiment_to_score(self, put_call_ratio: float, iv_percentile: float) -> float:
        pcr_score = max(0, min(100, 100 - (put_call_ratio - 0.5) / 0.8 * 60))
        iv_score = max(0, min(100, 100 - iv_percentile))
        return round((pcr_score * 0.6 + iv_score * 0.4), 1)

    def aggregate(
        self,
        fundamental_score: float,
        technical_score: float,
        options_sentiment_score: float,
        mc_outlook_score: float,
    ) -> dict:
        scores = np.array([fundamental_score, technical_score, options_sentiment_score, mc_outlook_score])
        composite = round(
            fundamental_score * WEIGHTS["fundamental"] +
            technical_score * WEIGHTS["technical"] +
            options_sentiment_score * WEIGHTS["options_sentiment"] +
            mc_outlook_score * WEIGHTS["mc_outlook"],
            1,
        )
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
