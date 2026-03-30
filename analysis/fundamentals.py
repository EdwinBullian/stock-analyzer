from typing import Any


def score_metric(value: Any, low_good: bool, min_val: float, max_val: float) -> float:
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

        pe = score_metric(fundamentals.get("pe_ratio"), low_good=True, min_val=5, max_val=60)
        pb = score_metric(fundamentals.get("pb_ratio"), low_good=True, min_val=0.5, max_val=15)
        ps = score_metric(fundamentals.get("ps_ratio"), low_good=True, min_val=0.5, max_val=20)
        ev_ebitda = score_metric(fundamentals.get("ev_ebitda"), low_good=True, min_val=4, max_val=40)
        valuation = round((pe + pb + ps + ev_ebitda) / 4, 1)

        roe = score_metric(fundamentals.get("roe"), low_good=False, min_val=-0.2, max_val=0.6)
        roa = score_metric(fundamentals.get("roa"), low_good=False, min_val=-0.1, max_val=0.3)
        gross_m = score_metric(fundamentals.get("gross_margin"), low_good=False, min_val=0, max_val=0.8)
        net_m = score_metric(fundamentals.get("net_margin"), low_good=False, min_val=-0.2, max_val=0.4)
        profitability = round((roe + roa + gross_m + net_m) / 4, 1)

        rev_growth = score_metric(fundamentals.get("revenue_growth"), low_good=False, min_val=-0.3, max_val=0.4)
        earn_growth = score_metric(fundamentals.get("earnings_growth"), low_good=False, min_val=-0.5, max_val=0.5)
        growth = round((rev_growth + earn_growth) / 2, 1)

        de = score_metric(fundamentals.get("debt_to_equity"), low_good=True, min_val=0, max_val=300)
        cr = score_metric(fundamentals.get("current_ratio"), low_good=False, min_val=0.5, max_val=3.0)
        health = round((de + cr) / 2, 1)

        composite = round(
            valuation * 0.30 + profitability * 0.35 + growth * 0.20 + health * 0.15, 1
        )
        breakdown = {"valuation": valuation, "profitability": profitability, "growth": growth, "health": health}
        return composite, breakdown
