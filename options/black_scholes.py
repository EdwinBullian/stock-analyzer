from py_vollib.black_scholes import black_scholes as _bs_price
from py_vollib.black_scholes.greeks.analytical import (
    delta as _delta, gamma as _gamma,
    theta as _theta, vega as _vega, rho as _rho,
)


class BlackScholes:
    def _validate(self, T: float, sigma: float):
        if T <= 0:
            raise ValueError("Option is expired (T must be > 0)")
        if sigma <= 0:
            raise ValueError("volatility (sigma) must be > 0")

    def price(self, S: float, K: float, T: float, r: float,
              sigma: float, q: float, flag: str) -> float:
        self._validate(T, sigma)
        import math
        S_adj = S * math.exp(-q * T)
        return _bs_price(flag, S_adj, K, T, r, sigma)

    def greeks(self, S: float, K: float, T: float, r: float,
               sigma: float, q: float, flag: str) -> dict:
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
        if T <= 0 or market_price <= 0:
            return None
        try:
            from py_vollib.black_scholes.implied_volatility import implied_volatility as _iv
            import math
            S_adj = S * math.exp(-q * T)
            return _iv(market_price, S_adj, K, T, r, flag)
        except Exception:
            return None
