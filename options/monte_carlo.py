import numpy as np


class MonteCarlo:
    def __init__(self, n_paths: int = 10_000, seed: int | None = None):
        self.n_paths = n_paths
        self.rng = np.random.default_rng(seed)

    def _simulate_terminal(self, S: float, T: float, r: float,
                            sigma: float, q: float) -> np.ndarray:
        Z = self.rng.standard_normal(self.n_paths)
        return S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)

    def price(self, S: float, K: float, T: float, r: float,
              sigma: float, q: float, flag: str) -> float:
        S_T = self._simulate_terminal(S, T, r, sigma, q)
        if flag == 'c':
            payoffs = np.maximum(S_T - K, 0)
        else:
            payoffs = np.maximum(K - S_T, 0)
        return float(np.exp(-r * T) * np.mean(payoffs))

    def greeks(self, S: float, K: float, T: float, r: float,
               sigma: float, q: float, flag: str, bump: float = 0.01) -> dict:
        base = self.price(S, K, T, r, sigma, q, flag)
        price_up = self.price(S * (1 + bump), K, T, r, sigma, q, flag)
        price_dn = self.price(S * (1 - bump), K, T, r, sigma, q, flag)
        delta = (price_up - price_dn) / (2 * S * bump)
        gamma = (price_up - 2 * base + price_dn) / (S * bump) ** 2
        dt = 1 / 365
        if T > dt:
            price_t = self.price(S, K, T - dt, r, sigma, q, flag)
            theta = (price_t - base) / dt * dt
        else:
            theta = 0.0
        dsigma = 0.01
        price_vs = self.price(S, K, T, r, sigma + dsigma, q, flag)
        vega = (price_vs - base) / dsigma * 0.01
        dr = 0.01
        price_rr = self.price(S, K, T, r + dr, sigma, q, flag)
        rho = (price_rr - base) / dr * 0.01
        return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega, "rho": rho}

    def forecast_price(self, S: float, r: float, sigma: float,
                       q: float, days: int = 30) -> dict:
        dt = 1 / 252
        steps = days
        drift = (r - q - 0.5 * sigma ** 2) * dt
        diffusion = sigma * np.sqrt(dt)
        Z = self.rng.standard_normal((self.n_paths, steps))
        log_returns = drift + diffusion * Z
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
