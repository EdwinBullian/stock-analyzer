import math
import numpy as np


class BinomialTree:
    def __init__(self, n_steps: int = 100):
        self.n_steps = n_steps

    def price(self, S: float, K: float, T: float, r: float, sigma: float,
              q: float, flag: str, option_type: str = 'european') -> float:
        if T <= 0:
            raise ValueError("Option is expired (T must be > 0)")

        n = self.n_steps
        dt = T / n
        u = math.exp(sigma * math.sqrt(dt))
        d = 1.0 / u
        p = (math.exp((r - q) * dt) - d) / (u - d)
        discount = math.exp(-r * dt)

        j = np.arange(0, n + 1)
        stock_T = S * (d ** (n - j)) * (u ** j)

        if flag == 'c':
            option = np.maximum(stock_T - K, 0.0)
        else:
            option = np.maximum(K - stock_T, 0.0)

        for i in range(n - 1, -1, -1):
            j_i = np.arange(0, i + 1)
            stock_i = S * (d ** (i - j_i)) * (u ** j_i)
            option = discount * (p * option[1:i + 2] + (1 - p) * option[0:i + 1])
            if option_type == 'american':
                if flag == 'c':
                    intrinsic = np.maximum(stock_i - K, 0.0)
                else:
                    intrinsic = np.maximum(K - stock_i, 0.0)
                option = np.maximum(option, intrinsic)

        return float(option[0])
