import numpy as np
import pytest
from options.monte_carlo import MonteCarlo


@pytest.fixture
def mc():
    return MonteCarlo(n_paths=5000, seed=42)


def test_call_price_positive(mc):
    price = mc.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert price > 0


def test_put_price_positive(mc):
    price = mc.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    assert price > 0


def test_call_put_parity_approximate(mc):
    import math
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.2, 0.0
    call = mc.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='c')
    put = mc.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='p')
    parity = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert abs((call - put) - parity) < 0.50


def test_known_price_approximate(mc):
    price = mc.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert abs(price - 10.45) < 1.00


def test_forecast_returns_dict(mc):
    result = mc.forecast_price(S=150.0, r=0.05, sigma=0.2, q=0.0, days=30)
    assert "paths" in result
    assert "p10" in result
    assert "p50" in result
    assert "p90" in result


def test_forecast_p10_lt_p50_lt_p90(mc):
    result = mc.forecast_price(S=150.0, r=0.05, sigma=0.2, q=0.0, days=30)
    assert result["p10"] < result["p50"] < result["p90"]


def test_forecast_paths_shape(mc):
    days = 30
    result = mc.forecast_price(S=150.0, r=0.05, sigma=0.2, q=0.0, days=days)
    assert result["paths"].shape[1] == days + 1


def test_forecast_starting_price(mc):
    S = 150.0
    result = mc.forecast_price(S=S, r=0.05, sigma=0.2, q=0.0, days=30)
    assert np.allclose(result["paths"][:, 0], S)


def test_probability_above(mc):
    prob = mc.probability_above(S=100.0, target=110.0, r=0.05, sigma=0.2, q=0.0, days=30)
    assert 0.0 < prob < 1.0


def test_probability_below(mc):
    prob = mc.probability_below(S=100.0, target=90.0, r=0.05, sigma=0.2, q=0.0, days=30)
    assert 0.0 < prob < 1.0
