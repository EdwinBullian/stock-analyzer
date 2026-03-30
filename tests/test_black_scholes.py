import pytest
from options.black_scholes import BlackScholes


@pytest.fixture
def bs():
    return BlackScholes()


def test_call_price_positive(bs):
    price = bs.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert price > 0


def test_put_price_positive(bs):
    price = bs.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    assert price > 0


def test_call_put_parity(bs):
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.2, 0.0
    call = bs.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='c')
    put = bs.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='p')
    import math
    parity = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert abs((call - put) - parity) < 0.01


def test_call_delta_between_0_and_1(bs):
    greeks = bs.greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert 0 < greeks["delta"] < 1


def test_put_delta_between_minus1_and_0(bs):
    greeks = bs.greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    assert -1 < greeks["delta"] < 0


def test_greeks_dict_has_all_keys(bs):
    greeks = bs.greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert all(k in greeks for k in ["delta", "gamma", "theta", "vega", "rho"])


def test_expired_option_raises(bs):
    with pytest.raises(ValueError, match="expired"):
        bs.price(S=100, K=100, T=0.0, r=0.05, sigma=0.2, q=0.0, flag='c')


def test_zero_volatility_raises(bs):
    with pytest.raises(ValueError, match="volatility"):
        bs.price(S=100, K=100, T=1.0, r=0.05, sigma=0.0, q=0.0, flag='c')


def test_known_price_atm_1yr(bs):
    price = bs.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert abs(price - 10.45) < 0.5
