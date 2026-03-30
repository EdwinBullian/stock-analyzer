import pytest
from options.binomial import BinomialTree
from options.black_scholes import BlackScholes


@pytest.fixture
def bt():
    return BinomialTree(n_steps=200)


@pytest.fixture
def bs():
    return BlackScholes()


def test_call_price_positive(bt):
    price = bt.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    assert price > 0


def test_put_price_positive(bt):
    price = bt.price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    assert price > 0


def test_european_call_matches_black_scholes(bt, bs):
    params = dict(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='c')
    bt_price = bt.price(**params, option_type='european')
    bs_price = bs.price(**params)
    assert abs(bt_price - bs_price) < 0.10


def test_european_put_matches_black_scholes(bt, bs):
    params = dict(S=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    bt_price = bt.price(**params, option_type='european')
    bs_price = bs.price(**params)
    assert abs(bt_price - bs_price) < 0.10


def test_american_put_ge_european_put(bt):
    params = dict(S=100, K=105, T=1.0, r=0.05, sigma=0.2, q=0.0, flag='p')
    american = bt.price(**params, option_type='american')
    european = bt.price(**params, option_type='european')
    assert american >= european - 0.001


def test_call_put_parity_european(bt):
    import math
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.2, 0.0
    call = bt.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='c', option_type='european')
    put = bt.price(S=S, K=K, T=T, r=r, sigma=sigma, q=q, flag='p', option_type='european')
    parity = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert abs((call - put) - parity) < 0.10


def test_expired_option_raises(bt):
    with pytest.raises(ValueError, match="expired"):
        bt.price(S=100, K=100, T=0.0, r=0.05, sigma=0.2, q=0.0, flag='c')
