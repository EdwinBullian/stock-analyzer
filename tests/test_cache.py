import time
import pytest
from data.cache import Cache


def test_cache_miss_returns_none(tmp_path):
    cache = Cache(cache_dir=tmp_path)
    assert cache.get("AAPL", "price") is None


def test_cache_hit_returns_data(tmp_path):
    cache = Cache(cache_dir=tmp_path)
    cache.set("AAPL", "price", {"close": 150.0}, ttl_seconds=60)
    result = cache.get("AAPL", "price")
    assert result == {"close": 150.0}


def test_cache_expired_returns_none(tmp_path):
    cache = Cache(cache_dir=tmp_path)
    cache.set("AAPL", "price", {"close": 150.0}, ttl_seconds=1)
    time.sleep(1.1)
    assert cache.get("AAPL", "price") is None


def test_cache_different_keys_isolated(tmp_path):
    cache = Cache(cache_dir=tmp_path)
    cache.set("AAPL", "price", {"close": 150.0}, ttl_seconds=60)
    cache.set("MSFT", "price", {"close": 300.0}, ttl_seconds=60)
    assert cache.get("AAPL", "price") == {"close": 150.0}
    assert cache.get("MSFT", "price") == {"close": 300.0}
