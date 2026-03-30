import json
import time
import hashlib
from pathlib import Path


class Cache:
    def __init__(self, cache_dir: str | Path = ".cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, ticker: str, data_type: str) -> Path:
        key = hashlib.md5(f"{ticker}:{data_type}".encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def get(self, ticker: str, data_type: str):
        path = self._path(ticker, data_type)
        if not path.exists():
            return None
        try:
            with open(path) as f:
                entry = json.load(f)
            if time.time() > entry["expires_at"]:
                path.unlink(missing_ok=True)
                return None
            return entry["data"]
        except (json.JSONDecodeError, KeyError):
            path.unlink(missing_ok=True)
            return None

    def set(self, ticker: str, data_type: str, data, ttl_seconds: int):
        path = self._path(ticker, data_type)
        entry = {"expires_at": time.time() + ttl_seconds, "data": data}
        with open(path, "w") as f:
            json.dump(entry, f)
