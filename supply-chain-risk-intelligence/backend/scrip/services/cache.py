"""Redis-backed cache with an in-process TTL fallback (so local runs need no Redis)."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from functools import wraps
from typing import Any

from scrip.config import get_settings

log = logging.getLogger(__name__)
_mem: dict[str, tuple[float, Any]] = {}
_redis = None


def _client():
    global _redis
    url = get_settings().redis_url
    if not url:
        return None
    if _redis is None:
        try:
            import redis
            _redis = redis.Redis.from_url(url, socket_timeout=1)
            _redis.ping()
        except Exception as e:  # noqa: BLE001
            log.warning("Redis unavailable (%s); using in-process cache", e)
            _redis = False
    return _redis or None


def get(key: str):
    r = _client()
    if r:
        v = r.get(key)
        return json.loads(v) if v else None
    hit = _mem.get(key)
    if hit and hit[0] > time.time():
        return hit[1]
    return None


def set(key: str, value, ttl: int = 600) -> None:  # noqa: A001
    r = _client()
    if r:
        r.setex(key, ttl, json.dumps(value, default=str))
    else:
        _mem[key] = (time.time() + ttl, value)


def clear() -> None:
    _mem.clear()
    r = _client()
    if r:
        for k in r.scan_iter("scrip:*"):
            r.delete(k)


def cached(prefix: str, ttl: int = 600):
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            key = "scrip:" + prefix + ":" + hashlib.sha1(json.dumps([args, kwargs], default=str, sort_keys=True)
                                                         .encode()).hexdigest()
            v = get(key)
            if v is not None:
                return v
            v = fn(*args, **kwargs)
            set(key, v, ttl)
            return v
        return wrapper
    return deco
