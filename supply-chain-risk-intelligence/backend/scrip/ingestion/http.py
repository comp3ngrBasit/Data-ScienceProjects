"""Resilient HTTP client used by every ingestion connector.

* exponential backoff with jitter on 429/5xx/network errors (honours Retry-After)
* raw-response cache on disk (content-addressed) so every pipeline run is reproducible
  and re-runnable offline; the cache key + timestamp are written to the provenance log
* never fabricates data: on failure it raises `SourceUnavailable`, which callers record
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from scrip.config import get_settings

log = logging.getLogger(__name__)
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


class SourceUnavailable(RuntimeError):
    """Raised when an upstream source cannot be reached after retries."""


@dataclass
class FetchResult:
    url: str
    params: dict[str, Any]
    status: int
    fetched_at: str
    from_cache: bool
    cache_path: Path
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


class HttpClient:
    def __init__(self, source: str, headers: dict[str, str] | None = None, cache_ttl_s: int = 6 * 3600):
        s = get_settings()
        self.source = source
        self.cache_dir = s.raw_dir / "api_cache" / source
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl_s = cache_ttl_s
        self.max_retries = s.http_max_retries
        self._client = httpx.Client(timeout=s.http_timeout_s, headers=headers or {}, follow_redirects=True)

    def _key(self, url: str, params: dict[str, Any]) -> str:
        blob = url + "?" + json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def get(self, url: str, params: dict[str, Any] | None = None, use_cache: bool = True) -> FetchResult:
        params = params or {}
        key = self._key(url, params)
        body_p, meta_p = self.cache_dir / f"{key}.body", self.cache_dir / f"{key}.meta.json"
        if use_cache and body_p.exists() and meta_p.exists():
            meta = json.loads(meta_p.read_text())
            age = time.time() - meta["epoch"]
            if age < self.cache_ttl_s:
                return FetchResult(url, params, meta["status"], meta["fetched_at"], True, body_p, body_p.read_bytes())

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = self._client.get(url, params=params)
                if r.status_code in RETRY_STATUS:
                    raise httpx.HTTPStatusError(f"retryable {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                now = datetime.now(timezone.utc).isoformat()
                body_p.write_bytes(r.content)
                meta_p.write_text(json.dumps({"url": str(r.url), "status": r.status_code, "fetched_at": now,
                                              "epoch": time.time(), "source": self.source}))
                return FetchResult(str(r.url), params, r.status_code, now, False, body_p, r.content)
            except (httpx.HTTPError, httpx.TransportError) as e:  # noqa: PERF203
                last_err = e
                resp = getattr(e, "response", None)
                if resp is not None and resp.status_code not in RETRY_STATUS:
                    break  # 4xx other than 408/425/429: do not retry
                wait = min(60.0, (2 ** attempt) + random.random())
                if resp is not None and resp.headers.get("Retry-After", "").isdigit():
                    wait = float(resp.headers["Retry-After"])
                log.warning("%s: attempt %d failed (%s); retrying in %.1fs", self.source, attempt + 1, e, wait)
                time.sleep(wait)
        # Stale cache is still *real* data: serve it but flag it.
        if body_p.exists() and meta_p.exists():
            meta = json.loads(meta_p.read_text())
            log.warning("%s: serving stale cache from %s", self.source, meta["fetched_at"])
            return FetchResult(url, params, meta["status"], meta["fetched_at"], True, body_p, body_p.read_bytes())
        raise SourceUnavailable(f"{self.source}: {url} unreachable: {last_err}")
