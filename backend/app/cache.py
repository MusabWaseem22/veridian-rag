from __future__ import annotations

import json
import redis

from app.config import settings


class QueryCache:
    def __init__(self):
        self._local_cache: dict[str, str] = {}
        self._redis = None
        try:
            self._redis = redis.from_url(settings.redis_url, decode_responses=True)
            self._redis.ping()
        except Exception:
            self._redis = None

    def get(self, key: str):
        if self._redis:
            value = self._redis.get(key)
            return json.loads(value) if value else None
        if key in self._local_cache:
            return json.loads(self._local_cache[key])
        return None

    def set(self, key: str, value: dict, ttl_seconds: int = 600):
        payload = json.dumps(value)
        if self._redis:
            self._redis.setex(key, ttl_seconds, payload)
            return
        self._local_cache[key] = payload
