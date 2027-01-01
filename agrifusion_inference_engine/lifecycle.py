"""Thread-safe lazy model loading, bounded LRU cache & explicit lifecycle cleanup (Stage 4B)."""

from __future__ import annotations

import gc
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

import psutil


class BoundedModelCache:
    """Thread-safe bounded LRU cache preventing duplicate model loads and unbounded RAM growth."""

    def __init__(self, max_cached: int = 1) -> None:
        if max_cached < 1:
            raise ValueError("max_cached must be >= 1")
        self.max_cached = int(max_cached)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._stats: dict[str, int] = {"hits": 0, "misses": 0, "evictions": 0, "load_failures": 0}

    def get_or_load(self, model_id: str, loader_fn: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], bool, float]:
        """Return `(handle, cache_hit, load_time_ms)` with duplicate-load protection."""
        with self._lock:
            if model_id in self._cache:
                self._cache.move_to_end(model_id)
                self._stats["hits"] += 1
                return self._cache[model_id], True, 0.0

            self._stats["misses"] += 1
            proc = psutil.Process()
            rss_before = proc.memory_info().rss / (1024 ** 2)
            t0 = time.perf_counter()
            try:
                handle = loader_fn()
            except Exception:
                self._stats["load_failures"] += 1
                raise
            load_ms = (time.perf_counter() - t0) * 1000.0
            rss_after = proc.memory_info().rss / (1024 ** 2)
            handle["_load_ms"] = round(load_ms, 3)
            handle["_rss_delta_mb"] = round(rss_after - rss_before, 3)

            # Evict LRU entries BEFORE inserting if full
            while len(self._cache) >= self.max_cached:
                _, evicted = self._cache.popitem(last=False)
                evicted.clear()
                self._stats["evictions"] += 1
                gc.collect()

            self._cache[model_id] = handle
            return handle, False, load_ms

    def release(self, model_id: str) -> bool:
        with self._lock:
            item = self._cache.pop(model_id, None)
            if item is None:
                return False
            item.clear()
        gc.collect()
        return True

    def clear_all(self) -> int:
        with self._lock:
            n = len(self._cache)
            for item in self._cache.values():
                item.clear()
            self._cache.clear()
        gc.collect()
        return n

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_cached": self.max_cached,
                "currently_loaded": list(self._cache.keys()),
                "stats": dict(self._stats),
            }
