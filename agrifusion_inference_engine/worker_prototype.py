"""Isolated Option D CPU inference worker prototype (Stage 4E).

Future queue architecture: AgriFusion -> FastAPI -> Redis (`ai_soil_inference`) -> CPU Worker.
STRICTLY ISOLATED IN STEP 4:
- Uses an in-memory local queue (`LocalTestQueue`) ONLY.
- Disabled Redis adapter stub exists behind `ENABLE_REDIS_ADAPTER=False` (default OFF).
- NEVER connects to existing production Redis, NEVER creates production jobs.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from . import JOB_CONTRACT_VERSION
from .registry import EXPECTED_MODEL_IDS

FUTURE_QUEUE_NAME = "ai_soil_inference"
ENABLE_REDIS_ADAPTER = False  # Hard default OFF in Phase 8 Step 4
MAX_REQUEST_BYTES = 1_048_576  # 1 MiB safe request payload cap
ALLOWED_FIXTURE_RE = re.compile(r"^[a-zA-Z0-9_\-]{3,64}$")
ALLOWED_JOB_KEYS = frozenset({
    "request_id",
    "contract_version",
    "model_id",
    "fixture_ref",
    "feature_schema_version",
    "request_timestamp_utc",
    "execution_mode",
    "timeout_s",
    "experimental_authorized",
})


class JobValidationError(ValueError):
    """Raised when an incoming worker job violates the strict job contract."""


def validate_worker_job(job: Any, *, seen_ids: set[str] | None = None) -> dict[str, Any]:
    """Validate versioned job payload, rejecting traversal, unknown models, prod mode & dup IDs."""
    if not isinstance(job, dict):
        raise JobValidationError("Job payload must be a JSON object (dict)")
    raw_bytes = len(json.dumps(job, allow_nan=False).encode("utf-8"))
    if raw_bytes > MAX_REQUEST_BYTES:
        raise JobValidationError(f"Job payload too large: {raw_bytes} > {MAX_REQUEST_BYTES}")
    unexpected = sorted(set(job.keys()) - ALLOWED_JOB_KEYS)
    if unexpected:
        raise JobValidationError(f"Unexpected/executable payload keys rejected: {unexpected}")
    missing = sorted(ALLOWED_JOB_KEYS - set(job.keys()))
    if missing:
        raise JobValidationError(f"Missing required job keys: {missing}")

    rid = str(job["request_id"])
    if not ALLOWED_FIXTURE_RE.match(rid):
        raise JobValidationError(f"Invalid request_id format: {rid!r}")
    if seen_ids is not None and rid in seen_ids:
        raise JobValidationError(f"Duplicate job request_id rejected: {rid!r}")

    if job["contract_version"] != JOB_CONTRACT_VERSION:
        raise JobValidationError(f"Unsupported job contract_version: {job['contract_version']!r}")
    if job["model_id"] not in EXPECTED_MODEL_IDS:
        raise JobValidationError(f"Unknown or unapproved model_id: {job['model_id']!r}")

    fref = str(job["fixture_ref"])
    if "/" in fref or "\\" in fref or ".." in fref or not ALLOWED_FIXTURE_RE.match(fref):
        raise JobValidationError(f"Arbitrary/unsafe fixture_ref path rejected: {fref!r}")

    if job["feature_schema_version"] != "8.2.0-v1":
        raise JobValidationError(f"Unsupported feature_schema_version: {job['feature_schema_version']!r}")
    if job["execution_mode"] != "offline_experimental":
        raise JobValidationError(f"Unapproved execution_mode rejected: {job['execution_mode']!r}")
    if job["experimental_authorized"] is not True:
        raise JobValidationError("experimental_authorized must be True")
    timeout_s = float(job["timeout_s"])
    if not (0.1 <= timeout_s <= 120.0):
        raise JobValidationError(f"Invalid timeout_s: {timeout_s}")
    return dict(job)


class DisabledRedisAdapter:
    """Placeholder disabled Redis queue adapter — NEVER connects in Phase 8 Step 4."""

    def __init__(self, queue_name: str = FUTURE_QUEUE_NAME, enabled: bool = ENABLE_REDIS_ADAPTER) -> None:
        self.queue_name = queue_name
        self.enabled = bool(enabled)
        if self.enabled:
            raise RuntimeError("Redis adapter is disabled by policy during Phase 8 Step 4 (no production queue jobs).")

    def enqueue(self, _job: dict[str, Any]) -> None:
        raise RuntimeError("Redis adapter disabled during Phase 8 Step 4.")


class LocalTestQueue:
    """Thread-safe in-memory queue for isolated Option D worker prototype testing."""

    def __init__(self, queue_name: str = f"mock:{FUTURE_QUEUE_NAME}") -> None:
        self.queue_name = queue_name
        self._q: queue.Queue[dict[str, Any]] = queue.Queue()

    def enqueue(self, job: dict[str, Any]) -> None:
        self._q.put(job)

    def dequeue(self, timeout_s: float = 0.2) -> dict[str, Any] | None:
        try:
            return self._q.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def size(self) -> int:
        return self._q.qsize()


class PrototypeCPUWorker:
    """Isolated queue-independent CPU worker (concurrency=1 default, timeout, idempotency, clean shutdown)."""

    def __init__(
        self,
        in_queue: LocalTestQueue,
        handler_fn: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        concurrency: int = 1,
    ) -> None:
        self.queue = in_queue
        self.handler_fn = handler_fn
        self.concurrency = max(1, int(concurrency))
        self._stop_event = threading.Event()
        self._seen_ids: set[str] = set()
        self._results: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=self.concurrency)
        self._thread: threading.Thread | None = None

    def process_one(self, job_raw: Any) -> dict[str, Any]:
        """Validate, deduplicate, execute with timeout, and store structured outcome."""
        t0 = time.perf_counter()
        rid = job_raw.get("request_id", "unknown") if isinstance(job_raw, dict) else "unknown"
        try:
            with self._lock:
                job = validate_worker_job(job_raw, seen_ids=self._seen_ids)
                self._seen_ids.add(job["request_id"])
                rid = job["request_id"]
        except Exception as exc:
            out = {
                "request_id": str(rid),
                "status": "REJECTED",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:200],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            return out

        fut = self._pool.submit(self.handler_fn, job)
        try:
            payload = fut.result(timeout=float(job["timeout_s"]))
            out = {
                "request_id": rid,
                "status": "SUCCEEDED",
                "model_id": job["model_id"],
                "result": payload,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        except FuturesTimeoutError:
            fut.cancel()
            out = {
                "request_id": rid,
                "status": "TIMED_OUT",
                "model_id": job["model_id"],
                "timeout_s": job["timeout_s"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            out = {
                "request_id": rid,
                "status": "FAILED",
                "model_id": job["model_id"],
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:200],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        with self._lock:
            self._results[rid] = out
        return out

    def start_background(self) -> None:
        def _loop() -> None:
            while not self._stop_event.is_set():
                job = self.queue.dequeue(timeout_s=0.1)
                if job is None:
                    continue
                self.process_one(job)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop_gracefully(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        self._pool.shutdown(wait=False, cancel_futures=True)

    def results(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self._results)
