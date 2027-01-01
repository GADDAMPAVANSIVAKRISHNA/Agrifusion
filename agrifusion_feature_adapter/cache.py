"""Isolated development-only cache using privacy-preserving hashed keys (Stage 2A)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import ADAPTER_VERSION, SCHEMA_VERSION


def make_privacy_safe_location_hash(lat: float, lon: float, *, precision_decimals: int = 6) -> str:
    """Hash rounded WGS84 coordinates to avoid raw lat/lon in cache keys, filenames, or logs."""
    token = f"{round(float(lat), precision_decimals):.{precision_decimals}f}|{round(float(lon), precision_decimals):.{precision_decimals}f}"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:24]


def build_cache_key(
    *,
    source_dataset_id: str,
    extraction_config_hash: str,
    reference_date: str,
    spatial_sampling_spec: str,
    processing_method: str,
    location_hash: str,
    adapter_version: str = ADAPTER_VERSION,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Build deterministic SHA-256 cache key accounting for all provenance dimensions."""
    canonical = json.dumps(
        {
            "source_dataset_id": source_dataset_id,
            "adapter_version": adapter_version,
            "extraction_config_hash": extraction_config_hash,
            "reference_date": str(reference_date)[:10],
            "spatial_sampling_spec": spatial_sampling_spec,
            "processing_method": processing_method,
            "schema_version": schema_version,
            "location_hash": location_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def hash_config(cfg: dict[str, Any]) -> str:
    raw = json.dumps(cfg, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class AdapterCache:
    """Thread-safe isolated SQLite cache (never touches production MinIO or DB)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS adapter_kv ("
            "namespace TEXT NOT NULL, "
            "cache_key TEXT NOT NULL, "
            "payload_json TEXT NOT NULL, "
            "payload_sha256 TEXT NOT NULL, "
            "created_at_utc TEXT NOT NULL, "
            "PRIMARY KEY (namespace, cache_key))"
        )
        self._conn.commit()

    def get(self, namespace: str, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, payload_sha256 FROM adapter_kv WHERE namespace=? AND cache_key=?",
                (namespace, cache_key),
            ).fetchone()
        if not row:
            return None
        txt, expected_sha = row
        if hashlib.sha256(txt.encode("utf-8")).hexdigest() != expected_sha:
            raise RuntimeError(f"Adapter cache integrity mismatch for namespace={namespace} key={cache_key[:12]}")
        return json.loads(txt)

    def put(self, namespace: str, cache_key: str, payload: Any) -> str:
        txt = json.dumps(payload, allow_nan=False, sort_keys=True, default=str)
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT INTO adapter_kv (namespace, cache_key, payload_json, payload_sha256, created_at_utc) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(namespace, cache_key) DO UPDATE SET "
                "payload_json=excluded.payload_json, payload_sha256=excluded.payload_sha256, "
                "created_at_utc=excluded.created_at_utc",
                (namespace, cache_key, txt, sha, now),
            )
            self._conn.commit()
        return sha

    def stats(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT namespace, COUNT(*) FROM adapter_kv GROUP BY namespace"
            ).fetchall()
        return {str(k): int(v) for k, v in rows}

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ReadOnlyResearchCache:
    """Read-only accessor for pre-existing Phase 5 SQLite caches (zero writes possible)."""

    def __init__(self, era5_db_path: Path, sat_dem_db_path: Path, om_db_path: Path | None = None) -> None:
        self.era5_db_path = Path(era5_db_path)
        self.sat_dem_db_path = Path(sat_dem_db_path)
        self.om_db_path = Path(om_db_path) if om_db_path else None

    def _open_ro(self, path: Path) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)

    def get_era5_grid(self, lat: float, lon: float) -> dict[str, Any] | None:
        key = f"{round(float(lat), 1):.1f}|{round(float(lon), 1):.1f}"
        con = self._open_ro(self.era5_db_path)
        try:
            row = con.execute(
                "SELECT payload_json FROM kv_cache WHERE namespace='gee_era5_grid' AND cache_key=?",
                (key,),
            ).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            con.close()

    def get_open_meteo_grid(self, lat: float, lon: float) -> dict[str, Any] | None:
        if not self.om_db_path or not self.om_db_path.is_file():
            return None
        con = self._open_ro(self.om_db_path)
        try:
            # Inspect keys strictly via grid coordinates rounded to 0.1 deg
            row = con.execute(
                "SELECT rows_json, start_date, end_date FROM grid_weather "
                "WHERE ABS(lat_grid - ?) < 0.051 AND ABS(lon_grid - ?) < 0.051 LIMIT 1",
                (round(float(lat), 1), round(float(lon), 1)),
            ).fetchone()
            if not row:
                return None
            return {"rows": json.loads(row[0]), "start_date": row[1], "end_date": row[2]}
        except sqlite3.OperationalError:
            return None
        finally:
            con.close()

    def get_sat_dem_by_key_candidates(self, uid: str, lat: float, lon: float, ref_date: str) -> dict[str, Any] | None:
        """Look up existing Phase 5 cached `gee_sat_dem` dict without scanning unrelated rows."""
        key_cands = [
            f"{uid}|{ref_date[:10]}",
            f"{round(float(lat), 6):.6f}|{round(float(lon), 6):.6f}|{ref_date[:10]}",
        ]
        con = self._open_ro(self.sat_dem_db_path)
        try:
            for k in key_cands:
                row = con.execute(
                    "SELECT payload_json FROM kv_cache WHERE namespace='gee_sat_dem' AND cache_key=?",
                    (k,),
                ).fetchone()
                if row:
                    return json.loads(row[0])
            # Fallback prefix match on uid only
            row = con.execute(
                "SELECT payload_json FROM kv_cache WHERE namespace='gee_sat_dem' AND cache_key LIKE ? LIMIT 1",
                (f"{uid}%",),
            ).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            con.close()
