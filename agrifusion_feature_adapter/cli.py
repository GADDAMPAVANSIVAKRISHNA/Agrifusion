"""Local command-line testing interface for `agrifusion_feature_adapter` (Stage 2A).

Supports:
- `verify-schema`: Validate frozen 126/44/82 contracts against authoritative JSONs.
- `availability-check`: Evaluate date/lag availability policy (no network needed).
- `offline-parity`: Run cached dev-only structural/offline parity verification summary.
- `fresh-extract`: Controlled GEE extraction smoke check (requires `--confirm-budget`, capped <= 20).
- `benchmark-resources`: Measure adapter-only CPU/memory footprint (zero model weights loaded).

Strictly NO inference, NO Redis jobs, NO DB writes, NO production API endpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from datetime import date
from pathlib import Path
from typing import Any

from .contracts import load_frozen_feature_contract
from .gee_extractor import MAX_FRESH_LOCATIONS_CAP
from .validators import ReferenceDateMode, validate_reference_date


def cmd_verify_schema(_args: argparse.Namespace) -> int:
    contract = load_frozen_feature_contract()
    summary = {
        "status": "OK",
        "contract_version": contract["contract_version"],
        "counts": contract["counts"],
        "prohibited_count": len(contract["prohibited_as_predictors"]),
        "tiers": contract["approved_engineering_tiers"],
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


def cmd_availability_check(args: argparse.Namespace) -> int:
    mode = ReferenceDateMode(args.mode)
    res = validate_reference_date(date.fromisoformat(args.ref_date), mode=mode)
    print(json.dumps(res, indent=2, allow_nan=False))
    return 0


def cmd_offline_parity(_args: argparse.Namespace) -> int:
    # Delegate to isolated Phase 8 Step 2 report artifact if present; never touches test/confirmatory
    rep = Path(__file__).resolve().parents[1] / "services" / "api" / "model_development" / "phase8_step2_output" / "logs" / "parity_summary.json"
    if not rep.is_file():
        print(json.dumps({"status": "NOT_YET_RUN", "hint": "Run phase8_step2_parity_runner.py first"}))
        return 1
    print(rep.read_text(encoding="utf-8"))
    return 0


def cmd_fresh_extract(args: argparse.Namespace) -> int:
    if args.max_locations > MAX_FRESH_LOCATIONS_CAP:
        print(json.dumps({"status": "REJECTED", "reason": f"max_locations={args.max_locations} exceeds hard cap {MAX_FRESH_LOCATIONS_CAP}"}))
        return 2
    if not args.confirm_budget:
        print(json.dumps({"status": "DRY_RUN", "reason": "Pass --confirm-budget to authorize GEE RPC calls", "cap": MAX_FRESH_LOCATIONS_CAP}))
        return 0
    print(json.dumps({"status": "USE_STAGE_2E_RUNNER", "note": "Fresh extraction is orchestrated by phase8_step2_fresh_runner.py with cache check & budget ledger"}))
    return 0


def cmd_benchmark_resources(_args: argparse.Namespace) -> int:
    tracemalloc.start()
    t0 = time.perf_counter()
    c = load_frozen_feature_contract()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cur_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(json.dumps({
        "status": "OK",
        "contract_features": c["counts"]["total_approved_predictors"],
        "contract_load_ms": round(elapsed_ms, 2),
        "python_tracemalloc_current_kb": round(cur_b / 1024.0, 2),
        "python_tracemalloc_peak_kb": round(peak_b / 1024.0, 2),
        "model_weights_loaded": False,
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agrifusion_feature_adapter", description="Isolated AgriFusion Feature Adapter CLI (Phase 8 Step 2 — NO inference)")
    sub = p.add_subparsers(dest="command", required=True)

    s1 = sub.add_parser("verify-schema", help="Verify frozen 126/44/82 contracts")
    s1.set_defaults(func=cmd_verify_schema)

    s2 = sub.add_parser("availability-check", help="Check reference-date availability policy")
    s2.add_argument("--ref-date", required=True, help="ISO date YYYY-MM-DD")
    s2.add_argument("--mode", default="legacy_research", choices=["legacy_research", "operational_strict"])
    s2.set_defaults(func=cmd_availability_check)

    s3 = sub.add_parser("offline-parity", help="Print latest offline cached parity summary")
    s3.set_defaults(func=cmd_offline_parity)

    s4 = sub.add_parser("fresh-extract", help="Guarded fresh GEE extraction gate")
    s4.add_argument("--max-locations", type=int, default=5)
    s4.add_argument("--confirm-budget", action="store_true")
    s4.set_defaults(func=cmd_fresh_extract)

    s5 = sub.add_parser("benchmark-resources", help="Measure adapter-only contract load RAM/latency")
    s5.set_defaults(func=cmd_benchmark_resources)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
