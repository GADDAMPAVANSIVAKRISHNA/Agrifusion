"""Local offline CLI for `agrifusion_reliability` (no HTTP server, no Redis, no DB writes)."""

from __future__ import annotations

import argparse
import json

from .calibration_readiness import compute_real_calibration_status, run_synthetic_conformal_self_test
from .contracts import build_reliability_contract


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agrifusion_reliability")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("contract-dump", help="Print strict versioned reliability contract JSON")
    sub.add_parser("calibration-status", help="Print authoritative Gate 10 calibration readiness status")
    sub.add_parser("synthetic-conformal-check", help="Run synthetic-only conformal software self-test")
    args = parser.parse_args(argv)

    if args.cmd == "contract-dump":
        print(json.dumps(build_reliability_contract(), indent=2, allow_nan=False))
    elif args.cmd == "calibration-status":
        print(json.dumps(compute_real_calibration_status(), indent=2, allow_nan=False))
    elif args.cmd == "synthetic-conformal-check":
        print(json.dumps(run_synthetic_conformal_self_test(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
