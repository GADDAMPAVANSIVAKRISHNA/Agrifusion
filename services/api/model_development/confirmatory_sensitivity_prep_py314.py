"""Phase 7 Step 4 — Sensitivity PyTorch Input Preparation (Python 3.14).

Builds strictly pre-collection sensitivity `.npz` bundles for all 5 PyTorch models:
- S6_D01_oc_pct_clean
- S7_M03
- S6_D01_ph_clean
- S7_M05
- S6_D05_moddrop15_ph_clean

Scenarios:
1. strict_shifted90_wx_pre_day0_sat (full [d-90, d-1] weather + Day-0-excluded fixed-window sequences)
2. strict_truncated89_wx_pre_day0_sat (fixed-window [d-89, d-1] weather + Day-0-excluded fixed-window sequences)
3. sat_only_day0_excluded_inclusive_wx (sequence models only: inclusive [d-89, d] weather + Day-0-excluded sequences)

Uses ONLY frozen preprocessors inside `confirmatory_torch_firewall()`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\OpenFarm\OpenFarm")
API_DIR = ROOT / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from model_development.confirmatory_compatibility import (  # noqa: E402
    _load_frozen_torch_preprocessor,
    confirmatory_torch_firewall,
)
from model_development.temporal_dataset import SENSOR_CAPS, pack_sequences_from_df  # noqa: E402

PROHIBITED_TARGET_COLS = frozenset({
    "ph_clean", "oc_pct_clean", "soc_g_kg_standardized",
    "avail_n_kg_ha_clean", "avail_p_kg_ha_clean", "avail_k_kg_ha_clean",
    "ec_ds_m_clean", "s_mg_kg_standardized", "zn_mg_kg_standardized",
    "fe_mg_kg_standardized", "cu_mg_kg_standardized", "mn_mg_kg_standardized",
    "b_mg_kg_standardized", "lab_vec_12_hash",
})

STEP2_DIR = ROOT / "services/api/model_development/phase7_step2_output"
STEP3_DIR = ROOT / "services/api/model_development/phase7_step3_output"
SENS_DIR = ROOT / "services/api/model_development/phase7_step4_output/sensitivity"
PREP_OUT = SENS_DIR / "prepared_inputs"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _transform_and_save(
    model_id: str,
    prep: Any,
    is_mt: bool,
    stat_df: pd.DataFrame,
    packed_seq: dict[str, dict[str, np.ndarray]] | None,
    uids: list[str],
    out_path: Path,
) -> dict[str, Any]:
    base_prep = prep.base if is_mt else prep
    seq_sensors = tuple(base_prep.seq_sensors)
    static_cols = list(base_prep.static_cols)
    idx = np.arange(len(stat_df), dtype=np.int64)

    static_arr = base_prep.transform_static(stat_df, idx)
    assert static_arr.shape == (948, base_prep.static_out_dim)
    assert np.isfinite(static_arr).all()

    save_dict: dict[str, Any] = {
        "sample_uid": np.asarray(uids),
        "static": static_arr,
        "static_cols": np.asarray(static_cols),
    }
    if seq_sensors:
        assert packed_seq is not None
        seq_out = base_prep.transform_sequences(packed_seq, idx)
        for s in seq_sensors:
            assert np.isfinite(seq_out[s]["x"]).all()
            assert not (seq_out[s]["time_rel"][seq_out[s]["pad_mask"]] == 0.0).any(), f"Day-0 found in {s} for {out_path.name}"
            save_dict[f"{s}_x"] = seq_out[s]["x"]
            save_dict[f"{s}_pad_mask"] = seq_out[s]["pad_mask"]
            save_dict[f"{s}_time_rel"] = seq_out[s]["time_rel"]
            save_dict[f"{s}_avail"] = seq_out[s]["avail"]
            assert float(np.max(np.abs(seq_out[s]["time_rel"]))) <= 60.0 + 1e-6

    np.savez_compressed(out_path, **save_dict)
    return {
        "path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": _sha256_file(out_path),
        "static_shape": list(static_arr.shape),
        "seq_sensors": list(seq_sensors),
    }


def main() -> int:
    PREP_OUT.mkdir(parents=True, exist_ok=True)
    stat_df = pq.read_table(STEP2_DIR / "features/static/AGRIFUSION_CONFIRMATORY_STATIC_44.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
    seq_orig = pq.read_table(STEP2_DIR / "features/temporal/AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
    seq_d0 = pq.read_table(STEP3_DIR / "sensitivity/AGRIFUSION_CONFIRMATORY_TEMPORAL_SEQUENCES_DAY0_EXCLUDED.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
    wx90_df = pq.read_table(SENS_DIR / "confirmatory_wx_90d_shifted.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)
    wx89_df = pq.read_table(SENS_DIR / "confirmatory_wx_89d_truncated.parquet").to_pandas().sort_values("sample_uid").reset_index(drop=True)

    for name, df in [("stat", stat_df), ("seq_orig", seq_orig), ("seq_d0", seq_d0), ("wx90", wx90_df), ("wx89", wx89_df)]:
        leak = set(df.columns) & PROHIBITED_TARGET_COLS
        if leak:
            raise RuntimeError(f"Forbidden target leak in {name}: {leak}")
        assert len(df) == 948
        assert list(df["sample_uid"]) == list(stat_df["sample_uid"])

    wx_cols = [c for c in stat_df.columns if c.startswith("wx_")]
    uids = stat_df["sample_uid"].astype(str).tolist()

    stat_90 = stat_df.copy()
    stat_89 = stat_df.copy()
    for c in wx_cols:
        stat_90[c] = wx90_df[c].to_numpy()
        stat_89[c] = wx89_df[c].to_numpy()

    torch_specs = [
        ("S6_D01_oc_pct_clean", ROOT / "services/api/model_development/phase6_step6_output/models/D01_oc_pct_clean_s42", False),
        ("S7_M03", ROOT / "services/api/model_development/phase6_step7_output/models/M03_s42", True),
        ("S6_D01_ph_clean", ROOT / "services/api/model_development/phase6_step6_output/models/D01_ph_clean_s42", False),
        ("S7_M05", ROOT / "services/api/model_development/phase6_step7_output/models/M05_s42", True),
        ("S6_D05_moddrop15_ph_clean", ROOT / "services/api/model_development/phase6_step6_output/models/D05_ph_clean_moddrop15_s42", False),
    ]

    packed_orig = pack_sequences_from_df(seq_orig, caps=SENSOR_CAPS, enforce_cutoff_check=True)
    packed_d0 = pack_sequences_from_df(seq_d0, caps=SENSOR_CAPS, enforce_cutoff_check=True)

    manifest: dict[str, Any] = {}
    with confirmatory_torch_firewall():
        loaded = {}
        for mid, mdir, is_mt in torch_specs:
            _, prep, _ = _load_frozen_torch_preprocessor(mid, mdir, is_mt)
            loaded[mid] = (prep, is_mt)
            # First verify 0.0 parity vs existing Step 3 primary .npz
            base_prep = prep.base if is_mt else prep
            idx = np.arange(948, dtype=np.int64)
            st_check = base_prep.transform_static(stat_df, idx)
            z_step3 = np.load(STEP3_DIR / f"prepared_inputs/confirmatory_{mid}_inputs.npz")
            assert float(np.max(np.abs(st_check - z_step3["static"]))) == 0.0
            if base_prep.seq_sensors:
                seq_check = base_prep.transform_sequences(packed_orig, idx)
                for s in base_prep.seq_sensors:
                    assert float(np.max(np.abs(seq_check[s]["x"] - z_step3[f"{s}_x"]))) == 0.0

        scenarios = [
            ("strict_shifted90_wx_pre_day0_sat", stat_90, packed_d0, False),
            ("strict_truncated89_wx_pre_day0_sat", stat_89, packed_d0, False),
            ("sat_only_day0_excluded_inclusive_wx", stat_df, packed_d0, True),
        ]
        for scen_name, st_frame, p_seq, seq_only in scenarios:
            manifest[scen_name] = {}
            for mid, (prep, is_mt) in loaded.items():
                has_seq = bool((prep.base if is_mt else prep).seq_sensors)
                if seq_only and not has_seq:
                    continue
                out_p = PREP_OUT / f"{scen_name}__{mid}.npz"
                manifest[scen_name][mid] = _transform_and_save(mid, prep, is_mt, st_frame, p_seq, uids, out_p)

    (SENS_DIR / "sensitivity_prep_py314_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"parity_verified": True, "scenarios": list(manifest.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
