"""Phase 6 Step 6: Leakage-safe temporal dataset, preprocessing & experiment dependency specs.

All parsing, normalization, imputation, and target scaling strictly fit on fold-training
indices ONLY (`primary_split == 'train'`). Never reads or exposes `primary_split == 'test'`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import Dataset

from model_development.temporal_audit import (
    MODALITY_MAPPING_DEFAULT,
    ROOT,
    SCHEMA_DEFAULT,
    SENSOR_SPECS,
    _safe_json_list,
    load_dev_sequences_and_fused,
)

APPROVED_TARGETS: dict[str, str] = {
    "ph_clean": "pH units",
    "oc_pct_clean": "percentage points",
}

SENSOR_CAPS: dict[str, int] = {
    "s1": 5,
    "s2": 32,
    "ls": 24,
}

# Physical self-contained floor for Landsat raw ST_B10 sequence items (no weather column referenced)
LS_LST_PHYSICAL_MIN_C = -5.0


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    name: str
    arch_family: str  # static_mlp | temporal_cnn | temporal_transformer | hybrid_cnn_transformer
    seq_sensors: tuple[str, ...]
    static_modalities: tuple[str, ...]
    uses_weather: bool
    uses_ls_lst_c_usable: bool
    description: str


EXPERIMENT_SPECS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        "D01",
        "Static weather plus terrain MLP",
        "static_mlp",
        (),
        ("weather", "terrain"),
        True,
        False,
        "Compact tabular MLP over 34 ERA5-Land weather + 10 DEM/MERIT terrain predictors (44 raw cols).",
    ),
    ExperimentSpec(
        "D02",
        "Full approved tabular feature MLP",
        "static_mlp",
        (),
        ("sentinel1", "sentinel2", "landsat", "weather", "terrain"),
        True,
        True,
        "Compact tabular MLP over all 126 approved static predictors across S1, S2, Landsat, weather, terrain.",
    ),
    ExperimentSpec(
        "D03",
        "Satellite sequence-only 1D Temporal CNN",
        "temporal_cnn",
        ("s1", "s2", "ls"),
        (),
        False,
        False,
        "1D Temporal CNN over ragged S1/S2/Landsat observation sequences + relative timestamps; strictly zero weather features.",
    ),
    ExperimentSpec(
        "D04",
        "Satellite sequence-only Temporal Transformer",
        "temporal_transformer",
        ("s1", "s2", "ls"),
        (),
        False,
        False,
        "Irregular-time Temporal Transformer over ragged S1/S2/Landsat sequences; strictly zero weather features.",
    ),
    ExperimentSpec(
        "D05",
        "Temporal CNN plus static weather and terrain",
        "temporal_cnn",
        ("s1", "s2", "ls"),
        ("weather", "terrain"),
        True,
        False,
        "Modality-specific 1D Temporal CNN encoders fused with static weather + terrain MLP branch.",
    ),
    ExperimentSpec(
        "D06",
        "Temporal Transformer plus static weather and terrain",
        "temporal_transformer",
        ("s1", "s2", "ls"),
        ("weather", "terrain"),
        True,
        False,
        "Modality-specific Temporal Transformer encoders fused with static weather + terrain MLP branch.",
    ),
    ExperimentSpec(
        "D07",
        "Hybrid Temporal CNN-Transformer plus static weather and terrain",
        "hybrid_cnn_transformer",
        ("s1", "s2", "ls"),
        ("weather", "terrain"),
        True,
        False,
        "Mask-aware 1D Temporal CNN followed by Temporal Transformer attention per sensor, fused with static weather + terrain.",
    ),
    ExperimentSpec(
        "D08",
        "Hybrid Temporal CNN-Transformer plus approved full static covariates",
        "hybrid_cnn_transformer",
        ("s1", "s2", "ls"),
        ("sentinel1", "sentinel2", "landsat", "weather", "terrain"),
        True,
        True,
        "Hybrid Temporal CNN-Transformer sequences fused with all 126 approved static covariates.",
    ),
)

EXPERIMENT_BY_ID: dict[str, ExperimentSpec] = {e.experiment_id: e for e in EXPERIMENT_SPECS}


def get_static_columns_for_experiment(
    exp: ExperimentSpec,
    schema_path: Path = SCHEMA_DEFAULT,
    mapping_path: Path = MODALITY_MAPPING_DEFAULT,
) -> list[str]:
    """Return exact sorted allowlisted static columns matching an ExperimentSpec."""
    if not exp.static_modalities:
        return []
    approved = set(json.loads(schema_path.read_text(encoding="utf-8"))["approved_predictors"])
    mod_map = json.loads(mapping_path.read_text(encoding="utf-8"))["predictors"]
    selected = sorted(
        col
        for col in approved
        if mod_map[col]["modality"] in set(exp.static_modalities)
    )
    if not exp.uses_weather:
        selected = [c for c in selected if mod_map[c]["modality"] != "weather"]
    if not exp.uses_ls_lst_c_usable:
        selected = [c for c in selected if c != "ls_lst_c_usable"]
    return selected


@dataclass
class PackedSequenceTensors:
    """In-memory pre-parsed padded sequence tensors for n dev samples."""

    values: dict[str, np.ndarray]        # sensor -> (N, T_max, C) float32
    channel_mask: dict[str, np.ndarray]  # sensor -> (N, T_max, C) float32 (1=valid channel, 0=missing/pad/QA-masked)
    pad_mask: dict[str, np.ndarray]      # sensor -> (N, T_max) bool (True=valid step, False=pad)
    time_offsets: dict[str, np.ndarray]  # sensor -> (N, T_max) float32 (days before sample_date)
    avail_mask: dict[str, np.ndarray]    # sensor -> (N,) float32 (1=has>=1 step, 0=completely missing)
    lengths: dict[str, np.ndarray]       # sensor -> (N,) int32
    ls_qa_masked_items: int = 0


def pack_sequences_from_df(
    df: pd.DataFrame,
    caps: dict[str, int] | None = None,
    enforce_cutoff_check: bool = True,
) -> PackedSequenceTensors:
    """Parse JSON sequence columns once into compact padded NumPy arrays.

    Items are ordered chronologically (largest `time_offset_days` first -> `0` last).
    If a sensor sequence exceeds `cap`, the most recent `cap` observations (smallest offsets)
    are kept. Future items (`offset < 0` or `acq_date > sample_date`) raise AssertionError.
    """
    caps = caps or SENSOR_CAPS
    n = len(df)
    values_d: dict[str, np.ndarray] = {}
    cmask_d: dict[str, np.ndarray] = {}
    pmask_d: dict[str, np.ndarray] = {}
    toff_d: dict[str, np.ndarray] = {}
    avail_d: dict[str, np.ndarray] = {}
    lens_d: dict[str, np.ndarray] = {}
    ls_qa_masked = 0

    sample_dates = df["sample_date"].astype(str).str.slice(0, 10).tolist() if "sample_date" in df.columns else [""] * n

    for sensor, spec in SENSOR_SPECS.items():
        cap = int(caps[sensor])
        chs = spec["channels"]
        n_ch = len(chs)
        val_arr = np.zeros((n, cap, n_ch), dtype=np.float32)
        cmask_arr = np.zeros((n, cap, n_ch), dtype=np.float32)
        pmask_arr = np.zeros((n, cap), dtype=bool)
        toff_arr = np.zeros((n, cap), dtype=np.float32)
        avail_arr = np.zeros((n,), dtype=np.float32)
        len_arr = np.zeros((n,), dtype=np.int32)

        raw_seqs = df[spec["seq_col"]].tolist()
        raw_offs = df[spec["offset_col"]].tolist()

        for i in range(n):
            items = _safe_json_list(raw_seqs[i])
            offs = _safe_json_list(raw_offs[i])
            if not items:
                continue

            parsed_steps: list[tuple[int, int, dict[str, Any]]] = []
            s_date = sample_dates[i]
            for j, item in enumerate(items):
                d_str = str(item.get("date", ""))[:10]
                off = int(offs[j]) if j < len(offs) else 0
                if enforce_cutoff_check:
                    if off < 0:
                        raise AssertionError(f"Temporal leakage detected ({sensor}): offset={off} < 0 at row {i}")
                    if s_date and d_str and d_str > s_date:
                        raise AssertionError(f"Temporal leakage detected ({sensor}): {d_str} > {s_date} at row {i}")
                parsed_steps.append((off, j, item))

            # Sort oldest -> newest: descending offset_days, preserving tie order
            parsed_steps.sort(key=lambda x: (-x[0], x[1]))
            if len(parsed_steps) > cap:
                parsed_steps = parsed_steps[-cap:]  # Keep most recent `cap` observations closest to sampling date

            t_len = len(parsed_steps)
            len_arr[i] = t_len
            avail_arr[i] = 1.0 if t_len > 0 else 0.0
            for t_idx, (off, _, item) in enumerate(parsed_steps):
                pmask_arr[i, t_idx] = True
                toff_arr[i, t_idx] = float(off)
                for c_idx, ch in enumerate(chs):
                    raw_v = item.get(ch, None)
                    if raw_v is None:
                        continue
                    fv = float(raw_v)
                    if not np.isfinite(fv):
                        continue
                    # Self-contained Landsat thermal cloud-leak mask (zero weather leakage)
                    if sensor == "ls" and ch == "lst_c" and fv < LS_LST_PHYSICAL_MIN_C:
                        ls_qa_masked += 1
                        continue
                    val_arr[i, t_idx, c_idx] = fv
                    cmask_arr[i, t_idx, c_idx] = 1.0

        values_d[sensor] = val_arr
        cmask_d[sensor] = cmask_arr
        pmask_d[sensor] = pmask_arr
        toff_d[sensor] = toff_arr
        avail_d[sensor] = avail_arr
        lens_d[sensor] = len_arr

    return PackedSequenceTensors(
        values=values_d,
        channel_mask=cmask_d,
        pad_mask=pmask_d,
        time_offsets=toff_d,
        avail_mask=avail_d,
        lengths=lens_d,
        ls_qa_masked_items=ls_qa_masked,
    )


class TemporalFoldPreprocessor:
    """Fits static, sequence-channel, and target normalizers strictly on fit_indices ONLY."""

    def __init__(
        self,
        seq_sensors: tuple[str, ...],
        static_cols: list[str],
    ) -> None:
        self.seq_sensors = tuple(seq_sensors)
        self.static_cols = list(static_cols)
        self.seq_mean: dict[str, np.ndarray] = {}
        self.seq_std: dict[str, np.ndarray] = {}
        self.static_transformer: ColumnTransformer | None = None
        self.static_num_cols: list[str] = []
        self.static_cat_cols: list[str] = []
        self.static_out_dim: int = 0
        self.y_mean: float = 0.0
        self.y_std: float = 1.0

    def fit(
        self,
        df: pd.DataFrame,
        packed: PackedSequenceTensors,
        fit_idx: np.ndarray,
        y_values: np.ndarray,
    ) -> "TemporalFoldPreprocessor":
        fit_idx = np.asarray(fit_idx, dtype=np.int64)
        # 1. Target normalization
        y_fit = np.asarray(y_values[fit_idx], dtype=np.float64)
        self.y_mean = float(np.mean(y_fit))
        y_sd = float(np.std(y_fit))
        self.y_std = y_sd if y_sd > 1e-8 else 1.0

        # 2. Sequence channel normalization strictly over valid non-pad items (channel_mask == 1.0)
        for sensor in self.seq_sensors:
            vals = packed.values[sensor][fit_idx]         # (M, T, C)
            cmask = packed.channel_mask[sensor][fit_idx]  # (M, T, C)
            n_ch = vals.shape[2]
            means = np.zeros(n_ch, dtype=np.float32)
            stds = np.ones(n_ch, dtype=np.float32)
            for c in range(n_ch):
                valid_c = vals[:, :, c][cmask[:, :, c] > 0.5]
                if len(valid_c) > 0:
                    m = float(np.mean(valid_c))
                    s = float(np.std(valid_c))
                    means[c] = m
                    stds[c] = s if s > 1e-6 else 1.0
            self.seq_mean[sensor] = means
            self.seq_std[sensor] = stds

        # 3. Static preprocessing
        if self.static_cols:
            sub = df.iloc[fit_idx][self.static_cols]
            num_cols: list[str] = []
            cat_cols: list[str] = []
            for col in self.static_cols:
                if pd.api.types.is_numeric_dtype(sub[col]):
                    num_cols.append(col)
                else:
                    cat_cols.append(col)
            self.static_num_cols = num_cols
            self.static_cat_cols = cat_cols
            transformers = []
            if num_cols:
                num_pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scaler", StandardScaler()),
                ])
                transformers.append(("num", num_pipe, num_cols))
            if cat_cols:
                cat_pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ])
                transformers.append(("cat", cat_pipe, cat_cols))
            self.static_transformer = ColumnTransformer(transformers=transformers, remainder="drop")
            x_fit = self.static_transformer.fit_transform(sub)
            self.static_out_dim = int(x_fit.shape[1])
        else:
            self.static_out_dim = 0

        return self

    def transform_static(self, df: pd.DataFrame, indices: np.ndarray) -> np.ndarray:
        if not self.static_cols or self.static_transformer is None:
            return np.zeros((len(indices), 0), dtype=np.float32)
        sub = df.iloc[indices][self.static_cols]
        arr = self.static_transformer.transform(sub)
        return np.asarray(arr, dtype=np.float32)

    def transform_sequences(
        self,
        packed: PackedSequenceTensors,
        indices: np.ndarray,
    ) -> dict[str, dict[str, np.ndarray]]:
        out: dict[str, dict[str, np.ndarray]] = {}
        indices = np.asarray(indices, dtype=np.int64)
        for sensor in self.seq_sensors:
            lookback = float(SENSOR_SPECS[sensor]["lookback_days"])
            raw = packed.values[sensor][indices].copy()
            cmask = packed.channel_mask[sensor][indices].copy()
            pmask = packed.pad_mask[sensor][indices].copy()
            toff = packed.time_offsets[sensor][indices].copy()
            avail = packed.avail_mask[sensor][indices].copy()

            mean = self.seq_mean[sensor][None, None, :]
            std = self.seq_std[sensor][None, None, :]
            norm_vals = ((raw - mean) / std) * cmask
            rel_t = (toff / lookback)[:, :, None] * pmask[:, :, None].astype(np.float32)
            # Concatenate [normalized_values (C), channel_mask (C), normalized_offset (1)] -> 2*C + 1 channels
            feat = np.concatenate([norm_vals, cmask, rel_t], axis=-1).astype(np.float32)
            feat *= pmask[:, :, None].astype(np.float32)

            out[sensor] = {
                "x": feat,
                "pad_mask": pmask,
                "time_rel": rel_t[:, :, 0].astype(np.float32),
                "avail": avail.astype(np.float32),
            }
        return out

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        return ((np.asarray(y, dtype=np.float32) - self.y_mean) / self.y_std).astype(np.float32)

    def inverse_target(self, y_norm: np.ndarray | float) -> np.ndarray:
        return (np.asarray(y_norm, dtype=np.float64) * self.y_std + self.y_mean)

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize fold statistics safely (without opaque pickle dependency on custom classes)."""
        return {
            "seq_sensors": list(self.seq_sensors),
            "static_cols": list(self.static_cols),
            "static_num_cols": list(self.static_num_cols),
            "static_cat_cols": list(self.static_cat_cols),
            "static_out_dim": int(self.static_out_dim),
            "y_mean": float(self.y_mean),
            "y_std": float(self.y_std),
            "seq_mean": {k: v.tolist() for k, v in self.seq_mean.items()},
            "seq_std": {k: v.tolist() for k, v in self.seq_std.items()},
        }


class AgriFusionTemporalDataset(Dataset):
    """In-memory PyTorch Dataset serving pre-normalized sequences, masks, static vectors, and targets."""

    def __init__(
        self,
        seq_dict: dict[str, dict[str, np.ndarray]],
        static_x: np.ndarray,
        y_norm: np.ndarray,
        y_raw: np.ndarray,
        seq_sensors: tuple[str, ...],
    ) -> None:
        self.n = len(y_raw)
        self.seq_sensors = tuple(seq_sensors)
        self.static_x = torch.from_numpy(np.ascontiguousarray(static_x, dtype=np.float32))
        self.y_norm = torch.from_numpy(np.ascontiguousarray(y_norm, dtype=np.float32))
        self.y_raw = torch.from_numpy(np.ascontiguousarray(y_raw, dtype=np.float32))
        self.seq_tensors: dict[str, dict[str, torch.Tensor]] = {}
        for s in self.seq_sensors:
            self.seq_tensors[s] = {
                "x": torch.from_numpy(np.ascontiguousarray(seq_dict[s]["x"], dtype=np.float32)),
                "pad_mask": torch.from_numpy(np.ascontiguousarray(seq_dict[s]["pad_mask"], dtype=bool)),
                "time_rel": torch.from_numpy(np.ascontiguousarray(seq_dict[s]["time_rel"], dtype=np.float32)),
                "avail": torch.from_numpy(np.ascontiguousarray(seq_dict[s]["avail"], dtype=np.float32)),
            }

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "static": self.static_x[idx],
            "y_norm": self.y_norm[idx],
            "y_raw": self.y_raw[idx],
        }
        for s in self.seq_sensors:
            st = self.seq_tensors[s]
            item[f"{s}_x"] = st["x"][idx]
            item[f"{s}_pad_mask"] = st["pad_mask"][idx]
            item[f"{s}_time_rel"] = st["time_rel"][idx]
            item[f"{s}_avail"] = st["avail"][idx]
        return item


def build_inner_spatial_split(
    train_df: pd.DataFrame,
    fold_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create strict spatially isolated (inner_fit_idx, inner_stop_idx, outer_eval_idx) inside train_df.

    All three splits occupy disjoint 50 km EPSG:7755 blocks (`cv_fold` subsets):
    - `outer_eval_idx`: `cv_fold == fold_id` (~1,400 rows, completely untouched during training/stopping)
    - `inner_stop_idx`: `cv_fold == (fold_id + 1) % 5` (~1,400 rows, used ONLY for early stopping)
    - `inner_fit_idx`: remaining 3 spatial folds (~4,200 rows, fits preprocessing & SGD weights)
    """
    folds = train_df["cv_fold"].astype(int).to_numpy()
    stop_fold = (int(fold_id) + 1) % 5
    outer_mask = folds == int(fold_id)
    stop_mask = folds == stop_fold
    fit_mask = ~(outer_mask | stop_mask)

    fit_idx = np.flatnonzero(fit_mask)
    stop_idx = np.flatnonzero(stop_mask)
    outer_idx = np.flatnonzero(outer_mask)

    blocks_fit = set(train_df.iloc[fit_idx]["spatial_block_50km_id"])
    blocks_stop = set(train_df.iloc[stop_idx]["spatial_block_50km_id"])
    blocks_outer = set(train_df.iloc[outer_idx]["spatial_block_50km_id"])
    assert not (blocks_fit & blocks_stop), "Spatial block leak between inner_fit and inner_stop!"
    assert not (blocks_fit & blocks_outer), "Spatial block leak between inner_fit and outer_eval!"
    assert not (blocks_stop & blocks_outer), "Spatial block leak between inner_stop and outer_eval!"
    return fit_idx, stop_idx, outer_idx


def load_dev_dataframe_for_target(target: str) -> pd.DataFrame:
    """Load dev rows (train + validation ONLY) filtered to non-null `target`."""
    if target not in APPROVED_TARGETS:
        raise ValueError(f"Target '{target}' is not approved in Phase 6 Step 6.")
    dev_df = load_dev_sequences_and_fused()
    eligible = dev_df.loc[dev_df[target].notna()].copy().reset_index(drop=True)
    return eligible


def export_architecture_specs_json() -> dict[str, Any]:
    return {
        "schema_version": "6.6.0",
        "experiments": [asdict(e) for e in EXPERIMENT_SPECS],
        "sensor_caps": SENSOR_CAPS,
        "ls_lst_physical_min_c_self_contained": LS_LST_PHYSICAL_MIN_C,
    }
