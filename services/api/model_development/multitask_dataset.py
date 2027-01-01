"""Phase 6 Step 7: Joint-target multitask dataset, preprocessing & experiment matrix.

Reuses Step 6's leakage-safe sequence packing and static transforms on `primary_split in
('train', 'validation')` (`n=8,500`). Never reads `primary_split == 'test'`.
Targets strictly restricted to (`ph_clean`, `oc_pct_clean`) with explicit availability masks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from model_development.temporal_audit import load_dev_sequences_and_fused
from model_development.temporal_dataset import (
    APPROVED_TARGETS,
    MODALITY_MAPPING_DEFAULT,
    PackedSequenceTensors,
    SCHEMA_DEFAULT,
    TemporalFoldPreprocessor,
    pack_sequences_from_df,
)
import json

MULTITASK_TARGETS: tuple[str, str] = ("ph_clean", "oc_pct_clean")


@dataclass(frozen=True)
class MultitaskExperimentSpec:
    experiment_id: str
    name: str
    backbone: str          # static_wx_ter | d05_temporal_cnn
    cross_task_attention: bool
    capacity_control: bool
    modality_dropout_p: float
    seq_sensors: tuple[str, ...]
    static_modalities: tuple[str, ...]
    description: str


MULTITASK_SPECS: tuple[MultitaskExperimentSpec, ...] = (
    MultitaskExperimentSpec(
        "M01",
        "Static Wx+Ter MLP Shared Multitask",
        "static_wx_ter",
        False,
        False,
        0.0,
        (),
        ("weather", "terrain"),
        "Static weather+terrain (44 raw cols) shared MLP backbone with separate pH and OC heads.",
    ),
    MultitaskExperimentSpec(
        "M02",
        "Static Wx+Ter MLP Multitask Cross-Task Attention",
        "static_wx_ter",
        True,
        False,
        0.0,
        (),
        ("weather", "terrain"),
        "Static weather+terrain shared backbone with bidirectional K=4 latent token cross-task attention.",
    ),
    MultitaskExperimentSpec(
        "M03",
        "D05 Temporal CNN Shared Multitask",
        "d05_temporal_cnn",
        False,
        False,
        0.0,
        ("s1", "s2", "ls"),
        ("weather", "terrain"),
        "D05 1D Temporal CNN (S1+S2+LS) + Wx+Ter shared fusion with separate task towers, no cross-task attention.",
    ),
    MultitaskExperimentSpec(
        "M03_cap",
        "D05 Temporal CNN Shared Multitask (Param-Matched Control)",
        "d05_temporal_cnn",
        False,
        True,
        0.0,
        ("s1", "s2", "ls"),
        ("weather", "terrain"),
        "Non-attention D05 multitask control scaled to match M04 parameter count for capacity isolation.",
    ),
    MultitaskExperimentSpec(
        "M04",
        "D05 Temporal CNN Multitask Cross-Task Attention",
        "d05_temporal_cnn",
        True,
        False,
        0.0,
        ("s1", "s2", "ls"),
        ("weather", "terrain"),
        "D05 1D Temporal CNN + Wx+Ter shared fusion with bidirectional K=4 latent token cross-task attention.",
    ),
    MultitaskExperimentSpec(
        "M05",
        "D05 Temporal CNN Multitask Cross-Task Attention + Modality Dropout (p=0.15)",
        "d05_temporal_cnn",
        True,
        False,
        0.15,
        ("s1", "s2", "ls"),
        ("weather", "terrain"),
        "M04 architecture trained with controlled modality dropout (p=0.15) on S1/S2/Landsat branches.",
    ),
)

MULTITASK_BY_ID: dict[str, MultitaskExperimentSpec] = {e.experiment_id: e for e in MULTITASK_SPECS}


def get_static_cols_for_multitask(spec: MultitaskExperimentSpec) -> list[str]:
    approved = set(json.loads(SCHEMA_DEFAULT.read_text(encoding="utf-8"))["approved_predictors"])
    mod_map = json.loads(MODALITY_MAPPING_DEFAULT.read_text(encoding="utf-8"))["predictors"]
    mods = set(spec.static_modalities)
    return sorted(c for c in approved if mod_map[c]["modality"] in mods and c != "ls_lst_c_usable")


def load_dev_multitask_dataframe() -> pd.DataFrame:
    """Load train + validation dev rows (`n=8,500`) having at least one approved target."""
    dev_df = load_dev_sequences_and_fused()
    has_any = dev_df["ph_clean"].notna() | dev_df["oc_pct_clean"].notna()
    out = dev_df.loc[has_any].copy().reset_index(drop=True)
    assert set(out["primary_split"].unique()) == {"train", "validation"}
    return out


class MultitaskFoldPreprocessor:
    """Fits sequence, static, and per-target training-fold normalizers without target leakage."""

    def __init__(self, seq_sensors: tuple[str, ...], static_cols: list[str]) -> None:
        self.base = TemporalFoldPreprocessor(seq_sensors=seq_sensors, static_cols=static_cols)
        self.target_mean: dict[str, float] = {}
        self.target_std: dict[str, float] = {}

    @property
    def static_out_dim(self) -> int:
        return self.base.static_out_dim

    def fit(
        self,
        df: pd.DataFrame,
        packed: PackedSequenceTensors,
        fit_idx: np.ndarray,
    ) -> "MultitaskFoldPreprocessor":
        fit_idx = np.asarray(fit_idx, dtype=np.int64)
        # Base fits sequence normalization & static ColumnTransformer; pass ph_clean where available for base's scalar placeholder
        y_ph = df["ph_clean"].to_numpy(dtype=np.float64)
        self.base.fit(df, packed, fit_idx=fit_idx, y_values=np.nan_to_num(y_ph, nan=0.0))

        for tgt in MULTITASK_TARGETS:
            vals = df[tgt].to_numpy(dtype=np.float64)[fit_idx]
            valid = vals[np.isfinite(vals)]
            if len(valid) == 0:
                raise RuntimeError(f"No valid training labels for {tgt} in fit_idx")
            mu = float(np.mean(valid))
            sd = float(np.std(valid))
            self.target_mean[tgt] = mu
            self.target_std[tgt] = sd if sd > 1e-8 else 1.0
        return self

    def transform_static(self, df: pd.DataFrame, indices: np.ndarray) -> np.ndarray:
        return self.base.transform_static(df, indices)

    def transform_sequences(self, packed: PackedSequenceTensors, indices: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        return self.base.transform_sequences(packed, indices)

    def transform_targets(self, df: pd.DataFrame, indices: np.ndarray) -> dict[str, np.ndarray]:
        indices = np.asarray(indices, dtype=np.int64)
        y_ph_raw = df["ph_clean"].to_numpy(dtype=np.float64)[indices]
        y_oc_raw = df["oc_pct_clean"].to_numpy(dtype=np.float64)[indices]

        m_ph = np.isfinite(y_ph_raw).astype(np.float32)
        m_oc = np.isfinite(y_oc_raw).astype(np.float32)

        z_ph = np.where(m_ph > 0.5, (np.nan_to_num(y_ph_raw, nan=0.0) - self.target_mean["ph_clean"]) / self.target_std["ph_clean"], 0.0).astype(np.float32)
        z_oc = np.where(m_oc > 0.5, (np.nan_to_num(y_oc_raw, nan=0.0) - self.target_mean["oc_pct_clean"]) / self.target_std["oc_pct_clean"], 0.0).astype(np.float32)
        return {
            "y_ph_norm": z_ph,
            "y_oc_norm": z_oc,
            "mask_ph": m_ph,
            "mask_oc": m_oc,
            "y_ph_raw": np.nan_to_num(y_ph_raw, nan=0.0).astype(np.float64),
            "y_oc_raw": np.nan_to_num(y_oc_raw, nan=0.0).astype(np.float64),
        }

    def inverse_target(self, pred_norm: np.ndarray, target: str) -> np.ndarray:
        return np.asarray(pred_norm, dtype=np.float64) * self.target_std[target] + self.target_mean[target]

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "base": self.base.to_state_dict(),
            "target_mean": {k: float(v) for k, v in self.target_mean.items()},
            "target_std": {k: float(v) for k, v in self.target_std.items()},
        }


class AgriFusionMultitaskDataset(Dataset):
    """PyTorch Dataset returning sequences, static vectors, normalized targets, and target masks."""

    def __init__(
        self,
        seq_dict: dict[str, dict[str, np.ndarray]],
        static_x: np.ndarray,
        tgt_dict: dict[str, np.ndarray],
        seq_sensors: tuple[str, ...],
    ) -> None:
        self.n = len(static_x)
        self.seq_sensors = tuple(seq_sensors)
        self.static_x = torch.from_numpy(np.ascontiguousarray(static_x, dtype=np.float32))
        self.y_ph_norm = torch.from_numpy(np.ascontiguousarray(tgt_dict["y_ph_norm"], dtype=np.float32))
        self.y_oc_norm = torch.from_numpy(np.ascontiguousarray(tgt_dict["y_oc_norm"], dtype=np.float32))
        self.mask_ph = torch.from_numpy(np.ascontiguousarray(tgt_dict["mask_ph"], dtype=np.float32))
        self.mask_oc = torch.from_numpy(np.ascontiguousarray(tgt_dict["mask_oc"], dtype=np.float32))
        self.seq_tensors = {
            s: {
                "x": torch.from_numpy(np.ascontiguousarray(seq_dict[s]["x"], dtype=np.float32)),
                "pad_mask": torch.from_numpy(np.ascontiguousarray(seq_dict[s]["pad_mask"], dtype=bool)),
                "time_rel": torch.from_numpy(np.ascontiguousarray(seq_dict[s]["time_rel"], dtype=np.float32)),
                "avail": torch.from_numpy(np.ascontiguousarray(seq_dict[s]["avail"], dtype=np.float32)),
            }
            for s in self.seq_sensors
        }

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "static": self.static_x[idx],
            "y_ph_norm": self.y_ph_norm[idx],
            "y_oc_norm": self.y_oc_norm[idx],
            "mask_ph": self.mask_ph[idx],
            "mask_oc": self.mask_oc[idx],
        }
        for s in self.seq_sensors:
            st = self.seq_tensors[s]
            item[f"{s}_x"] = st["x"][idx]
            item[f"{s}_pad_mask"] = st["pad_mask"][idx]
            item[f"{s}_time_rel"] = st["time_rel"][idx]
            item[f"{s}_avail"] = st["avail"][idx]
        return item
