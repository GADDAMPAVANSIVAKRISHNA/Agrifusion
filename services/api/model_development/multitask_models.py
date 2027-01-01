"""Phase 6 Step 7: Multitask & Cross-Task Attention neural regression architectures.

Strictly predicts (`ph_clean`, `oc_pct_clean`) simultaneously from shared approved input
representations (`Weather+Terrain` static or `D05` Temporal CNN S1+S2+LS + Weather+Terrain).
Cross-task attention operates exclusively over learned K=4 latent task tokens derived from
approved input features — NEVER feeds actual ground-truth targets across heads.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from model_development.temporal_audit import SENSOR_SPECS
from model_development.temporal_models import SensorSequenceEncoder, count_trainable_parameters


class BidirectionalCrossTaskAttention(nn.Module):
    """Multi-token bidirectional cross-task attention between pH and OC latent banks.

    Each task constructs `num_tokens = 4` distinct latent concept tokens (`(B, K, d_attn)`)
    plus learnable slot embeddings so softmax attention over the opposite task's tokens is
    strictly non-trivial (`K = 4 > 1`, distinct learned projections, never degenerating to weight=1.0).
    """

    def __init__(
        self,
        in_dim: int,
        num_tokens: int = 4,
        d_attn: int = 32,
        nhead: int = 4,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if num_tokens < 2:
            raise ValueError("Cross-task attention requires num_tokens >= 2 to prevent trivial softmax=1.")
        self.num_tokens = int(num_tokens)
        self.d_attn = int(d_attn)

        self.ph_token_bank = nn.Sequential(
            nn.Linear(in_dim, num_tokens * d_attn),
            nn.LayerNorm(num_tokens * d_attn),
            nn.GELU(),
        )
        self.oc_token_bank = nn.Sequential(
            nn.Linear(in_dim, num_tokens * d_attn),
            nn.LayerNorm(num_tokens * d_attn),
            nn.GELU(),
        )
        self.ph_slot_emb = nn.Parameter(torch.randn(1, num_tokens, d_attn) * 0.05)
        self.oc_slot_emb = nn.Parameter(torch.randn(1, num_tokens, d_attn) * 0.05)

        self.mha_ph_from_oc = nn.MultiheadAttention(d_attn, num_heads=nhead, dropout=dropout, batch_first=True)
        self.mha_oc_from_ph = nn.MultiheadAttention(d_attn, num_heads=nhead, dropout=dropout, batch_first=True)

        self.norm_ph1 = nn.LayerNorm(d_attn)
        self.norm_oc1 = nn.LayerNorm(d_attn)
        self.ffn_ph = nn.Sequential(
            nn.Linear(d_attn, d_attn * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_attn * 2, d_attn),
        )
        self.ffn_oc = nn.Sequential(
            nn.Linear(d_attn, d_attn * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_attn * 2, d_attn),
        )
        self.norm_ph2 = nn.LayerNorm(d_attn)
        self.norm_oc2 = nn.LayerNorm(d_attn)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        z_shared: torch.Tensor,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        bsz = z_shared.size(0)
        tok_ph = self.ph_token_bank(z_shared).view(bsz, self.num_tokens, self.d_attn) + self.ph_slot_emb
        tok_oc = self.oc_token_bank(z_shared).view(bsz, self.num_tokens, self.d_attn) + self.oc_slot_emb

        # Simultaneous pre-update cross-attention: pH attends to OC tokens, OC attends to pH tokens
        attn_ph, w_ph_to_oc = self.mha_ph_from_oc(
            query=tok_ph, key=tok_oc, value=tok_oc, need_weights=True, average_attn_weights=True
        )
        attn_oc, w_oc_to_ph = self.mha_oc_from_ph(
            query=tok_oc, key=tok_ph, value=tok_ph, need_weights=True, average_attn_weights=True
        )

        h_ph = self.norm_ph1(tok_ph + self.drop(attn_ph))
        h_oc = self.norm_oc1(tok_oc + self.drop(attn_oc))
        h_ph = self.norm_ph2(h_ph + self.drop(self.ffn_ph(h_ph))).mean(dim=1)  # (B, d_attn)
        h_oc = self.norm_oc2(h_oc + self.drop(self.ffn_oc(h_oc))).mean(dim=1)  # (B, d_attn)

        weights = {"ph_to_oc": w_ph_to_oc, "oc_to_ph": w_oc_to_ph} if return_weights else None
        return h_ph, h_oc, weights


class MultitaskSoilRegressor(nn.Module):
    """Unified multitask pH + OC regressor across static MLP and D05 Temporal CNN backbones."""

    def __init__(
        self,
        backbone: str,
        static_dim: int,
        seq_sensors: tuple[str, ...] = (),
        cross_task_attention: bool = False,
        capacity_control: bool = False,
        modality_dropout_p: float = 0.0,
        d_model: int = 32,
        conv_layers: int = 2,
        kernel_size: int = 3,
        seq_dropout: float = 0.10,
        static_hidden: tuple[int, ...] = (64, 32),
        static_dropout: float = 0.15,
        shared_dim: int = 64,
        task_dim: int = 32,
        num_tokens: int = 4,
        nhead: int = 4,
        head_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.seq_sensors = tuple(seq_sensors)
        self.cross_task_attention = bool(cross_task_attention)
        self.capacity_control = bool(capacity_control)
        self.modality_dropout_p = float(modality_dropout_p)

        # 1. Temporal CNN encoders (D05 configuration) when temporal sensors are active
        self.encoders = nn.ModuleDict()
        for sensor in self.seq_sensors:
            n_ch = len(SENSOR_SPECS[sensor]["channels"])
            in_dim = 2 * n_ch + 1
            self.encoders[sensor] = SensorSequenceEncoder(
                in_dim=in_dim,
                mode="temporal_cnn",
                d_model=d_model,
                conv_layers=conv_layers,
                kernel_size=kernel_size,
                dropout=seq_dropout,
            )

        # 2. Static Weather + Terrain branch
        s_layers: list[nn.Module] = []
        in_s = static_dim
        for h_d in static_hidden:
            s_layers.extend([
                nn.Linear(in_s, h_d),
                nn.LayerNorm(h_d),
                nn.GELU(),
                nn.Dropout(static_dropout),
            ])
            in_s = h_d
        self.static_branch = nn.Sequential(*s_layers)

        fused_in_dim = in_s + len(self.seq_sensors) * (d_model + 1)

        # 3. Shared multimodal fusion layer
        self.shared_fusion = nn.Sequential(
            nn.Linear(fused_in_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )

        # 4. Task interaction vs non-attention task towers
        self.cross_attn: BidirectionalCrossTaskAttention | None = None
        if self.cross_task_attention:
            self.cross_attn = BidirectionalCrossTaskAttention(
                in_dim=shared_dim,
                num_tokens=num_tokens,
                d_attn=task_dim,
                nhead=nhead,
                dropout=seq_dropout,
            )
            # Separate task-specific refinement projections after cross-task attention
            self.ph_tower = nn.Sequential(
                nn.Linear(shared_dim + task_dim, task_dim),
                nn.LayerNorm(task_dim),
                nn.GELU(),
                nn.Dropout(head_dropout),
            )
            self.oc_tower = nn.Sequential(
                nn.Linear(shared_dim + task_dim, task_dim),
                nn.LayerNorm(task_dim),
                nn.GELU(),
                nn.Dropout(head_dropout),
            )
        else:
            # Non-attention separate task towers (capacity-matched within <0.2% of M04 ~88.7k params)
            mid_d = 206 if capacity_control else task_dim
            self.ph_tower = nn.Sequential(
                nn.Linear(shared_dim, mid_d),
                nn.LayerNorm(mid_d),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(mid_d, task_dim),
                nn.LayerNorm(task_dim),
                nn.GELU(),
            )
            self.oc_tower = nn.Sequential(
                nn.Linear(shared_dim, mid_d),
                nn.LayerNorm(mid_d),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(mid_d, task_dim),
                nn.LayerNorm(task_dim),
                nn.GELU(),
            )

        # 5. Independent regression output heads
        self.head_ph = nn.Linear(task_dim, 1)
        self.head_oc = nn.Linear(task_dim, 1)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_attention: bool = False,
    ) -> dict[str, Any]:
        parts: list[torch.Tensor] = []
        for sensor in self.seq_sensors:
            x = batch[f"{sensor}_x"]
            pm = batch[f"{sensor}_pad_mask"]
            tr = batch[f"{sensor}_time_rel"]
            av = batch[f"{sensor}_avail"]

            if self.training and self.modality_dropout_p > 0.0:
                keep = (torch.rand(x.size(0), device=x.device) >= self.modality_dropout_p).to(x.dtype)
                av = av * keep
                pm = pm & (keep.view(-1, 1) > 0.5)
                x = x * keep.view(-1, 1, 1)

            emb = self.encoders[sensor](x, pm, tr, av)
            parts.append(emb)
            parts.append(av.view(-1, 1))

        parts.append(self.static_branch(batch["static"]))
        z_shared = self.shared_fusion(torch.cat(parts, dim=-1))

        attn_weights = None
        if self.cross_attn is not None:
            ctx_ph, ctx_oc, attn_weights = self.cross_attn(z_shared, return_weights=return_attention)
            h_ph = self.ph_tower(torch.cat([z_shared, ctx_ph], dim=-1))
            h_oc = self.oc_tower(torch.cat([z_shared, ctx_oc], dim=-1))
        else:
            h_ph = self.ph_tower(z_shared)
            h_oc = self.oc_tower(z_shared)

        pred_ph_norm = self.head_ph(h_ph).squeeze(-1)
        pred_oc_norm = self.head_oc(h_oc).squeeze(-1)
        out: dict[str, Any] = {
            "ph_norm": pred_ph_norm,
            "oc_norm": pred_oc_norm,
        }
        if return_attention and attn_weights is not None:
            out["attn_weights"] = attn_weights
        return out


class MaskedMultitaskRegressionLoss(nn.Module):
    """Equal-weighted masked Huber (or MSE) regression loss over normalized targets."""

    def __init__(
        self,
        weight_ph: float = 0.5,
        weight_oc: float = 0.5,
        loss_type: str = "huber",
        huber_delta: float = 1.0,
    ) -> None:
        super().__init__()
        self.weight_ph = float(weight_ph)
        self.weight_oc = float(weight_oc)
        self.loss_type = loss_type
        self.huber_delta = float(huber_delta)
        self.ph_crit = nn.HuberLoss(reduction="none", delta=self.huber_delta) if loss_type == "huber" else nn.MSELoss(reduction="none")
        self.oc_crit = nn.HuberLoss(reduction="none", delta=self.huber_delta) if loss_type == "huber" else nn.MSELoss(reduction="none")

    def forward(
        self,
        pred_ph_norm: torch.Tensor,
        pred_oc_norm: torch.Tensor,
        y_ph_norm: torch.Tensor,
        y_oc_norm: torch.Tensor,
        mask_ph: torch.Tensor,
        mask_oc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_ph = mask_ph.to(pred_ph_norm.dtype)
        m_oc = mask_oc.to(pred_oc_norm.dtype)
        l_ph_raw = self.ph_crit(pred_ph_norm, y_ph_norm) * m_ph
        l_oc_raw = self.oc_crit(pred_oc_norm, y_oc_norm) * m_oc

        l_ph = l_ph_raw.sum() / m_ph.sum().clamp(min=1.0)
        l_oc = l_oc_raw.sum() / m_oc.sum().clamp(min=1.0)
        total = self.weight_ph * l_ph + self.weight_oc * l_oc
        return total, l_ph, l_oc


DEFAULT_MULTITASK_MODEL_CONFIG: dict[str, Any] = {
    "d_model": 32,
    "conv_layers": 2,
    "kernel_size": 3,
    "seq_dropout": 0.10,
    "static_hidden": [64, 32],
    "static_dropout": 0.15,
    "shared_dim": 64,
    "task_dim": 32,
    "cross_task_num_tokens": 4,
    "cross_task_nhead": 4,
    "head_dropout": 0.15,
}

DEFAULT_MULTITASK_TRAINING_CONFIG: dict[str, Any] = {
    "optimizer": "AdamW",
    "lr": 1.5e-3,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "max_epochs": 60,
    "early_stopping_patience": 10,
    "grad_clip_norm": 1.0,
    "loss_type": "huber",
    "huber_delta": 1.0,
    "weight_ph": 0.5,
    "weight_oc": 0.5,
    "lr_scheduler": "ReduceLROnPlateau(mode='min', factor=0.5, patience=4)",
    "seed": 42,
    "extra_seeds": [101, 202],
    "torch_num_threads": 4,
}


def build_multitask_model(
    backbone: str,
    seq_sensors: tuple[str, ...],
    static_dim: int,
    cross_task_attention: bool,
    capacity_control: bool = False,
    modality_dropout_p: float = 0.0,
    cfg: dict[str, Any] | None = None,
) -> MultitaskSoilRegressor:
    c = {**DEFAULT_MULTITASK_MODEL_CONFIG, **(cfg or {})}
    return MultitaskSoilRegressor(
        backbone=backbone,
        static_dim=static_dim,
        seq_sensors=seq_sensors,
        cross_task_attention=cross_task_attention,
        capacity_control=capacity_control,
        modality_dropout_p=modality_dropout_p,
        d_model=int(c["d_model"]),
        conv_layers=int(c["conv_layers"]),
        kernel_size=int(c["kernel_size"]),
        seq_dropout=float(c["seq_dropout"]),
        static_hidden=tuple(c["static_hidden"]),
        static_dropout=float(c["static_dropout"]),
        shared_dim=int(c["shared_dim"]),
        task_dim=int(c["task_dim"]),
        num_tokens=int(c["cross_task_num_tokens"]),
        nhead=int(c["cross_task_nhead"]),
        head_dropout=float(c["head_dropout"]),
    )


__all__ = [
    "BidirectionalCrossTaskAttention",
    "MultitaskSoilRegressor",
    "MaskedMultitaskRegressionLoss",
    "DEFAULT_MULTITASK_MODEL_CONFIG",
    "DEFAULT_MULTITASK_TRAINING_CONFIG",
    "build_multitask_model",
    "count_trainable_parameters",
]
