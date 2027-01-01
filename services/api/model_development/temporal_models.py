"""Phase 6 Step 6: Compact, CPU-friendly PyTorch regression architectures (D01-D08).

Single-target architectures ONLY (`ph_clean` or `oc_pct_clean` separately).
Handles irregular observation timestamps, variable sequence lengths, channel missingness,
and completely missing modalities without NaN in forward or backward passes.
Does NOT fabricate 2D spatial image patches or claim spatial 2D convolutions.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from model_development.temporal_audit import SENSOR_SPECS


class ContinuousTimeEncoding(nn.Module):
    """Sinusoidal + linear projection of normalized relative observation offset `t in [0, 1]`."""

    def __init__(self, d_model: int, n_freqs: int = 4) -> None:
        super().__init__()
        self.n_freqs = int(n_freqs)
        freqs = (2.0 ** torch.arange(n_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = 1 + 2 * n_freqs
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, time_rel: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # time_rel: (B, T), pad_mask: (B, T) bool
        t = time_rel.unsqueeze(-1)  # (B, T, 1)
        angles = t * self.freqs.view(1, 1, -1)
        feats = torch.cat([t, torch.sin(angles), torch.cos(angles)], dim=-1)
        enc = self.proj(feats)
        return enc * pad_mask.unsqueeze(-1).to(enc.dtype)


class MaskAwarePooling(nn.Module):
    """Combines masked mean pooling + masked attention pooling with safe empty-sequence fallback."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attn_score = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.missing_emb = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.missing_emb, mean=0.0, std=0.02)

    def forward(
        self,
        h: torch.Tensor,
        pad_mask: torch.Tensor,
        avail_mask: torch.Tensor,
    ) -> torch.Tensor:
        # h: (B, T, D), pad_mask: (B, T) bool, avail_mask: (B,) float
        valid_f = pad_mask.to(h.dtype)  # (B, T)
        counts = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_pool = (h * valid_f.unsqueeze(-1)).sum(dim=1) / counts

        # Masked attention weights without -inf all-masked NaN
        scores = self.attn_score(h).squeeze(-1)  # (B, T)
        has_any = pad_mask.any(dim=1)  # (B,)
        safe_mask = pad_mask.clone()
        if (~has_any).any():
            safe_mask[~has_any, 0] = True
        scores = scores.masked_fill(~safe_mask, -1e4)
        weights = torch.softmax(scores, dim=1) * valid_f
        attn_pool = (h * weights.unsqueeze(-1)).sum(dim=1)

        pooled = self.out_proj(torch.cat([mean_pool, attn_pool], dim=-1))
        avail_col = avail_mask.view(-1, 1).to(pooled.dtype)
        miss = self.missing_emb.expand(h.size(0), -1)
        return pooled * avail_col + miss * (1.0 - avail_col)


class MaskedTemporalConvBlock(nn.Module):
    """Mask-aware 1D convolution operating over ordered genuine acquisitions (kernel_size=3)."""

    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=padding)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # Zero padding tokens BEFORE Conv1d so padded steps never leak into valid steps
        m = pad_mask.unsqueeze(-1).to(h.dtype)
        x = (h * m).transpose(1, 2)  # (B, D, T)
        conv_out = self.conv(x).transpose(1, 2) * m
        out = self.norm(h + self.drop(self.act(conv_out))) * m
        return out


class SensorSequenceEncoder(nn.Module):
    """Modality-specific temporal encoder supporting cnn, transformer, or hybrid modes."""

    def __init__(
        self,
        in_dim: int,
        mode: str,
        d_model: int = 32,
        conv_layers: int = 2,
        kernel_size: int = 3,
        nhead: int = 4,
        tf_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if mode not in {"temporal_cnn", "temporal_transformer", "hybrid_cnn_transformer"}:
            raise ValueError(f"Unsupported encoder mode: {mode}")
        self.mode = mode
        self.d_model = d_model

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.time_enc = ContinuousTimeEncoding(d_model=d_model, n_freqs=4)

        self.conv_blocks = nn.ModuleList()
        if mode in {"temporal_cnn", "hybrid_cnn_transformer"}:
            n_conv = conv_layers if mode == "temporal_cnn" else 1
            for _ in range(n_conv):
                self.conv_blocks.append(
                    MaskedTemporalConvBlock(d_model=d_model, kernel_size=kernel_size, dropout=dropout)
                )

        self.transformer: nn.TransformerEncoder | None = None
        if mode in {"temporal_transformer", "hybrid_cnn_transformer"}:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer,
                num_layers=tf_layers,
                enable_nested_tensor=False,
            )

        self.pool = MaskAwarePooling(d_model=d_model)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        time_rel: torch.Tensor,
        avail_mask: torch.Tensor,
    ) -> torch.Tensor:
        m = pad_mask.unsqueeze(-1).to(x.dtype)
        h = (self.input_proj(x) + self.time_enc(time_rel, pad_mask)) * m

        for conv in self.conv_blocks:
            h = conv(h, pad_mask)

        if self.transformer is not None:
            has_any = pad_mask.any(dim=1)
            safe_kpm = ~pad_mask.clone()  # True = masked/ignored
            if (~has_any).any():
                # Unmask position 0 on empty sequences solely to avoid NaN in softmax;
                # MaskAwarePooling zeros/replaces empty sequences via `avail_mask`.
                safe_kpm[~has_any, 0] = False
            h = self.transformer(h, src_key_padding_mask=safe_kpm) * m

        return self.pool(h, pad_mask, avail_mask)


class StaticMLPRegressor(nn.Module):
    """Compact fully connected tabular MLP baseline (D01, D02)."""

    def __init__(
        self,
        static_dim: int,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = static_dim
        for h_d in hidden_dims:
            layers.extend([
                nn.Linear(in_d, h_d),
                nn.LayerNorm(h_d),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_d = h_d
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(batch["static"]).squeeze(-1)


class MultimodalTemporalRegressor(nn.Module):
    """Multimodal single-target temporal + static regressor (D03-D08)."""

    def __init__(
        self,
        arch_mode: str,
        seq_sensors: tuple[str, ...],
        static_dim: int = 0,
        d_model: int = 32,
        conv_layers: int = 2,
        kernel_size: int = 3,
        nhead: int = 4,
        tf_layers: int = 2,
        dim_feedforward: int = 64,
        seq_dropout: float = 0.10,
        static_hidden: tuple[int, ...] = (64, 32),
        static_dropout: float = 0.15,
        fusion_hidden: tuple[int, ...] = (64, 32),
        fusion_dropout: float = 0.15,
        modality_dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.arch_mode = arch_mode
        self.seq_sensors = tuple(seq_sensors)
        self.static_dim = int(static_dim)
        self.d_model = int(d_model)
        self.modality_dropout_p = float(modality_dropout_p)

        self.encoders = nn.ModuleDict()
        for sensor in self.seq_sensors:
            n_ch = len(SENSOR_SPECS[sensor]["channels"])
            in_dim = 2 * n_ch + 1  # [norm_values (C), channel_mask (C), normalized_time_offset (1)]
            self.encoders[sensor] = SensorSequenceEncoder(
                in_dim=in_dim,
                mode=arch_mode,
                d_model=d_model,
                conv_layers=conv_layers,
                kernel_size=kernel_size,
                nhead=nhead,
                tf_layers=tf_layers,
                dim_feedforward=dim_feedforward,
                dropout=seq_dropout,
            )

        fusion_in_dim = len(self.seq_sensors) * (d_model + 1)

        self.static_branch: nn.Module | None = None
        if self.static_dim > 0:
            s_layers: list[nn.Module] = []
            s_in = self.static_dim
            for h_d in static_hidden:
                s_layers.extend([
                    nn.Linear(s_in, h_d),
                    nn.LayerNorm(h_d),
                    nn.GELU(),
                    nn.Dropout(static_dropout),
                ])
                s_in = h_d
            self.static_branch = nn.Sequential(*s_layers)
            fusion_in_dim += s_in

        f_layers: list[nn.Module] = []
        f_in = fusion_in_dim
        for h_d in fusion_hidden:
            f_layers.extend([
                nn.Linear(f_in, h_d),
                nn.LayerNorm(h_d),
                nn.GELU(),
                nn.Dropout(fusion_dropout),
            ])
            f_in = h_d
        f_layers.append(nn.Linear(f_in, 1))
        self.fusion_head = nn.Sequential(*f_layers)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for sensor in self.seq_sensors:
            x = batch[f"{sensor}_x"]
            pm = batch[f"{sensor}_pad_mask"]
            tr = batch[f"{sensor}_time_rel"]
            av = batch[f"{sensor}_avail"]

            # Controlled optional modality dropout during training ONLY (for stress experiments)
            if self.training and self.modality_dropout_p > 0.0:
                keep = (torch.rand(x.size(0), device=x.device) >= self.modality_dropout_p).to(x.dtype)
                av = av * keep
                pm = pm & (keep.view(-1, 1) > 0.5)
                x = x * keep.view(-1, 1, 1)

            emb = self.encoders[sensor](x, pm, tr, av)
            parts.append(emb)
            parts.append(av.view(-1, 1))

        if self.static_branch is not None:
            parts.append(self.static_branch(batch["static"]))

        fused = torch.cat(parts, dim=-1)
        return self.fusion_head(fused).squeeze(-1)


DEFAULT_MODEL_HPARAMS: dict[str, Any] = {
    "d_model": 32,
    "conv_layers": 2,
    "kernel_size": 3,
    "nhead": 4,
    "tf_layers": 1,
    "dim_feedforward": 64,
    "seq_dropout": 0.10,
    "static_hidden": [64, 32],
    "static_dropout": 0.15,
    "fusion_hidden": [64, 32],
    "fusion_dropout": 0.15,
}

DEFAULT_TRAINING_HPARAMS: dict[str, Any] = {
    "optimizer": "AdamW",
    "lr": 1.5e-3,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "max_epochs": 60,
    "early_stopping_patience": 10,
    "grad_clip_norm": 1.0,
    "loss": "HuberLoss(delta=1.0 on z-scored target)",
    "huber_delta": 1.0,
    "lr_scheduler": "ReduceLROnPlateau(factor=0.5, patience=4)",
    "seed": 42,
    "num_workers": 0,
    "primary_selection_metric": "mae",
}


def build_model_for_experiment(
    arch_family: str,
    seq_sensors: tuple[str, ...],
    static_dim: int,
    model_hparams: dict[str, Any] | None = None,
    modality_dropout_p: float = 0.0,
) -> nn.Module:
    hp = {**DEFAULT_MODEL_HPARAMS, **(model_hparams or {})}
    if arch_family == "static_mlp":
        return StaticMLPRegressor(
            static_dim=static_dim,
            hidden_dims=tuple(hp["static_hidden"]),
            dropout=float(hp["static_dropout"]),
        )
    return MultimodalTemporalRegressor(
        arch_mode=arch_family,
        seq_sensors=seq_sensors,
        static_dim=static_dim,
        d_model=int(hp["d_model"]),
        conv_layers=int(hp["conv_layers"]),
        kernel_size=int(hp["kernel_size"]),
        nhead=int(hp["nhead"]),
        tf_layers=int(hp["tf_layers"]),
        dim_feedforward=int(hp["dim_feedforward"]),
        seq_dropout=float(hp["seq_dropout"]),
        static_hidden=tuple(hp["static_hidden"]),
        static_dropout=float(hp["static_dropout"]),
        fusion_hidden=tuple(hp["fusion_hidden"]),
        fusion_dropout=float(hp["fusion_dropout"]),
        modality_dropout_p=modality_dropout_p,
    )


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
