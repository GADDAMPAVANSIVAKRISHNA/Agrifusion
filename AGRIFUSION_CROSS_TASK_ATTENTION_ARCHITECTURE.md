# AgriFusion Phase 6 Step 7 — Bidirectional Cross-Task Attention Design

## 1. Non-Trivial Multi-Token Construction
A naive single-vector softmax (`K = 1`) degenerates to attention weight `1.0` for all samples. Instead, `BidirectionalCrossTaskAttention` (`services/api/model_development/multitask_models.py`) maps the shared multimodal fusion vector `z_shared` (`B x 64`) into **`K = 4` distinct latent aspect tokens of dimension `d_attn = 32` per task**:

- `T_ph = Reshape(GELU(LayerNorm(Linear_ph(z_shared)))) + E_slot_ph` -> shape `(B, 4, 32)`
- `T_oc = Reshape(GELU(LayerNorm(Linear_oc(z_shared)))) + E_slot_oc` -> shape `(B, 4, 32)`

where `E_slot_ph` and `E_slot_oc` (`(1, 4, 32)`) are distinct learnable slot embeddings ensuring non-collapsed token keys and values.

## 2. Simultaneous Bidirectional Cross-Attention
Both directions run in parallel against pre-update tokens (`nhead = 4`, head dimension `8`, `dropout = 0.10`):
- **pH attending to OC representations:** `Query = T_ph`, `Key = T_oc`, `Value = T_oc` -> `Attn_ph, W_ph<-oc` (`(B, 4, 4)` row-stochastic weights over 4 OC tokens).
- **OC attending to pH representations:** `Query = T_oc`, `Key = T_ph`, `Value = T_ph` -> `Attn_oc, W_oc<-ph` (`(B, 4, 4)`).

Each branch applies residual connection + `LayerNorm`, followed by a position-wise `2x` GELU FFN (`32 -> 64 -> 32`) + residual `LayerNorm` and token mean pooling -> `ctx_ph`, `ctx_oc` (`(B, 32)`), concatenated with `z_shared` into separate task towers (`ph_tower`, `oc_tower`) and independent scalar regression heads (`head_ph`, `head_oc`).

## 3. Target Leakage Guarantee & Causal Disclaimer
- **Zero Label Leakage:** Neither ground-truth `ph_clean` nor ground-truth `oc_pct_clean` ever enters `T_ph`, `T_oc`, `CrossTaskAttention`, or either prediction head; cross-task attention operates solely on learned latent representations of approved inputs.
- **No Causal Claim:** Cross-task attention weights summarize statistical alignment across learned latent aspect tokens, not causal geochemical mechanism.
