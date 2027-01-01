"""Inspect rank, rank deficiency and coefficient magnitudes for linear baselines."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(r"C:\OpenFarm\OpenFarm")
FUSED = ROOT / "services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet"
MASTER = ROOT / "services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet"
SCHEMA = ROOT / "AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json"
OUTPUT = ROOT / "services/api/model_development/phase6_step1_output"


def main():
    predictors = json.loads(SCHEMA.read_text(encoding="utf-8"))["approved_predictors"]
    fused = pq.read_table(FUSED).to_pandas()
    master = pq.read_table(MASTER).to_pandas()
    frame = fused.merge(
        master[["sample_uid", "primary_split"]],
        on="sample_uid",
        how="inner",
        validate="one_to_one",
    )
    train = frame[frame["primary_split"] == "train"]
    audit = []
    for target in ("ph_clean", "oc_pct_clean"):
        target_train = train[train[target].notna()]
        for algorithm in ("linear", "ridge"):
            model_path = OUTPUT / f"{target}_{algorithm}_model.joblib"
            pipe = joblib.load(model_path)
            transformed = pipe.named_steps["preprocessor"].transform(target_train[predictors])
            dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
            rank = int(np.linalg.matrix_rank(dense))
            coefficients = np.asarray(pipe.named_steps["model"].coef_).ravel()
            finite = np.isfinite(coefficients)
            audit.append({
                "target": target,
                "algorithm": algorithm,
                "input_rows": len(target_train),
                "input_predictor_count": len(predictors),
                "transformed_feature_count": dense.shape[1],
                "transformed_matrix_rank": rank,
                "rank_deficient": rank < dense.shape[1],
                "coefficient_count": len(coefficients),
                "finite_coefficient_count": int(finite.sum()),
                "max_absolute_coefficient": float(np.max(np.abs(coefficients[finite]))) if finite.any() else None,
                "coefficient_std": float(np.std(coefficients[finite])) if finite.any() else None,
            })
    pd.DataFrame(audit).to_csv(OUTPUT / "AGRIFUSION_LINEAR_COEFFICIENT_AUDIT.csv", index=False)
    (OUTPUT / "AGRIFUSION_LINEAR_COEFFICIENT_AUDIT.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
