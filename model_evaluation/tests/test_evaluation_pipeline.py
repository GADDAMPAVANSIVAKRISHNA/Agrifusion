"""Verification tests for AgriFusion isolated model evaluation & reporting suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
API_DIR = PROJECT_ROOT / "services" / "api"
for p in (str(PROJECT_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_evaluation.classification_metrics import (  # noqa: E402
    evaluate_classification,
    unavailable_classification_result,
)
from model_evaluation.config import REPORTS_DIR, RESULTS_DIR  # noqa: E402
from model_evaluation.dataset_loader import (  # noqa: E402
    load_evaluated_datasets,
    verify_partition_isolation,
)
from model_evaluation.model_loader import (  # noqa: E402
    build_inventory_summary,
    load_pytorch_multitask_bundle,
    load_pytorch_single_bundle,
)
from model_evaluation.regression_metrics import compute_regression_metrics  # noqa: E402


def test_dataset_split_isolation_and_zero_duplicates() -> None:
    bundle = load_evaluated_datasets()
    audit = bundle.audit_report
    assert audit["passed"] is True
    assert audit["split_counts"] == {"train": 7000, "validation": 1500, "test": 1500, "total": 10000}
    assert audit["duplicate_sample_uids"] == 0
    assert audit["spatial_block_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert audit["location_group_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}


def test_partition_isolation_detects_synthetic_leakage() -> None:
    bundle = load_evaluated_datasets()
    leaked_test = pd.concat([bundle.test_df.iloc[:1499], bundle.train_df.iloc[:1]], ignore_index=True)
    audit = verify_partition_isolation(bundle.train_df, bundle.val_df, leaked_test)
    assert audit["passed"] is False
    assert audit["duplicate_sample_uids"] >= 1


def test_model_inventory_honest_classification() -> None:
    inv = build_inventory_summary()
    assert inv["trained_model_bundles"] == 92
    assert inv["trained_prediction_heads"] == 98
    unavail_ids = {t["task_id"]: t for t in inv["unavailable_tasks"]}
    assert unavail_ids["crop_disease_detection"]["status"] == "Not Evaluated"
    assert unavail_ids["crop_disease_detection"]["trained_models"] == 0
    assert unavail_ids["avail_n_prediction"]["status"] == "Not Evaluated"
    assert unavail_ids["ec_prediction"]["status"] == "Not Evaluated"


def test_regression_metrics_correctness_and_validation() -> None:
    yt = np.array([6.0, 7.0, 8.0, 9.0])
    yp = np.array([6.5, 7.0, 7.5, 9.0])
    m = compute_regression_metrics(yt, yp, tolerance=0.5)
    assert m["n_samples"] == 4
    assert m["mae"] == pytest.approx(0.25)
    assert m["mse"] == pytest.approx(0.125)
    assert m["rmse"] == pytest.approx(np.sqrt(0.125))
    assert m["within_tolerance_pct"] == pytest.approx(100.0)
    assert m["r2"] == pytest.approx(0.9)

    with pytest.raises(ValueError):
        compute_regression_metrics(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        compute_regression_metrics(np.array([1.0]), np.array([1.0, 2.0]))


def test_classification_metrics_and_not_evaluated_helper() -> None:
    yt = np.array([0, 0, 1, 1, 1])
    yp = np.array([0, 1, 1, 1, 0])
    probs = np.array([0.1, 0.7, 0.8, 0.9, 0.4])
    res = evaluate_classification(yt, yp, y_prob=probs)
    assert res["status"] == "Evaluated"
    assert res["accuracy"] == pytest.approx(0.6)
    assert len(res["confusion_matrix"]) == 2
    assert res["roc_auc"] is not None

    na = unavailable_classification_result(task_name="Crop Disease", reason="No test labels")
    assert na["status"] == "Not Evaluated"
    assert na["accuracy"] is None
    assert na["confusion_matrix"] is None


def test_held_out_evaluation_deliverables_integrity() -> None:
    eval_json = RESULTS_DIR / "evaluation_results.json"
    reg_csv = RESULTS_DIR / "regression_results.csv"
    cls_csv = RESULTS_DIR / "classification_results.csv"
    preds_pq = RESULTS_DIR / "test_predictions.parquet"
    md_report = REPORTS_DIR / "FINAL_MODEL_EVALUATION_REPORT.md"
    pdf_report = REPORTS_DIR / "FINAL_MODEL_EVALUATION_REPORT.pdf"

    assert eval_json.exists()
    assert reg_csv.exists()
    assert cls_csv.exists()
    assert preds_pq.exists()
    assert md_report.exists()
    assert pdf_report.exists() and pdf_report.stat().st_size > 10_000

    summary = json.loads(eval_json.read_text(encoding="utf-8"))
    assert summary["evaluation_protocol"]["retraining_performed"] is False
    assert summary["evaluation_protocol"]["test_records"] == 1500
    assert summary["evaluation_protocol"]["spatial_isolation_passed"] is True
    assert summary["crop_disease_status"]["status"] == "Not Evaluated"

    reg_df = pd.read_csv(reg_csv)
    assert len(reg_df) == 98
    assert (reg_df["n_samples"] == 1500).all()
    assert np.isfinite(reg_df["mae"]).all()
    assert np.isfinite(reg_df["rmse"]).all()
    assert np.isfinite(reg_df["r2"]).all()

    cls_df = pd.read_csv(cls_csv)
    assert (cls_df["status"] == "Not Evaluated").all()
    assert cls_df["accuracy"].isna().all()


def test_single_sample_pytorch_inference_works_on_saved_weights() -> None:
    from model_evaluation.dataset_loader import load_test_with_sequences
    from model_development.multitask_runner import _to_mt_bundle, predict_multitask_bundle
    from model_development.temporal_dataset import pack_sequences_from_df
    from model_development.temporal_runner import _to_tensor_bundle, predict_bundle

    test_df, _ = load_test_with_sequences()
    one_df = test_df.iloc[[0]].copy().reset_index(drop=True)
    one_packed = pack_sequences_from_df(one_df)
    idx = np.array([0], dtype=np.int64)

    inv = build_inventory_summary()
    by_id = {e["model_id"]: e for e in inv["entries"]}

    # Step 6 single-target PyTorch model check
    e6 = by_id["S6_D05_ph_clean"]
    m6, p6, spec6, _ = load_pytorch_single_bundle(Path(e6["artifact_path"]))
    b6 = _to_tensor_bundle(
        p6.transform_sequences(one_packed, idx),
        p6.transform_static(one_df, idx),
        np.zeros(1, dtype=np.float32),
        spec6.seq_sensors,
    )
    out6 = predict_bundle(m6, b6, p6, spec6.seq_sensors)
    assert out6.shape == (1,) and np.isfinite(out6[0])

    # Step 7 multitask PyTorch model check
    e7 = by_id["S7_M04"]
    m7, p7, spec7, _ = load_pytorch_multitask_bundle(Path(e7["artifact_path"]))
    b7 = _to_mt_bundle(
        p7.transform_sequences(one_packed, idx),
        p7.transform_static(one_df, idx),
        {"y_ph_norm": np.zeros(1, dtype=np.float32), "y_oc_norm": np.zeros(1, dtype=np.float32),
         "mask_ph": np.ones(1, dtype=np.float32), "mask_oc": np.ones(1, dtype=np.float32)},
        spec7.seq_sensors,
    )
    ph7, oc7 = predict_multitask_bundle(m7, b7, p7, spec7.seq_sensors)
    assert ph7.shape == (1,) and oc7.shape == (1,)
    assert np.isfinite(ph7[0]) and np.isfinite(oc7[0])



def test_step8_inventory_and_retrospective_report_consistency():
    """Verify exact 92-bundle / 98-head counts and honest retrospective disclosure in updated reports."""
    import json
    import pandas as pd
    from model_evaluation.config import FINAL_MODEL_REGISTRY_PATH, REPORTS_DIR, RESULTS_DIR

    summary = json.loads((RESULTS_DIR / "evaluation_results.json").read_text(encoding="utf-8"))
    reg_df = pd.read_csv(RESULTS_DIR / "regression_results.csv")
    md_text = (REPORTS_DIR / "FINAL_MODEL_EVALUATION_REPORT.md").read_text(encoding="utf-8")
    registry = json.loads(FINAL_MODEL_REGISTRY_PATH.read_text(encoding="utf-8"))

    assert summary["inventory"]["trained_model_bundles"] == 92
    assert summary["inventory"]["trained_prediction_heads"] == 98
    assert len(reg_df) == 98
    assert int((reg_df["target"] == "ph_clean").sum()) == 49
    assert int((reg_df["target"] == "oc_pct_clean").sum()) == 49

    low_md = md_text.lower()
    assert "retrospective held-out" in low_md
    assert "untouched held-out" not in low_md
    assert "49" in md_text

    assert registry["test_set_exposure_status"]["exposed"] is True
    assert registry["test_set_exposure_status"]["used_for_step8_selection"] is False
    assert registry["model_inventory"]["total_saved_bundles"] == 92
    assert registry["model_inventory"]["total_prediction_heads"] == 98


def test_streamlit_dashboard_renders_all_pages_and_live_inference():
    """Run AppTest across all 8 Streamlit pages and execute live model inference without errors."""
    from streamlit.testing.v1 import AppTest
    from model_evaluation.config import PROJECT_ROOT

    app_path = PROJECT_ROOT / "model_evaluation" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=90)
    at.run()
    assert not at.exception

    assert len(at.sidebar.radio) >= 1
    pages = list(at.sidebar.radio[0].options)
    assert len(pages) == 8

    # Overview renders retrospective notice cleanly
    notice_texts = " ".join(
        str(getattr(el, "value", "")) for el in [*at.info, *at.warning, *at.markdown]
    ).lower()
    assert "retrospective" in notice_texts

    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on Streamlit page: {page_name}"

        if page_name == "Live Model Testing":
            warn_texts = " ".join(str(getattr(w, "value", "")) for w in at.warning)
            assert "RESEARCH POINT-SAMPLE INFERENCE ONLY" in warn_texts
            run_btns = [b for b in at.button if "Run Real Model Prediction" in (b.label or "")]
            assert len(run_btns) == 1
            run_btns[0].click().run()
            assert not at.exception
            assert len(at.metric) >= 2
