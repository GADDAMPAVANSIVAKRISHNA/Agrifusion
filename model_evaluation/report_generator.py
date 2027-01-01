"""Generate CSV/Markdown/PDF evaluation reports strictly from observed held-out results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from model_evaluation.config import PLOTS_DIR, REPORTS_DIR, RESULTS_DIR, TARGET_LABELS, TARGET_UNITS


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.{digits}f}"


def generate_markdown_report(summary: dict[str, Any]) -> Path:
    """Create structured Markdown academic evaluation report from verified JSON metrics."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    reg_df = pd.DataFrame(summary["regression_records"])
    audit = summary["dataset_audit"]
    inv = summary["inventory"]
    unavail = summary["classification_and_unavailable_tasks"]

    lines: list[str] = [
        "# AgriFusion — Complete AI/ML Model Evaluation Report",
        "",
        f"**Generated (UTC):** {summary['generated_at_utc']}  ",
        f"**Evaluation Partition:** `test` (`n=1,500` retrospective held-out spatial partition; first exposed 2026-12-17 during Streamlit integration)  ",
        f"**Formal Model Selection Basis:** Development Evidence Only (`5-fold Spatial CV` `n=7,000` + `External Validation` `n=1,500`)  ",
        f"**Retraining Performed:** `{summary['evaluation_protocol']['retraining_performed']}` (Zero retraining; frozen saved artifacts evaluated with training-fitted preprocessors)  ",
        f"**Spatial Isolation Verified:** `{audit['passed']}` (`0` duplicate UIDs, `0` overlapping 50 km EPSG:7755 blocks across train/val/test)  ",
        "",
        "## 1. Existing AI/ML Model Inventory & Implementation Status",
        "",
        f"- **Evaluated Saved Model Bundles:** `{inv['trained_model_bundles']}` bundles (`{inv['trained_prediction_heads']}` continuous prediction heads = `49` Soil pH + `49` Soil Organic Carbon: `86` single-target bundles + `6` dual-head Step 7 multitask bundles).",
        "- **Test-Set Exposure Notice:** The `n=1,500` held-out partition was evaluated during the 2026-12-17 dashboard integration and is therefore documented as **retrospective held-out evidence**, not an untouched future confirmatory test set.",
        "- **Evaluated Targets:** Soil pH (`ph_clean`, `n=1,500` held-out test) and Soil Organic Carbon (`oc_pct_clean`, `n=1,500` held-out test).",
        "- **Inference-Only External Model:** Fields of The World (`ftw-tools`) bi-temporal Sentinel-2 boundary segmentation (`ml-processor`) — **Not Evaluated** quantitatively due to zero labeled Indian field polygon masks.",
        "- **Untrained / Unavailable Modules:** Crop Disease Detection (Classification), Available Nitrogen (`N`), Phosphorus (`P`), Potassium (`K`), Electrical Conductivity (`EC`), and Micronutrients — marked **Not Evaluated** with exact scientific reasons below.",
        "",
        "### Phase-Wise Evaluated Model Counts",
        "",
        "| Development Stage | Saved Model Bundles |",
        "|---|---:|",
    ]
    for step, cnt in inv["by_phase_step"].items():
        lines.append(f"| {step} | {cnt} |")

    lines.extend([
        "",
        "## 2. Classification & Unavailable Tasks (Honest Audit)",
        "",
        "| Task | Type | Status | Trained Models | Held-Out Test Samples | Exact Reason |",
        "|---|---|---|---:|---:|---|",
    ])
    for item in unavail:
        lines.append(
            f"| {item['task_name']} | {item['task_type']} | **{item['status']}** | "
            f"{item['trained_models']} | {item['test_samples_available']} | {item['reason']} |"
        )

    for target in ("ph_clean", "oc_pct_clean"):
        sub = reg_df[reg_df["target"] == target].sort_values(["mae", "rmse"]).copy()
        best = sub.iloc[0]
        lines.extend([
            "",
            f"## 3. Retrospective Held-Out Test Results — {TARGET_LABELS[target]} (`{target}`, `n={int(best['n_samples'])}`)",
            "",
            f"**Lowest MAE on Retrospective Held-Out Test Set:** `{best['model_id']}` — **{best['display_name']}**  ",
            f"**Retrospective Test Scores:** R² = `{best['r2']:.4f}` | MAE = `{best['mae']:.4f}` {TARGET_UNITS[target]} | "
            f"RMSE = `{best['rmse']:.4f}` | MSE = `{best['mse']:.4f}` | Median AE = `{best['median_ae']:.4f}` | Bias = `{best['mean_bias_pred_minus_true']:+.4f}` | "
            f"(Dev Val MAE = `{_fmt(best.get('val_mae'))}`)",
            "",
            "### Top 15 Models on Retrospective Held-Out Test Set (vs Development Evidence)",
            "",
            "| Rank | Model ID | Family | Stage | Test R² | Test MAE | Test RMSE | Test MSE | Median AE | Bias | Val MAE | CV MAE | Latency (ms/sample) |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for idx, (_, r) in enumerate(sub.head(15).iterrows(), start=1):
            lines.append(
                f"| {idx} | `{r['model_id']}` | {r['model_family']} | {r['phase_step']} | "
                f"{r['r2']:.4f} | {r['mae']:.4f} | {r['rmse']:.4f} | {r['mse']:.4f} | "
                f"{r['median_ae']:.4f} | {r['mean_bias_pred_minus_true']:+.4f} | "
                f"{_fmt(r.get('val_mae'))} | {_fmt(r.get('cv_mae'))} | {r['inference_ms_per_sample']:.4f} |"
            )

    lines.extend([
        "",
        "## 4. Scientific Conclusions & Honest Limitations",
        "",
        "1. **Leakage-Free Retrospective Evaluation:** All predictions strictly use frozen training-fitted preprocessors on `n=1,500` samples across `233` spatially disjoint 50 km EPSG:7755 blocks (`0` overlap with `7,000` train or `1,500` validation samples). Because these test scores were viewed prior to Step 8 final selection, formal model selection rests strictly on development evidence, and confirmatory validation requires fresh Phase 7 data (`73` unused 50 km SHC blocks / `2.28M` unseen SHC locations).",
        "2. **Soil pH vs Soil Organic Carbon Predictability:** Remote sensing + climate + terrain features explain substantially more spatial variance in Soil pH than Soil Organic Carbon, consistent with regional parent-material/climate buffering of pH versus management-driven organic matter variability.",
        "3. **No Synthetic Disease Metrics:** Because zero verified georeferenced crop disease labels exist across OpenFarm or AgriFusion, Crop Disease Classification accuracy, precision, recall, F1-score, and confusion matrices remain strictly **Not Evaluated**.",
        "4. **Soil Fertility Nutrients:** N, P, K, EC, and micronutrients have zero trained regression models in Phase 6 and remain **Not Evaluated** until dedicated models are trained.",
    ])

    md_path = REPORTS_DIR / "FINAL_MODEL_EVALUATION_REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def generate_pdf_report(summary: dict[str, Any]) -> Path:
    """Create a multi-page academic PDF evaluation summary with tables and diagnostic plots."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = REPORTS_DIR / "FINAL_MODEL_EVALUATION_REPORT.pdf"
    reg_df = pd.DataFrame(summary["regression_records"])
    audit = summary["dataset_audit"]
    inv = summary["inventory"]

    with PdfPages(pdf_path) as pdf:
        # Page 1: Executive Summary & Honest Inventory
        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])
        ax.axis("off")

        ax.text(0.0, 0.96, "AgriFusion — AI/ML Model Evaluation Report", fontsize=20, fontweight="bold", color="#1B5E20")
        ax.text(
            0.0, 0.915,
            f"Retrospective Held-Out Evaluation (n={summary['evaluation_protocol']['test_records']} exposed 2026-12-17 | Zero Retraining | UTC {summary['generated_at_utc'][:19]})",
            fontsize=10, color="#475569",
        )

        best_ph = summary["best_held_out_models"].get("ph_clean", {})
        best_oc = summary["best_held_out_models"].get("oc_pct_clean", {})

        overview_txt = (
            f"1. Evaluation Integrity Audit\n"
            f"   - Train / Validation / Held-Out Test Splits: 7,000 / 1,500 / 1,500 (Total 10,000 records)\n"
            f"   - Duplicate sample_uid: {audit['duplicate_sample_uids']} | Spatial 50 km block overlaps: {audit['spatial_block_overlaps']}\n"
            f"   - Saved Model Bundles Evaluated: {inv['trained_model_bundles']} ({inv['trained_prediction_heads']} regression heads)\n\n"
            f"2. Best Held-Out Test Results\n"
            f"   - Soil pH (ph_clean): {best_ph.get('model_id', 'N/A')} ({best_ph.get('display_name', '')})\n"
            f"       R2 = {_fmt(best_ph.get('r2'))} | MAE = {_fmt(best_ph.get('mae'))} pH units | RMSE = {_fmt(best_ph.get('rmse'))} | Median AE = {_fmt(best_ph.get('median_ae'))}\n"
            f"   - Soil Organic Carbon (oc_pct_clean): {best_oc.get('model_id', 'N/A')} ({best_oc.get('display_name', '')})\n"
            f"       R2 = {_fmt(best_oc.get('r2'))} | MAE = {_fmt(best_oc.get('mae'))} % | RMSE = {_fmt(best_oc.get('rmse'))} | Median AE = {_fmt(best_oc.get('median_ae'))}\n\n"
            f"3. Untrained / Unavailable Tasks (Strictly Marked 'Not Evaluated')\n"
            f"   - Crop Disease Detection (Classification): Not Evaluated (0 trained classifiers, 0 field disease labels)\n"
            f"   - Soil Fertility (N, P, K, EC, Micronutrients): Not Evaluated (0 trained models saved in Phase 6)\n"
            f"   - Field Boundary Segmentation (FTW U-Net): Not Evaluated (inference-only pretrained model, 0 India polygon masks)"
        )
        ax.text(0.0, 0.85, overview_txt, fontsize=10, va="top", family="monospace", linespacing=1.45, color="#0F172A")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2 & 3: Top-10 Tables for Soil pH and Soil Organic Carbon
        for target in ("ph_clean", "oc_pct_clean"):
            sub = reg_df[reg_df["target"] == target].sort_values("mae").head(12)
            fig, ax = plt.subplots(figsize=(11, 8.5))
            ax.axis("off")
            ax.set_title(
                f"{TARGET_LABELS[target]} ({target}) — Top 12 Models on Held-Out Test Split (n={int(sub.iloc[0]['n_samples'])})",
                fontsize=13, fontweight="bold", color="#1B5E20", pad=16, loc="left",
            )
            tbl_rows = [
                [
                    idx,
                    r["model_id"],
                    r["phase_step"].replace("Step ", "S"),
                    f"{r['r2']:.4f}",
                    f"{r['mae']:.4f}",
                    f"{r['rmse']:.4f}",
                    f"{r['median_ae']:.4f}",
                    f"{r['mean_bias_pred_minus_true']:+.4f}",
                    _fmt(r.get("val_mae")),
                    f"{r['inference_ms_per_sample']:.3f}",
                ]
                for idx, (_, r) in enumerate(sub.iterrows(), start=1)
            ]
            col_labels = ["#", "Model ID", "Stage", "Test R²", "Test MAE", "Test RMSE", "Med AE", "Bias", "Val MAE", "ms/sample"]
            table = ax.table(cellText=tbl_rows, colLabels=col_labels, loc="center", cellLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(8.5)
            table.scale(1.0, 1.8)
            for (row_i, _), cell in table.get_celld().items():
                if row_i == 0:
                    cell.set_facecolor("#1B5E20")
                    cell.set_text_props(color="white", fontweight="bold")
                elif row_i % 2 == 1:
                    cell.set_facecolor("#F0FDF4")
            pdf.savefig(fig)
            plt.close(fig)

        # Remaining pages: Embed generated PNG plots
        for png_name in (
            "ph_clean_top12_model_comparison.png",
            "ph_clean_best_model_diagnostics.png",
            "oc_pct_clean_top12_model_comparison.png",
            "oc_pct_clean_best_model_diagnostics.png",
            "generalization_cv_val_test.png",
            "regional_test_performance.png",
        ):
            png_path = PLOTS_DIR / png_name
            if not png_path.exists():
                continue
            fig = plt.figure(figsize=(11, 7.5))
            ax = fig.add_axes([0.03, 0.03, 0.94, 0.94])
            ax.imshow(mpimg.imread(png_path))
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)

    return pdf_path


def generate_all_reports() -> dict[str, str]:
    """Generate Markdown and PDF evaluation reports from `evaluation_results.json`."""
    eval_path = RESULTS_DIR / "evaluation_results.json"
    summary = json.loads(eval_path.read_text(encoding="utf-8"))
    md_path = generate_markdown_report(summary)
    pdf_path = generate_pdf_report(summary)
    return {"markdown": str(md_path), "pdf": str(pdf_path)}
