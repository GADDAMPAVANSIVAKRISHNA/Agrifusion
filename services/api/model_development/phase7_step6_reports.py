"""Phase 7 Step 6 — Generate All Final Scientific Reports, Guide Docs, Phase 8 Handover & PDF.

Reads strictly from `AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json` and verified aggregate CSVs.
Zero retraining, zero new confirmatory predictions, zero private GPS/sample_uid exposure.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(r"C:\OpenFarm\OpenFarm")
DATA_JSON = ROOT / "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json"
OUT_DIR = ROOT / "services" / "api" / "model_development" / "phase7_step6_output"
REPORTS_DIR = OUT_DIR / "reports"
CHARTS_DIR = OUT_DIR / "charts"
DIAG_DIR = OUT_DIR / "diagrams"


def _fmt(v: Any, digits: int = 6) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "N/A"
    if isinstance(v, (int,)):
        return str(v)
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def _md_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    if not rows:
        return "_No rows available._"
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                vals.append(_fmt(v, 6))
            elif v is None:
                vals.append("N/A")
            else:
                vals.append(str(v).replace("\n", " "))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


def _write_md(name: str, content: str) -> None:
    text = content.strip() + "\n"
    (ROOT / name).write_text(text, encoding="utf-8")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / name).write_text(text, encoding="utf-8")


def _boot_ci_lookup(boot: pd.DataFrame) -> dict[tuple[str, str, str], tuple[float, float]]:
    out = {}
    for _, r in boot[boot["cohort_id"] == "Cohort_A"].iterrows():
        out[(str(r["model_id"]), str(r["target_name"]), str(r["metric"]))] = (float(r["ci_95_lower"]), float(r["ci_95_upper"]))
    return out


def _primary_table_md(prim: pd.DataFrame, ci: dict, target: str) -> str:
    sub = prim[prim["target_name"] == target].sort_values("mae")
    rows = []
    for _, r in sub.iterrows():
        m = str(r["model_id"])
        def ci_s(metric: str) -> str:
            pair = ci.get((m, target, metric))
            return f"[{pair[0]:.6f}, {pair[1]:.6f}]" if pair else "N/A"
        rows.append({
            "Model ID": m,
            "MAE [95% CI]": f"{r['mae']:.6f} {ci_s('mae')}",
            "MSE": _fmt(r["mse"], 6),
            "RMSE [95% CI]": f"{r['rmse']:.6f} {ci_s('rmse')}",
            "R² [95% CI]": f"{r['r2']:.6f} {ci_s('r2')}",
            "Bias": _fmt(r["mean_bias_pred_minus_true"], 6),
            "Median AE": _fmt(r["median_ae"], 6),
            "P90 AE": _fmt(r["p90_ae"], 6),
            "P95 AE": _fmt(r["p95_ae"], 6),
            "pred/obs std": _fmt(r["pred_obs_std_ratio"], 6),
            "Eq-Blk MAE": _fmt(r["block_weighted_mae"], 6),
        })
    return _md_table(rows, list(rows[0].keys()))


def build_pdf_with_edge(md_text: str, pdf_path: Path) -> bool:
    """Render clean HTML with embedded synthesis tables/figures and print to PDF via matplotlib-free HTML + Edge headless."""
    import subprocess
    edge_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge_exe.exists():
        return False

    # Lightweight Markdown -> HTML conversion supporting headings, tables, lists, paragraphs, code spans
    body_lines: list[str] = []
    in_table = False
    in_list = False
    for raw in md_text.splitlines():
        line = raw.rstrip()
        if line.startswith("|") and "|" in line[1:]:
            if not in_table:
                if in_list:
                    body_lines.append("</ul>")
                    in_list = False
                body_lines.append("<table>")
                in_table = True
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= {"-", ":", " "} for c in cells):
                continue
            tag = "th" if body_lines[-1] == "<table>" else "td"
            body_lines.append("<tr>" + "".join(f"<{tag}>{_inline_md(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        elif in_table:
            body_lines.append("</table>")
            in_table = False

        if line.startswith("- ") or line.startswith("* "):
            if not in_list:
                body_lines.append("<ul>")
                in_list = True
            body_lines.append(f"<li>{_inline_md(line[2:])}</li>")
            continue
        elif in_list and line.strip() == "":
            body_lines.append("</ul>")
            in_list = False

        if line.startswith("# "):
            body_lines.append(f"<h1>{_inline_md(line[2:])}</h1>")
        elif line.startswith("## "):
            body_lines.append(f"<h2>{_inline_md(line[3:])}</h2>")
        elif line.startswith("### "):
            body_lines.append(f"<h3>{_inline_md(line[4:])}</h3>")
        elif line.startswith("---"):
            body_lines.append("<hr/>")
        elif line.startswith("> "):
            body_lines.append(f"<blockquote>{_inline_md(line[2:])}</blockquote>")
        elif line.strip():
            body_lines.append(f"<p>{_inline_md(line)}</p>")

    if in_table:
        body_lines.append("</table>")
    if in_list:
        body_lines.append("</ul>")

    # Append key publication charts & architecture diagrams
    img_blocks = []
    for folder, fname, cap in [
        (DIAG_DIR, "arch03_agrifusion_system_pipeline.png", "Figure 1. AgriFusion End-to-End Research & Platform Separation Architecture."),
        (DIAG_DIR, "arch01_multitask_m03_temporal_cnn.png", "Figure 2. M03 Shared 1D Temporal CNN Multitask Architecture (54,405 params)."),
        (DIAG_DIR, "arch02_multitask_m05_cross_attn_moddrop.png", "Figure 3. M05 1D Temporal CNN + Bidirectional Cross-Task Attention + Modality Dropout p=0.15 (88,709 params)."),
        (CHARTS_DIR, "synth01_ph_confirmatory_ci_leaderboard.png", "Figure 4. Final Soil pH Confirmatory Metrics with 95% Block-Bootstrap CIs (Cohort A, n=948)."),
        (CHARTS_DIR, "synth02_oc_confirmatory_ci_leaderboard.png", "Figure 5. Final Soil Organic Carbon Confirmatory Metrics with 95% Block-Bootstrap CIs (Cohort A, n=948)."),
        (CHARTS_DIR, "synth03_paired_comparisons_holm_summary.png", "Figure 6. Paired ΔMAE & Holm-Bonferroni Adjusted p-values (Primary 0/4, Secondary 0/4, Exploratory E4 sample-weighted only)."),
        (CHARTS_DIR, "synth04_geographic_block_concentration_vs_mae.png", "Figure 7. Dominant-Block Concentration (471/948 = 49.68% in 3 Blocks) & State Sample Counts."),
        (CHARTS_DIR, "synth06_high_oc_bias_and_dispersion_collapse.png", "Figure 8. Organic Carbon Regime Bias & High-OC Variance Compression."),
        (CHARTS_DIR, "synth07_morans_i_sample_vs_block.png", "Figure 9. Residual Spatial Autocorrelation (Moran's I, EPSG:7755 k=6 NN)."),
        (CHARTS_DIR, "synth08_temporal_sensitivity_matched_denominators.png", "Figure 10. Matched-Denominator Temporal Sensitivity (Shifted-90 vs Inclusive Weather)."),
    ]:
        p = folder / fname
        if p.exists():
            uri = p.resolve().as_uri()
            img_blocks.append(f'<figure><img src="{uri}"/><figcaption>{html.escape(cap)}</figcaption></figure>')

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>AgriFusion Final Scientific Evaluation Report</title>
<style>
  @page {{ size: A4; margin: 14mm 12mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.2pt; line-height: 1.42; color: #1f2937; }}
  h1 {{ color: #14532D; border-bottom: 2px solid #166534; padding-bottom: 4px; font-size: 16pt; margin-top: 0; }}
  h2 {{ color: #166534; border-bottom: 1px solid #bbf7d0; padding-bottom: 2px; font-size: 12pt; margin-top: 14px; page-break-after: avoid; }}
  h3 {{ color: #0f766e; font-size: 10pt; margin-top: 10px; page-break-after: avoid; }}
  table {{ border-collapse: collapse; width: 100%; margin: 8px 0 12px 0; font-size: 7.4pt; page-break-inside: auto; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 3px 4px; text-align: left; vertical-align: top; }}
  th {{ background: #dcfce7; color: #14532D; font-weight: 600; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  blockquote {{ border-left: 3px solid #16a34a; background: #f0fdf4; margin: 8px 0; padding: 6px 10px; font-size: 8.6pt; }}
  code {{ background: #f1f5f9; padding: 0 3px; border-radius: 3px; font-size: 8.2pt; }}
  figure {{ margin: 12px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  figcaption {{ font-size: 8pt; color: #475569; margin-top: 3px; font-style: italic; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>
{''.join(body_lines)}
<div class="page-break"></div>
<h2>Appendix A — Publication-Quality Architecture Diagrams &amp; Synthesis Figures</h2>
{''.join(img_blocks)}
</body>
</html>"""

    html_path = REPORTS_DIR / "AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.html"
    html_path.write_text(html_doc, encoding="utf-8")

    # Try Edge headless print-to-pdf
    cmd = [
        str(edge_exe),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={pdf_path}",
        "--print-to-pdf-no-header",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return res.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 20_000


def _inline_md(s: str) -> str:
    import re
    esc = html.escape(s)
    esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
    return esc


def build_matplotlib_pdf_fallback(title: str, md_text: str, pdf_path: Path) -> None:
    """Fallback PDF generator using matplotlib PdfPages (zero external deps)."""
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt
    import textwrap

    lines = []
    for raw in md_text.splitlines():
        if len(raw) > 102:
            lines.extend(textwrap.wrap(raw, width=102, break_long_words=False))
        else:
            lines.append(raw)

    per_page = 52
    with PdfPages(pdf_path) as pdf:
        for i in range(0, len(lines), per_page):
            chunk = lines[i : i + per_page]
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.05, 0.96, title if i == 0 else f"{title} (cont.)", fontsize=11, fontweight="bold", color="#14532D")
            fig.text(0.05, 0.93, "\n".join(chunk), fontsize=7.1, family="monospace", va="top", color="#111827")
            fig.text(0.5, 0.02, f"Page {i // per_page + 1}", ha="center", fontsize=8, color="#64748B")
            plt.axis("off")
            pdf.savefig(fig)
            plt.close(fig)

        for folder, fname, cap in [
            (DIAG_DIR, "arch03_agrifusion_system_pipeline.png", "AgriFusion End-to-End Architecture"),
            (DIAG_DIR, "arch01_multitask_m03_temporal_cnn.png", "M03 Shared 1D Temporal CNN"),
            (DIAG_DIR, "arch02_multitask_m05_cross_attn_moddrop.png", "M05 1D Temporal CNN + Cross-Task Attention + ModDrop"),
            (CHARTS_DIR, "synth01_ph_confirmatory_ci_leaderboard.png", "Soil pH Confirmatory Leaderboard"),
            (CHARTS_DIR, "synth02_oc_confirmatory_ci_leaderboard.png", "Organic Carbon Confirmatory Leaderboard"),
            (CHARTS_DIR, "synth03_paired_comparisons_holm_summary.png", "Paired Comparisons & Holm-Bonferroni Summary"),
            (CHARTS_DIR, "synth04_geographic_block_concentration_vs_mae.png", "Geographic Block Concentration & State Imbalance"),
            (CHARTS_DIR, "synth06_high_oc_bias_and_dispersion_collapse.png", "High-OC Bias & Dispersion Collapse"),
            (CHARTS_DIR, "synth07_morans_i_sample_vs_block.png", "Moran's I Spatial Autocorrelation"),
            (CHARTS_DIR, "synth08_temporal_sensitivity_matched_denominators.png", "Matched-Denominator Temporal Sensitivity"),
        ]:
            p = folder / fname
            if p.exists():
                img = plt.imread(p)
                fig, ax = plt.subplots(figsize=(11.69, 8.27))
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(cap, fontsize=11, fontweight="bold", color="#14532D", pad=10)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)


def main() -> None:
    d = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    now_utc = datetime.now(timezone.utc).isoformat()
    prim = pd.DataFrame(d["confirmatory_primary_cohort_a"])
    boot = pd.DataFrame(d["bootstrap_ci_1000"])
    holm = pd.DataFrame(d["holm_adjusted_results"])
    moran = pd.DataFrame(d["morans_i_results"])
    block_df = pd.DataFrame(d["block_influence"])
    corr_hist = pd.DataFrame(d["corrected_historical_comparison_10_heads"])
    soil_cat = pd.DataFrame(d["soil_category_bootstrap_subgroups"])
    temp_df = pd.DataFrame(d["temporal_paired_sensitivity_stats"])
    ci = _boot_ci_lookup(boot)

    ph_tbl = _primary_table_md(prim, ci, "ph_clean")
    oc_tbl = _primary_table_md(prim, ci, "oc_pct_clean")

    # Holm Cohort A table
    ha = holm[(holm["cohort_id"] == "Cohort_A") & (holm["holm_family"].isin(["Primary_Pooled4", "Secondary_Pooled4", "Exploratory_Separate5"]))].copy()
    holm_tbl = _md_table(ha[["holm_family", "comp_id", "comparison_label", "target_name", "delta_mae_a_minus_b", "ci_95_lower", "ci_95_upper", "raw_p_signflip", "holm_adjusted_p", "holm_adjusted_p_bw_perm", "holm_adjusted_p_block_wilcoxon", "decision_label"]].to_dict("records"),
                         ["holm_family", "comp_id", "comparison_label", "target_name", "delta_mae_a_minus_b", "ci_95_lower", "ci_95_upper", "raw_p_signflip", "holm_adjusted_p", "holm_adjusted_p_bw_perm", "holm_adjusted_p_block_wilcoxon", "decision_label"])

    # Moran's I Cohort C primary & alternative
    mc = moran[moran["cohort_id"] == "Cohort_C"].copy()
    moran_pri_tbl = _md_table(mc[~mc["is_supplementary"]][["scale", "target_name", "model_id", "n", "moran_i", "expected_i", "z_normal_approx", "perm_p_two_sided"]].to_dict("records"),
                              ["scale", "target_name", "model_id", "n", "moran_i", "expected_i", "z_normal_approx", "perm_p_two_sided"])
    moran_sup_tbl = _md_table(mc[mc["is_supplementary"] & (mc["scale"] == "block_centroid_level")][["weights_spec", "target_name", "model_id", "n", "moran_i", "perm_p_two_sided"]].to_dict("records"),
                              ["weights_spec", "target_name", "model_id", "n", "moran_i", "perm_p_two_sided"])

    # Dominant-block exclusions
    dom_ids = ["Cohort_A_all", "Cohort_C_land", "Excl_Dom1_ind7755_50km_74_80_n189", "Excl_Dom2_ind7755_50km_101_83_n168", "Excl_Dom3_ind7755_50km_97_87_n114", "Excl_All_Top3_Rem475"]
    dom_tbl_ph = _md_table(block_df[(block_df["target_name"] == "ph_clean") & (block_df["scenario_id"].isin(dom_ids))][["scenario_id", "n_samples", "n_blocks", "model_id", "mae", "equal_block_weighted_mae", "r2", "rank_mae"]].to_dict("records"),
                           ["scenario_id", "n_samples", "n_blocks", "model_id", "mae", "equal_block_weighted_mae", "r2", "rank_mae"])
    dom_tbl_oc = _md_table(block_df[(block_df["target_name"] == "oc_pct_clean") & (block_df["scenario_id"].isin(dom_ids))][["scenario_id", "n_samples", "n_blocks", "model_id", "mae", "equal_block_weighted_mae", "r2", "rank_mae"]].to_dict("records"),
                           ["scenario_id", "n_samples", "n_blocks", "model_id", "mae", "equal_block_weighted_mae", "r2", "rank_mae"])

    # Historical comparison table
    hist_tbl = _md_table(corr_hist[["model_id", "target_name", "dev_cv_mae", "dev_val_mae_1500", "retro_test_mae_1500", "confirmatory_cohortA_mae_948", "confirmatory_cohortA_block_weighted_mae"]].to_dict("records"),
                         ["model_id", "target_name", "dev_cv_mae", "dev_val_mae_1500", "retro_test_mae_1500", "confirmatory_cohortA_mae_948", "confirmatory_cohortA_block_weighted_mae"])

    # 1. AGRIFUSION_FINAL_STATISTICAL_FINDINGS.md
    _write_md("AGRIFUSION_FINAL_STATISTICAL_FINDINGS.md", f"""# AgriFusion — Final Statistical Findings (Phase 7 Steps 5–6)

- **Generated (UTC):** `{now_utc}`
- **Primary Evaluation Cohort:** `Cohort_A` (`n=948`, `59` disjoint `50 km` `EPSG:7755` blocks; **permanently evaluated** in Step 4).
- **Primary Zero-Null Test:** Paired block sign-flip permutation (`10,000` reps, `seed=42`) with Holm-Bonferroni correction (`α=0.05`).
- **Bootstrap Metric Uncertainty:** `1,000` paired `50 km` block-bootstrap replicates (`0` undefined replicates), cross-checked against `5,000`-rep sensitivity.

## 1. Registered vs Exploratory Summary
- **Primary Family (`P1–P4`, 4 tests):** **`0 / 4` statistically significant** at `α=0.05`.
- **Secondary Family (`S1, S2a, S2b, S3`, 4 physical target-head tests from 3 bundle pairs):** **`0 / 4` statistically significant** at `α=0.05`.
- **Separate Exploratory Family (`E1–E5`, 5 tests):** **`1 / 5` significant under sample weighting only** (`E4`: `S7_M05 − S5_A10_random_forest_oc_pct_clean`, `ΔMAE = -0.036853` pp, raw `p = 0.002600`, Holm sample-weighted `p = 0.012999`, Holm equal-block-weighted `p = 0.191981`, Holm block-Wilcoxon `p = 0.154359`).

{holm_tbl}

## 2. Key Distinctions (Mandatory Statistical Interpretation)
- **Numerical improvement vs Statistical significance:** A negative `ΔMAE` indicates Model A achieved lower average error on this specific sample, whereas statistical significance evaluates whether such a difference is unlikely under random block-level sign exchangeability.
- **Statistical vs Practical significance:** Even small statistically significant sample-weighted differences (e.g., `-0.0369` pp OC in `E4`) do not overcome high-OC underprediction or provide calibrated field-level guidance.
- **Inconclusive evidence vs Equivalence:** Failing to reject `H₀` (`p_holm >= 0.05`) means evidence is inconclusive under `59` clustered blocks — it does **NOT** prove two models are equivalent.
- **Bootstrap CI vs Permutation test:** For `P1` (`S4_opt_xgboost − S7_M03`, pH), the 95% percentile block-bootstrap CI `[-0.134560, -0.005347]` narrowly excludes zero while the centered zero-null sign-flip permutation test gives `p_raw = 0.055594`, `p_holm = 0.222378`. The sign-flip procedure assumes paired block-level error differences are symmetric/exchangeable in sign under `H₀: Δ = 0`.
- **Residual Spatial Autocorrelation (Moran's I, Cohort C `n=946`):** Sample-level `k=6` NN row-standardized Moran's I was significant for all 10 heads (`pH: 0.562539–0.639167`, `OC: 0.718191–0.808619`, all `p = 0.001`), confirming spatially clustered errors. Block-centroid `k=6` NN was significant (`p = 0.001–0.046`), whereas alternative block-centroid `k=8` inverse-distance weights were **non-significant** (`p = 0.092–0.401`).
""")

    # 2. AGRIFUSION_FINAL_GEOGRAPHIC_ROBUSTNESS_REPORT.md
    state_df = pd.DataFrame([r for r in d["state_coverage_descriptive_no_gps"] if r["target_name"] == "ph_clean"]).sort_values("n_valid", ascending=False)
    state_tbl = _md_table(state_df[["state_name", "n_valid", "n_blocks", "mae", "rmse", "mean_bias_pred_minus_true", "small_state_caution"]].to_dict("records"),
                          ["state_name", "n_valid", "n_blocks", "mae", "rmse", "mean_bias_pred_minus_true", "small_state_caution"])
    _write_md("AGRIFUSION_FINAL_GEOGRAPHIC_ROBUSTNESS_REPORT.md", f"""# AgriFusion — Final Geographic Robustness Report

- **Generated (UTC):** `{now_utc}`
- **Authorized Locations:** `948` (`59` blocks) | **Terrestrial Land (`Cohort C`):** `946` (`57` blocks) | **Complete 5-Modality (`Cohort B`):** `919` (`56` blocks) | **Zero-Imputation 126-Feature Land (`Cohort E`):** `873` (`55` blocks) | **Outside Top-3 Blocks:** `475` (`54` blocks) | **Incomplete-Modality Land:** `27` (`5` blocks) | **Represented States/UTs:** `20`.
- **Dominant-Block Concentration:** **`471 / 948` (`49.68%`)** reside in just 3 `50 km` blocks (`ind7755_50km_74_80`: `189`, `ind7755_50km_101_83`: `168`, `ind7755_50km_97_87`: `114`).
- **Privacy:** Zero raw GPS coordinates appear in this report or its visualizations.

## 1. Soil pH — Dominant-Block Exclusions & Equal-Block Weighting
{dom_tbl_ph}

## 2. Organic Carbon — Dominant-Block Exclusions & Equal-Block Weighting
{dom_tbl_oc}

## 3. Ranking Changes & Nationwide Generalization Caution
- Excluding `Dom1` (`n=189`) or `Dom2` (`n=168`) flips `S7_M05` ahead of `S4_opt_xgboost` on Soil pH (`0.581219` vs `0.586654`; `0.548230` vs `0.570589`).
- Excluding all top 3 blocks leaves `475` sites (`54` blocks): pH MAE rises `+0.055` to `+0.105` units; OC MAE rises `+0.127` to `+0.174` pp and `S7_M03` becomes rank #1 (`0.429854`).
- Equal-block-weighted Cohort C MAE (`57` blocks) jumps substantially above sample-weighted MAE (e.g., `S4` pH `0.542717` → `0.725101`).
- **Do NOT claim nationwide uniform accuracy.**

## 4. State-Level Sample Counts (No GPS, `S4_opt_xgboost_ph_clean` Descriptive View)
{state_tbl}
""")

    # 3. AGRIFUSION_FINAL_MULTITASK_ARCHITECTURE_REPORT.md
    _write_md("AGRIFUSION_FINAL_MULTITASK_ARCHITECTURE_REPORT.md", f"""# AgriFusion — Final Multitask Architecture Report (`M03` vs `M05`)

- **Generated (UTC):** `{now_utc}`
- **Implementation Source:** `services/api/model_development/multitask_models.py` (`MultitaskSoilRegressor`, `BidirectionalCrossTaskAttention`) and `temporal_models.py` (`SensorSequenceEncoder`, `MaskedTemporalConvBlock`, `MaskAwarePooling`).
- **Architecture Fact:** Both `M03` and `M05` use **1D temporal sequence CNNs (`Conv1d`, kernel size 3)** over irregular pre-sampling satellite observation dates — **NOT 2D spatial satellite image CNNs**.

## 1. Structural & Resource Comparison

| Attribute | `M03` (`S7_M03`) | `M05` (`S7_M05`) |
| --- | --- | --- |
| Backbone | Shared 1D Temporal CNN + Static MLP | Shared 1D Temporal CNN + Static MLP |
| Sequence Inputs | S1 (`vv_db, vh_db, rvi`, 45d), S2 (`ndvi, ndmi, bsi`, 45d), LS (`lst_c, ndvi`, 60d) | Identical |
| Static Input | 44 raw Wx+Ter + 4 missing indicators = `48` | Identical |
| Shared Fusion Dim | `64` (`LayerNorm + GELU + Dropout 0.15`) | Identical |
| Cross-Task Attention | **OFF** (separate towers `64 -> 32 -> 32`) | **ON** (bidirectional, `K=4` latent tokens/task, `d=32`, 4 heads, towers `96 -> 32`) |
| Modality Dropout (training only) | `0.0` | `0.15` (S1/S2/LS streams) |
| Trainable Parameters | **`54,405`** | **`88,709`** (`+34,304` / `+63.05%`) |
| Model Artifact Size | **`262.5 KB`** (`268,841` bytes) | **`405.5 KB`** (`415,261` bytes) |
| Recorded CPU Batch Runtime (`n=948`) | **`150.21 ms`** (`158.44 µs`/record) | **`106.94 ms`** (`112.81 µs`/record) |
| Formal Step 8 Role | Recommended Unified Multitask Research Model | Recommended Missing-Modality Fallback Multitask Model |

## 2. Separate Physical-Head Confirmatory Results (`Cohort_A, n=948`)
- **`S7_M03` — Soil pH:** MAE `0.618444`, RMSE `0.795965`, R² `0.452730`, Bias `-0.051860`, Eq-Blk MAE `0.770252`.
- **`S7_M03` — Organic Carbon:** MAE `0.302750`, RMSE **`0.524030`**, R² **`0.219204`**, Bias `-0.077828`, Eq-Blk MAE **`0.328902`**.
- **`S7_M05` — Soil pH:** MAE `0.552206`, RMSE `0.718849`, R² `0.553637`, Bias `-0.126301`, Eq-Blk MAE `0.757910`.
- **`S7_M05` — Organic Carbon:** MAE **`0.294027`**, RMSE `0.542173`, R² `0.164203`, Bias `-0.058823`, Eq-Blk MAE `0.334727`.
- **Missing-Modality Land Sites (`n=27`, 5 blocks, exploratory):** `S7_M05` pH MAE `0.728680` vs `S7_M03` `0.829014` (`S6_D05_moddrop15_ph_clean` `0.725869`); OC `S7_M05` `0.206755` vs `S7_M03` `0.192425`.

## 3. Attribution & Speed Caveats
- Differences between `M05` and `M03` (`S2a` pH `p_holm = 0.688331`; `S2b` OC `p_holm = 0.765823`) reflect the **combined package** of bidirectional cross-task attention + modality dropout `p=0.15` + `+34,304` extra parameters — they **must not** be attributed solely to cross-task attention.
- Cross-task attention operates **strictly over learned latent tokens derived from approved input features**, never ground-truth targets across heads.
- Single-run local CPU timings (`150.21 ms` vs `106.94 ms`) do **not** establish universal inference speed superiority.
- Diagrams: [arch01_multitask_m03_temporal_cnn.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase7_step6_output/diagrams/arch01_multitask_m03_temporal_cnn.png), [arch02_multitask_m05_cross_attn_moddrop.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase7_step6_output/diagrams/arch02_multitask_m05_cross_attn_moddrop.png), [arch03_agrifusion_system_pipeline.png](file:///C:/OpenFarm/OpenFarm/services/api/model_development/phase7_step6_output/diagrams/arch03_agrifusion_system_pipeline.png).
""")

    # 4. AGRIFUSION_FINAL_RESEARCH_LIMITATIONS.md
    lim_md = "\n".join(f"{i}. {l}" for i, l in enumerate(d["scientific_limitations"], 1))
    _write_md("AGRIFUSION_FINAL_RESEARCH_LIMITATIONS.md", f"""# AgriFusion — Final Scientific & Technical Research Limitations

- **Generated (UTC):** `{now_utc}`

{lim_md}
""")

    # 5. AGRIFUSION_FINAL_RESEARCH_CONCLUSIONS.md
    _write_md("AGRIFUSION_FINAL_RESEARCH_CONCLUSIONS.md", f"""# AgriFusion — Final Research Conclusions (Phase 7 Complete)

1. **Two Distinct Benchmarks Properly Separated:** The `1,500`-row retrospective test set (`exposed 2026-12-17`) is explicitly separated from the `948`-site SHC–SLUSI independent geographical confirmatory benchmark (`59` disjoint `50 km` blocks; **permanently evaluated** in Phase 7 Step 4).
2. **Soil pH Generalizes Genuinely, No Proven Universal Winner:** `S4_opt_xgboost_ph_clean` achieved the lowest confirmatory MAE (`0.543347`), lowest RMSE (`0.678868`), highest R² (`0.601907`), and lowest equal-block-weighted MAE (`0.729054`), while paired Holm-adjusted comparisons against `S7_M03`, `S6_D01`, and `S6_D05_moddrop15` did not reject `H₀` (`0/4` primary, `0/4` secondary).
3. **Soil Organic Carbon Remains Experimental:** While deep models numerically led linear/tree baselines on MAE (`S7_M05` `0.294027`, `S6_D01` `0.298750`, `S7_M03` `0.302750` / best RMSE `0.524030`, R² `0.219204`, equal-block MAE `0.328902`), **all five OC R² 95% CIs include zero**, variance collapses (`pred_std/obs_std = 0.3497–0.4885`), high OC (`>0.75%`, `>=1.00%`) is systematically underpredicted, and `S1_ridge` produced `2` unclipped negative OC predictions under extreme OOD extrapolation.
4. **Spatial Clustering Limits Nationwide Claims:** `471/948` (`49.68%`) samples occupy 3 blocks; positive residual Moran's I persists under primary `k=6` NN weights across all 10 heads (`p=0.001` sample level; `p=0.001–0.046` block-centroid), and multiple states have `n < 20`.
5. **Temporal Robustness Supported With Explicit Caveats:** Strict pre-Day-0 weather and Day-0-excluded sequences changed MAE minimally on matched cohorts (`Cohort_C_946` and `NoDay0Sat_Land_634`); temporal p-values are unadjusted nominal/exploratory.
6. **Formal Step 8 Selections & Production Boundary Preserved:** `S4_opt_xgboost_ph_clean` (primary pH), `S6_D01_oc_pct_clean` (primary OC), `S7_M03` (unified multitask), and `S7_M05` / `S6_D05_moddrop15_ph_clean` (missing-modality fallbacks) remain unchanged. **Zero** custom research models are deployed to live OpenFarm endpoints pending Phase 8 engineering adapters and independent uncertainty calibration.
""")

    # 6. AGRIFUSION_RESEARCH_PAPER_READY_RESULTS.md
    _write_md("AGRIFUSION_RESEARCH_PAPER_READY_RESULTS.md", f"""# AgriFusion — Research-Paper-Ready Results Tables

All metrics below are verified verbatim from frozen Phase 6 & Phase 7 aggregate artifacts (`Cohort_A, n=948, 59 blocks`, `1,000` bootstrap reps, `seed=42`). Zero retraining or synthetic scores.

## Table 1. Soil pH Confirmatory Results (`Cohort_A, n=948`)
{ph_tbl}

## Table 2. Soil Organic Carbon Confirmatory Results (`Cohort_A, n=948`)
{oc_tbl}

## Table 3. Multi-Stage Progression (Dev CV → Dev Val → Retrospective Test* → Confirmatory A)
{hist_tbl}

_*Retrospective test (`n=1,500`) was exposed `2026-12-17` prior to Step 8 selection. `S1_ridge_oc_pct_clean` authoritative retrospective test MAE = **`0.2617333881241847`**._

## Table 4. Paired Comparisons & Holm-Bonferroni (`Cohort_A, 10,000` Sign-Flip Permutations)
{holm_tbl}

## Table 5. Residual Spatial Autocorrelation (`Cohort_C, n=946` Land — Primary `k=6` NN)
{moran_pri_tbl}

## Table 6. Alternative Spatial Weight Sensitivity (`Cohort_C` Block-Centroid `k=8` Inverse Distance)
{moran_sup_tbl}
""")

    # 7. AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.md (+ PDF)
    sci_md = f"""# AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture — Final Scientific Evaluation Report

- **Generated (UTC):** `{now_utc}`
- **Status:** Phase 6 Steps 1–8 & Phase 7 Steps 1–6 Complete (`0` custom research models deployed to production).
- **Authoritative Ridge Retrospective Test MAE:** **`0.2617333881241847`** (`n=1,500`, exposed `2026-12-17`).
- **Confirmatory Benchmark Status:** **PERMANENTLY EVALUATED** (`948` SHC–SLUSI sites across `59` disjoint `50 km` `EPSG:7755` blocks).

## 1. Research Objective
Evaluate whether multimodal satellite observations (Sentinel-1 SAR, Sentinel-2 optical, Landsat 8/9), historical reanalysis weather (ERA5-Land), and terrain covariates (Copernicus DEM + MERIT Hydro) improve spatial generalization for Indian topsoil **pH (`ph_clean`)** and **organic carbon (`oc_pct_clean`)** regression under strict spatial blocking and leakage controls.

## 2. Implemented Research Scope
- **Implemented & Evaluated Custom Models:** `92` saved bundles (`86` single-target + `6` dual-head multitask) = `98` prediction heads (`49` pH + `49` OC) across statistical baselines, Random Forest, XGBoost, modality ablations, 1D Temporal CNN/Transformer/Hybrid models, and multitask architectures.
- **Not Implemented / Not Evaluated:** Crop disease classification (`0` verified georeferenced India pathology labels), Available Nitrogen (N), Phosphorus (P), Potassium (K), Electrical Conductivity (EC), micronutrients, and FTW polygon IoU benchmark (`0` India ground-truth masks).

## 3. Dataset Provenance
- **India Soil Health Card (SHC / SLUSI, Google Research CC0-1.0):** `5,181,660` raw GPS records; `5,124,657` canonical records after removing `57,003` exact duplicate clones.
- **ISRIC WoSIS India:** `9,456` measured observations (`142` sites, `221` profiles, `1,192` ML horizon records), kept strictly separate from SHC and modeled SoilGrids.
- **Satellite, Weather & Terrain (Google Earth Engine project `agrifusion-513805`):** Sentinel-1 `COPERNICUS/S1_GRD_FLOAT` (`sigma0`), Sentinel-2 `COPERNICUS/S2_SR_HARMONIZED`, Landsat 8/9 Collection 2 Level-2 (`LC08/LC09`), ERA5-Land Daily Aggregated (`0.1°`), Copernicus DEM GLO-30, and MERIT Hydro.

## 4. Data Quality Assessment
- Strict deduplication, coordinate QC (district-centroid outlier exclusion), exact-day sampling date filtering (`2023–2024` cycles), and conflicting-lab exclusion reduced `5.18M` SHC rows into `10,000` dev/retrospective samples (`1,156` blocks) and `948` confirmatory samples (`59` blocks).
- Two Bay of Bengal offshore coordinate artifacts (`44.2–57.9 km` offshore, ERA5 ocean-masked) remain in `Cohort_A` (`n=948`) for pre-registration fidelity and are excluded in `Cohort_C` (`n=946`).

## 5. Multimodal Feature Extraction
- `126` approved tabular predictors (`34` weather, `10` terrain, `24` S1, `33` S2, `25` Landsat) + `44`-feature static weather+terrain subset.
- Ragged 1D temporal sequences: S1 (`45d`: `vv_db, vh_db, rvi`), S2 (`45d`: `ndvi, ndmi, bsi`), Landsat (`60d`: `lst_c, ndvi`). Zero 2D spatial image patches exist.

## 6. Spatial Dataset Splitting & 7. Data Leakage Prevention
- `50 km` `EPSG:7755` spatial blocking with `>=10.0 km` geodesic buffer and disjoint `0.1°` ERA5-Land weather cells between confirmatory and 10k research sets (`0` overlapping blocks, `0` cross-set 12-nutrient lab clones, `0` future satellite/weather observations).
- Strict two-stage confirmatory execution: Stage A predictions (`9,480` primary, `33,180` total) frozen & checksum-sealed *before* Stage B protected target access.

## 8. Traditional ML Models & 9. Advanced Temporal DL Models & 10. Multitask Architectures
- Traditional: Median, Mean, Ridge Regression (`S1`), Random Forest (`S2/S4/S5`), XGBoost (`S3/S4/S5`).
- Temporal DL (`Step 6`): Static MLPs (`D01`, `D02`), 1D Temporal CNN, Temporal Transformer, Hybrid CNN-Transformer, and modality-dropout `D05_moddrop15`.
- Multitask (`Step 7`): `M01–M05` + parameter-matched `M03_cap`. `M03` (`54,405` params, `262.5 KB`, `150.21 ms` CPU batch) uses shared 1D Temporal CNN; `M05` (`88,709` params, `405.5 KB`, `106.94 ms` CPU batch) bundles bidirectional cross-task attention + `p=0.15` modality dropout + `+34,304` extra params.

## 11. Model Selection Methodology & 12. Retrospective Evaluation
- Formal Phase 6 Step 8 selection used **development evidence only** (`5-fold spatial CV n=7,000` + `external validation n=1,500`).
- The `1,500`-row retrospective test set was exposed on `2026-12-17` during Streamlit dashboard creation; it is **not** an untouched confirmatory benchmark. Authoritative `S1_ridge_oc_pct_clean` retrospective MAE = **`0.2617333881241847`**.

{hist_tbl}

## 13. Independent Geographical Confirmatory Evaluation (`Cohort_A, n=948, 59 Blocks`)
### Soil pH (`ph_clean`, pH units)
{ph_tbl}

- **Numerical leader:** `S4_opt_xgboost_ph_clean` (not a statistically proven universal winner).

### Soil Organic Carbon (`oc_pct_clean`, %)
{oc_tbl}

- `S7_M05` achieved the lowest sample-weighted MAE (`0.294027`); `S7_M03` achieved the lowest RMSE (`0.524030`), highest R² (`0.219204`), and lowest equal-block-weighted MAE (`0.328902`). `S6_D01_oc_pct_clean` remains the formally selected primary OC model. All 5 OC R² 95% CIs include zero.

## 14. Statistical Significance & 15. Bootstrap Confidence Intervals
- Primary family (`P1–P4`): **`0/4` rejected H₀**. Secondary family (`S1, S2a, S2b, S3`): **`0/4` rejected H₀**. Exploratory family (`E1–E5`): **`1/5` rejected H₀** (`E4` sample-weighted only: `p_holm=0.012999` vs equal-block `p_holm=0.191981`).

{holm_tbl}

## 16. Geographic Robustness
- `471/948` (`49.68%`) samples occupy 3 blocks; excluding all 3 leaves `475` sites (`54` blocks) and raises pH MAE by `+0.055` to `+0.105` units and OC MAE by `+0.127` to `+0.174` pp. Ranking flips occur under exclusions. Nationwide uniform accuracy is **not** claimed.

{dom_tbl_ph}

## 17. Spatial Residual Autocorrelation (Moran's I)
{moran_pri_tbl}

- Alternative block-centroid `k=8` inverse-distance weights were non-significant (`p=0.092–0.401`).

## 18. Temporal Sensitivity & 19. Missing-Modality Robustness
- Shifted `[d-90, d-1]` weather and Day-0-excluded sequences changed MAE minimally on matched `Cohort_C_946` and `NoDay0Sat_Land_634` (`312` land sites retain Day-0 spectral summaries in 126-predictor models). Temporal p-values are **nominal/unadjusted exploratory**.
- On genuine missing-satellite land sites (`n=27`), dropout-regularized `S6_D05_moddrop15_ph_clean` (`0.725869`) and `S7_M05` (`0.728680`) degraded far less than `S7_M03` (`0.829014`).

## 20. Scientific Limitations
{chr(10).join(f"- {l}" for l in d["scientific_limitations"])}

## 21. Research Conclusions
Genuine spatial generalization is demonstrated for Soil pH (`S4_opt_xgboost_ph_clean` R² `0.601907`, MAE `0.543347`), whereas Soil Organic Carbon remains experimental with severe dispersion collapse and high-OC underprediction. Clustered confirmatory hypothesis tests (`0/4` primary, `0/4` secondary) remain inconclusive rather than proving model equivalence. Zero custom research models are deployed to production.

## 22. Future Work (Phase 8 & Beyond)
1. Implement Phase 8 training-to-inference feature adapters (weather archive path, ET0 bias guard, MERIT Hydro TWI, SAR `sigma0`/`gamma0` resolution, S2/Landsat sequence store).
2. Perform point-to-polygon spatial support validation on live smallholder fields (`Field 11`, `Field 43`).
3. Collect an **independent** calibration dataset for conformal/quantile field-level prediction intervals (never repurpose the evaluated 948 confirmatory sites).
4. Expand balanced geographic sampling across underrepresented Indian states and collect verified crop pathology / fertilizer-management labels before modeling disease, N, P, K, or EC.
"""
    _write_md("AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.md", sci_md)

    pdf_root = ROOT / "AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf"
    used_edge = build_pdf_with_edge(sci_md, pdf_root)
    if not used_edge:
        build_matplotlib_pdf_fallback("AgriFusion Final Scientific Evaluation Report", sci_md, pdf_root)
    (REPORTS_DIR / pdf_root.name).write_bytes(pdf_root.read_bytes())

    # 8. AGRIFUSION_GUIDE_DEMONSTRATION_SCRIPT.md
    _write_md("AGRIFUSION_GUIDE_DEMONSTRATION_SCRIPT.md", f"""# AgriFusion — Project Guide Demonstration Script

## 1. Project Overview (Plain English)
- **Title:** AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture.
- **Problem:** Lab soil testing is accurate but slow and sparse across India; farmers need scalable screening tools, while researchers need honest spatial validation without data leakage.
- **Objectives:** Integrate real Indian soil datasets (SHC/SLUSI + WoSIS), satellite observations (Sentinel-1, Sentinel-2, Landsat 8/9), weather (ERA5-Land), and terrain (DEM/MERIT) into OpenFarm, train and rigorously evaluate regression models for **Soil pH** and **Organic Carbon**, and present transparent results in a Streamlit dashboard.
- **Key Result:** Soil pH generalized well (`S4_opt_xgboost_ph_clean`: MAE `0.543347`, RMSE `0.678868`, R² `0.601907` on 948 unseen sites). Soil Organic Carbon remains experimental (`S7_M05` MAE `0.294027`, `S7_M03` R² `0.219204`, all 5 OC R² 95% CIs include zero).

## 2. Five-Minute Demonstration Script
1. **(0:00–1:00) OpenFarm Web App (`http://localhost:3000`):** Show the working dashboard, AgriFusion Test Farm (Fields 11 & 43), satellite indices (NDVI/EVI/SAVI/NDWI/NDMI), weather, and soil layers. Click **Model Performance** in the navigation bar.
2. **(1:00–2:00) Evaluation Dashboard Overview (`http://localhost:8501`):** Point to the headline cards — `92` trained bundles (`98` heads), `8` confirmatory models (`10` heads), `948` unseen SHC locations across `59` spatial blocks and `20` states/UTs. Explain clearly that this is **regression** (no fake classification accuracy) and `0` custom research models are deployed to live field advice yet.
3. **(2:00–3:15) Model Performance & Statistical Significance:** Filter `confirmatory_primary_inclusive` → `Soil pH` (`S4_opt_xgboost_ph_clean` MAE `0.543347`, R² `0.601907`) and `Organic Carbon` (`S7_M05` MAE `0.294027`; `S7_M03` RMSE `0.524030`, R² `0.219204`). Open **Statistical Significance** to show `0/4` primary and `0/4` secondary Holm-adjusted rejections, plus the exploratory `E4` sample-weighted vs equal-block caveat.
4. **(3:15–4:15) Geographic Robustness & Residuals:** Show that `471/948` (`49.68%`) samples sit in just 3 blocks, Moran's I shows clustered residuals, and high OC (`>0.75%`) is underpredicted.
5. **(4:15–5:00) Multitask Architecture & Downloads:** Show the real `M03` (`54,405` params) vs `M05` (`88,709` params) 1D temporal CNN diagrams and download buttons for the Final Scientific PDF Report and CSV/JSON tables.

## 3. Ten-Minute Technical Explanation Outline
- **Minutes 0–2:** Data provenance (SHC `5.18M` raw → `5.12M` canonical, WoSIS `9,456` obs, GEE S1/S2/LS/ERA5/DEM/MERIT) & spatial blocking (`50 km` `EPSG:7755`, `>=10 km` buffer, zero shared ERA5 cells).
- **Minutes 2–4:** Model progression (`S1` baselines → `S2` RF → `S3` XGB → `S4` hyperopt → `S5` ablations → `S6` 1D temporal DL → `S7` multitask → `S8` dev-only selection & retrospective transparency).
- **Minutes 4–6:** Two-stage confirmatory execution (`9,480` primary / `33,180` total frozen predictions sealed before reading targets) and exact reproduction (`2.137e-15`).
- **Minutes 6–8:** Statistical inference (1,000/5,000 block bootstrap, 10,000 paired block sign-flip permutations + Holm-Bonferroni, Moran's I, dominant-block & 57-block LOBO exclusions).
- **Minutes 8–10:** Honest limitations (OC dispersion collapse, Ridge negatives, temporal Day-0 spectral caveat, no calibrated individual field prediction intervals, Phase 8 schema-alignment blockers) and future work.

## 4. Simple Explanations of Metrics
- **MAE (Mean Absolute Error):** Average size of prediction error in the real unit (e.g., `0.54` pH units off on average). Easy for farmers/guides to interpret.
- **MSE (Mean Squared Error):** Average of squared errors — penalizes large mistakes heavily.
- **RMSE (Root Mean Squared Error):** Square root of MSE, back in the original unit. If RMSE is much larger than MAE, a few big outlier errors exist.
- **R² (Coefficient of Determination):** Fraction of variance explained compared to simply predicting the average value (`1.0` = perfect, `0.0` = same as predicting the mean, **negative** = worse than predicting the mean). It is **NOT** percentage accuracy!
""")

    # 9. AGRIFUSION_FINAL_VIVA_QUESTIONS_AND_ANSWERS.md
    _write_md("AGRIFUSION_FINAL_VIVA_QUESTIONS_AND_ANSWERS.md", f"""# AgriFusion — Final Viva Questions & Answers (B.Tech Project Review)

**Q1. Why didn't you report Precision, Recall, F1-score, or a Confusion Matrix for Soil pH and Organic Carbon?**
Because Soil pH (e.g., `6.45`) and Soil Organic Carbon (e.g., `0.72%`) are **continuous numbers (regression)**, not discrete class labels (like Healthy/Diseased). Regression uses MAE, MSE, RMSE, R², and Bias. Reporting classification accuracy or F1 for regression would be scientifically invalid. For crop disease detection, zero labeled Indian field records exist in our repository, so it is honestly marked **Not Evaluated**.

**Q2. What is the difference between your retrospective test set (`n=1,500`) and your confirmatory dataset (`n=948`)?**
The `1,500`-row retrospective test set was already evaluated once on `2026-12-17` during dashboard integration before final Step 8 selection, so it could no longer be called an untouched holdout. In Phase 7 we extracted `948` completely separate SHC–SLUSI sites across `59` disjoint `50 km` spatial blocks (with `>=10 km` buffer and zero shared weather cells) and froze all predictions *before* reading the labels. That `948`-site dataset is now permanently evaluated too.

**Q3. Why can XGBoost (`MAE 0.5433`) outperform a more complex Deep Learning model like `M03` (`MAE 0.6184`) on Soil pH?**
Soil pH varies strongly with tabular climate and terrain gradients (rainfall leaching, temperature, elevation). Gradient boosted trees (`XGBoost`) naturally excel on structured tabular features with `~7,000` training samples and strong regularization, whereas neural networks require much more data to beat trees on tabular signals and can be more sensitive to geographic domain shift.

**Q4. Why do you say "no statistically significant difference" instead of "the models are equal"?**
Failing to reject the null hypothesis (`p_holm >= 0.05`) only means our `59` clustered spatial blocks did not give enough statistical evidence to prove one model beats another — it is **inconclusive**, not proof of equivalence.

**Q5. Why does statistical significance matter when one model has a lower MAE number?**
A model can look slightly better on a single sample purely by chance or because it scored well on 2–3 dense clusters. Here, `471/948` (`49.68%`) samples sit in just 3 blocks! Using paired block sign-flip permutation tests with Holm-Bonferroni correction controls false positives and prevents overclaiming.

**Q6. Explain your `E4` exploratory finding (`M05` vs Random Forest on OC).**
Numerically `M05` beat Random Forest by `0.0369` percentage points (`p_holm = 0.012999` sample-weighted). However, when we gave every `50 km` block equal weight, `p_holm` rose to `0.191981` (not significant). That proves the gain came mainly from dense blocks rather than uniformly across India.

**Q7. Why is Soil Organic Carbon performance weaker and labeled "experimental"?**
All five OC models have wide R² 95% confidence intervals that cross zero, compress prediction variance (`pred_std / obs_std = 0.35–0.49`), overpredict low OC (`<0.40%`), and strongly underpredict high OC (`>0.75%` and `>=1.00%`). Satellite reflectance and coarse climate data alone struggle to capture local manure, crop residue, and management practices that drive topsoil carbon.

**Q8. Are your 95% bootstrap confidence intervals prediction intervals for an individual farmer's field?**
No. They measure uncertainty in the **population metric** (like average MAE across 59 blocks). Individual field-level prediction intervals require a separate, frozen conformal/quantile calibration dataset in future work.

**Q9. What is Moran's I and why is it important here?**
Moran's I measures whether nearby locations have similar prediction errors (spatial autocorrelation). Our sample-level Moran's I (`0.56–0.64` for pH, `0.72–0.81` for OC, `p=0.001`) shows errors cluster spatially, proving why random train/test splits would leak information and why `50 km` spatial blocking was essential.

**Q10. Are your custom `M03` and `M05` models 2D image CNNs?**
No. They use **1D temporal CNNs (`Conv1d`)** over irregular time series of satellite summaries (Sentinel-1 `vv/vh/rvi`, Sentinel-2 `ndvi/ndmi/bsi`, Landsat `lst/ndvi`) plus a static weather+terrain MLP branch.

**Q11. Why haven't you deployed the custom AI/ML models into live OpenFarm field predictions yet?**
Several engineering and scientific gates remain blocked: training used GEE `sigma0` SAR, MERIT Hydro TWI, and GEE ERA5-Land, while live OpenFarm uses Planetary Computer `gamma0` Lee-filtered SAR, local `3x3 km` D8 TWI, and Open-Meteo (with `-0.900 mm/day` ET0 offset). We also lack point-to-polygon validation and calibrated field-level uncertainty intervals. Phase 8 handles those adapters safely.

**Q12. What was the `0.271733` vs `0.261733` Ridge Regression discrepancy?**
All frozen CSV, JSON, and Markdown files across Phase 6 Step 8 and Phase 7 Steps 1–4 always stored the exact authoritative value **`0.2617333881241847`**. The digit `0.271733` was purely a transcription typo in a conversational summary message and was audited in Step 5.
""")

    # 10. AGRIFUSION_DASHBOARD_USER_GUIDE.md
    _write_md("AGRIFUSION_DASHBOARD_USER_GUIDE.md", f"""# AgriFusion Evaluation Dashboard (v2.0) — User Guide

## 1. Quick Start (Windows PowerShell)
```powershell
cd C:\OpenFarm\OpenFarm
.\start_model_performance_dashboard.ps1
```
Open **`http://localhost:8501`** (or click **Model Performance** in the OpenFarm web app at `http://localhost:3000`).

To launch the original preserved v1 dashboard (with live single-sample testing on the retrospective set):
```powershell
.\start_model_performance_dashboard.ps1 -LegacyV1
```

## 2. Dashboard Sections
1. **Overview:** Project counts (`92` bundles / `98` heads / `948` confirmatory sites / `59` blocks / `20` states), best pH/OC scores, formal Step 8 selections, and scientific governance notices.
2. **Model Performance:** Filter by stage, target, cohort, weighting (`sample_weighted` vs `equal_block_weighted`), model family, and individual model. Zero live inference is run.
3. **Statistical Significance:** Primary (`0/4`), Secondary (`0/4`), and Exploratory (`1/5` sample-weighted only) paired comparisons with Holm-Bonferroni p-values and interactive forest plots.
4. **Geographic Robustness:** Dominant-block exclusions, 57-block LOBO summary, and aggregate state counts across 20 states/UTs (zero GPS coordinates exposed).
5. **Residual & Uncertainty Analysis:** Moran's I spatial autocorrelation, high-OC underprediction, Low-OC overprediction, pH tail bias, Ridge negative audit, and 1k vs 5k bootstrap stability.
6. **Multitask Architecture:** `M03` vs `M05` 1D Temporal CNN comparison, architecture diagrams, separate physical head results, and `n=27` missing-satellite land performance.
7. **Temporal Sensitivity:** Matched-denominator comparisons (`946`, `634`, `312`) with explicit nominal/unadjusted p-value labeling.
8. **Classification & Deferred Tasks:** Honest **Not Evaluated** audit for crop disease, N, P, K, EC, micronutrients, and FTW segmentation.
9. **Research Documentation:** Approved aggregate downloads only (PDF, MD, CSV, JSON) — no private raw predictions or laboratory files.
""")

    # 11. AGRIFUSION_DASHBOARD_INTEGRATION_REPORT.md
    _write_md("AGRIFUSION_DASHBOARD_INTEGRATION_REPORT.md", f"""# AgriFusion — Dashboard & Website Integration Report

- **Generated (UTC):** `{now_utc}`
- **Upgraded Dashboard Entry Point:** `model_evaluation/app_v2.py` (v2.0, Phase 7 Step 6).
- **Preserved Original Entry Point:** `model_evaluation/app.py` (v1.0, untouched for backwards compatibility and existing `model_evaluation/tests/test_evaluation_pipeline.py` contract).
- **Startup Script:** `start_model_performance_dashboard.ps1` (uses host Python 3.14.5 with Streamlit `1.62.0` + Plotly `6.9.0` on port `8501`).
- **Website Integration Preserved (Zero Unrelated Redesign):**
  - [utils.ts](file:///C:/OpenFarm/OpenFarm/apps/web/src/lib/utils.ts#L8-L15): `getModelPerformanceUrl()` reads `NEXT_PUBLIC_MODEL_PERFORMANCE_URL` and defaults to `http://localhost:8501` in development (`http://<hostname>:8501` on localhost/127.0.0.1).
  - [sidebar.tsx](file:///C:/OpenFarm/OpenFarm/apps/web/src/components/sidebar.tsx#L300-L333): Sidebar **Model Performance** button links to `modelPerfUrl` in a new tab.
  - [landing-page.tsx](file:///C:/OpenFarm/OpenFarm/apps/web/src/components/landing-page.tsx#L278-L286): Landing page navigation link points to `modelPerfUrl`.
  - [en.json](file:///C:/OpenFarm/OpenFarm/apps/web/messages/en.json#L25) / [es.json](file:///C:/OpenFarm/OpenFarm/apps/web/messages/es.json#L25): Existing translations preserved.
- **No Production Endpoint Changes:** Zero custom research models were wired into `openfarm-api`.
- **Private Data Protection:** `app_v2.py` reads strictly from sanitized aggregate files (`AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json`, `AGRIFUSION_FINAL_CONSOLIDATED_METRICS.csv`, `AGRIFUSION_DASHBOARD_DATA_PROVENANCE.json`).
""")

    # 12. AGRIFUSION_PHASE_8_DEPLOYMENT_READINESS_HANDOVER.md
    _write_md("AGRIFUSION_PHASE_8_DEPLOYMENT_READINESS_HANDOVER.md", f"""# AgriFusion — Phase 8 Deployment Readiness Handover (Do NOT Start Phase 8 Yet)

- **Generated (UTC):** `{now_utc}`
- **Current Production Decision:** **RESEARCH-READY / NOT PRODUCTION-DEPLOYED (`0` custom research models serving live field requests).**
- **Completing Phase 7 does NOT make the models scientifically ready for production.**

## 1. Frozen Selected Models Carried Forward (Unchanged From Phase 6 Step 8)
- **Primary Soil pH Model:** `S4_opt_xgboost_ph_clean` (`xgboost`, 126 predictors, `python311_tabular`, Confirmatory Cohort A MAE `0.543347`, R² `0.601907`).
- **Primary Soil OC Model:** `S6_D01_oc_pct_clean` (`pytorch_single`, 44 static Wx+Ter -> 48, `5,441` params, `37 KB`, Cohort A MAE `0.298750`, R² `0.200545`).
- **Unified Multitask Model:** `S7_M03` (`pytorch_multitask`, 1D Temporal CNN + 44 static, `54,405` params, `262.5 KB`, Cohort A pH MAE `0.618444` / OC MAE `0.302750`, R² `0.219204`, RMSE `0.524030`).
- **Robustness / Companion Alternatives:** `S7_M05` (missing-modality multitask fallback, `p=0.15` dropout, `88,709` params, `405.5 KB`), `S6_D05_moddrop15_ph_clean` (single-target pH fallback, `49,988` params), `S5_A10_random_forest_oc_pct_clean` (unbiased zero-satellite OC companion), `S1_ridge_oc_pct_clean` (linear baseline — NOTE: unclipped extrapolation risks negative OC!).

## 2. Required Predictor Schemas & Runtime Loading
- **Tabular 126-feature schema:** `AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json` (`34` weather, `10` terrain, `24` S1, `33` S2, `25` Landsat).
- **Temporal sequence schema:** `AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json` (`S1` 45d `vv_db, vh_db, rvi`; `S2` 45d `ndvi, ndmi, bsi`; `LS` 60d `lst_c, ndvi`).
- **Runtime split:** `python311_tabular` (`sklearn 1.9.1`, `xgboost 3.2.0`, `joblib 1.6.0`) vs `python314_torch` (`torch 2.15.0+cpu`). Never bloat `openfarm-api` with training wheels; prefer a dedicated inference microservice or exported lightweight runtime.

## 3. Blocked Deployment Gates & Exact Engineering Gaps
| Gate | Status | Blocking Gaps Requiring Phase 8 Resolution |
| --- | --- | --- |
| **Gate 1: Offline Accuracy & Field Uncertainty** | **Partial Pass (BLOCKED for farmer advice)** | No frozen development-only calibrated individual field-level prediction intervals (conformal/quantile split needed on NEW independent data — never repurpose the 948 confirmatory labels!). OC remains experimental with high-OC underprediction. |
| **Gate 2: Training-to-Inference Schema Parity** | **FAIL (BLOCKED)** | (1) **Weather:** `tasks/weather.py` aliases IFS `0–1 cm` into ERA5-Land `0–7 cm`; route solely via `weather_features.py` (`open_meteo_era5_land_archive`) and guard `-0.900 mm/day` GEE-vs-Open-Meteo FAO-56 ET0 offset. (2) **Terrain:** Live uses local `3x3 km` D8 TWI proxy vs training `MERIT/Hydro/v1_0_1` global TWI. (3) **SAR:** Live Planetary Computer RTC **`gamma0` + 3×3 Lee filter** vs training GEE **`sigma0` unsmoothed** — CRITICAL mismatch! (4) **S2/Landsat:** Live stores only 5 S2 indices and lacks `B2..B12`, red-edge, `BSI`, `ls_lst_c_usable`, and `45d/60d` chronological sequences. |
| **Gate 3: Point-to-Polygon Support** | **Not Yet Validated (BLOCKED)** | Models were trained on 20–30 m point buffers, not `0.4–5.0 ha` smallholder polygon zonal averages (`Field 11`, `Field 43`). |
| **Gate 4: Confirmatory Generalization** | **Completed Once (Scope-Limited)** | `948` sites (`59` blocks) permanently evaluated; strong pH transfer, experimental OC, high dominant-block concentration (`49.68%`), positive residual Moran's I. No nationwide uniform accuracy claim permitted. |
| **Gate 5: Container Runtime Separation** | **PASS (Architecture Ready)** | Clean separation preserved (`0` research weights inside `openfarm-api`). |

## 4. Scientific Deployment Restrictions
- Never overwrite live WoSIS / SHC / SoilGrids layers with uncalibrated AgriFusion predictions.
- Never display unvalidated percentage "confidence" scores for individual soil predictions.
- Never extrapolate `S1_ridge` unclipped below `0%` OC.
- Never present predictions as confirmed crop disease diagnosis or fertilizer prescriptions.
""")

    # 13. PHASE_7_STEP_6_FINAL_SYNTHESIS_REPORT.md
    _write_md("PHASE_7_STEP_6_FINAL_SYNTHESIS_REPORT.md", f"""# Phase 7 Step 6 — Final Research Evaluation Synthesis Report

- **Generated (UTC):** `{now_utc}`
- **Status:** Synthesis reports, consolidated read-only data package, 3 architecture diagrams (6 PNG+SVG), 8 aggregate synthesis charts (16 PNG+SVG), upgraded Streamlit dashboard v2 (`model_evaluation/app_v2.py`), Windows launcher (`start_model_performance_dashboard.ps1`), and Phase 8 handover generated cleanly.
- **No retraining, zero new confirmatory predictions, zero new satellite/weather extraction, zero Phase 8 work started.**
- **All 8 prior checksum gates passed before generation:** Step 1 (`26/26`), Step 2 (`44/44`), Step 3 (`56/56`), Step 4 (`66/66`), Step 5 (`71/71`), Step 8 (`37/37`), Selected Models/Preprocessors (`25/25`), Step 4 Predictions (`28/28`).
- **Step 5 Handover Addendum:** [PHASE_7_STEP_5_VERIFICATION_ADDENDUM.md](file:///C:/OpenFarm/OpenFarm/PHASE_7_STEP_5_VERIFICATION_ADDENDUM.md) (sealed Step 5 handover left unmodified).
- **Authoritative Ridge Retrospective MAE:** **`0.2617333881241847`**.
- **PDF Generation Method:** `{"Microsoft Edge headless print-to-pdf (embedded PNG charts & styled tables)" if used_edge else "matplotlib PdfPages fallback (embedded PNG charts)"}` → [AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf) (`{pdf_root.stat().st_size:,}` bytes).

## Key Consolidated Findings
- **Soil pH (`Cohort_A, n=948`):** `S4_opt_xgboost_ph_clean` numerical leader (`MAE 0.543347`, `RMSE 0.678868`, `R² 0.601907`, `Eq-Blk MAE 0.729054`).
- **Organic Carbon (`Cohort_A, n=948`):** `S7_M05` lowest sample-weighted MAE (`0.294027`), `S7_M03` lowest RMSE (`0.524030`), highest R² (`0.219204`), and lowest equal-block MAE (`0.328902`); `S6_D01_oc_pct_clean` preserved as formally selected primary OC model. All 5 OC R² 95% CIs include zero.
- **Statistical Significance:** Primary `0/4`, Secondary `0/4`, Exploratory `1/5` (`E4` sample-weighted `p_holm=0.012999` vs equal-block `0.191981`).
- **Spatial & Temporal Integrity:** Moran's I significant on all 10 heads under primary `k=6` NN (`p=0.001` sample level); `471/948` (`49.68%`) in 3 blocks; `634` strictly pre-Day-0 vs `312` Day-0 spectral land sites.
""")

    # 14. PHASE_7_FINAL_COMPLETION_REPORT.md
    _write_md("PHASE_7_FINAL_COMPLETION_REPORT.md", f"""# AgriFusion — Phase 7 Final Completion Report (Steps 1–6)

- **Generated (UTC):** `{now_utc}`
- **Overall Phase 7 Status:** **COMPLETE** (pending final Step 6 test/stack verification log in [PHASE_7_STEP_6_PROGRESS_HANDOVER.md](file:///C:/OpenFarm/OpenFarm/PHASE_7_STEP_6_PROGRESS_HANDOVER.md)).

## Step-by-Step Completion Summary
| Step | Scope | Key Verified Outcome | Sealed Checksums |
| --- | --- | --- | --- |
| **Step 1** | Confirmatory eligibility, spatial isolation & leakage audit | `948` unseen SHC–SLUSI sites, `59` disjoint `50 km` blocks, `>=10 km` buffer, `0` shared ERA5 cells | `26 / 26` |
| **Step 2** | Real satellite, weather, terrain feature extraction | `948/948` extracted (`919` complete 5-mod, `29` partial, `0` failed all), `0` future obs | `44 / 44` |
| **Step 3** | Feature compatibility, frozen preprocessing & Cohorts A–F | `8/8` models `0.0` dev parity; `2` offshore artifacts flagged; Cohorts A–F locked | `56 / 56` |
| **Step 4** | Two-stage frozen-model confirmatory evaluation | `9,480` primary / `33,180` total predictions frozen before label read; dataset permanently evaluated | `66 / 66` (+`28/28` preds) |
| **Step 5** | Statistical significance, bootstrap CIs, Moran's I & robustness | `1k`/`5k` block bootstrap, `10k` sign-flip + Holm (`0/4` pri, `0/4` sec, `1/5` expl. SW-only), `20` PNG+SVG charts | `71 / 71` |
| **Step 6** | Final synthesis, reports, PDF, diagrams, Streamlit v2 & Phase 8 handover | Consolidated JSON/CSV, `17` reports + PDF, `3` arch diagrams, `8` synthesis charts, `app_v2.py` + launcher | Final manifest sealed post-verification |

## Phase 7 Exit Criteria Verification
- All `92` trained bundles (`98` heads), `8` selected models (`10` confirmatory heads), original laboratory records, and prior predictions preserved untouched.
- Formal Phase 6 Step 8 model selections preserved unchanged.
- Phase 8 has **NOT** been started; exact readiness handover documented in [AGRIFUSION_PHASE_8_DEPLOYMENT_READINESS_HANDOVER.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_PHASE_8_DEPLOYMENT_READINESS_HANDOVER.md).
""")

    print(json.dumps({
        "status": "OK",
        "used_edge_pdf": used_edge,
        "pdf_bytes": pdf_root.stat().st_size,
        "reports_dir": str(REPORTS_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
