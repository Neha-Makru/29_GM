"""
GM Percentage Prediction Pipeline
──────────────────────────────────
Trains an XGBoost model on historical dealer data, saves artifacts,
and writes a 4-sheet Excel report.

Artifact outputs (artifacts/):
  xgb_model.pkl    – trained XGBRegressor
  preprocessor.pkl – fitted StandardScaler

Excel outputs:
  Sheet 1 – Full_Predictions
  Sheet 2 – Dealer_Quarter_Summary
  Sheet 3 – Model_Audit
  Sheet 4 – Q3_Predictions
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from openpyxl import load_workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, numbers
)
from openpyxl.utils import get_column_letter

import config

warnings.filterwarnings("ignore", category=UserWarning)

# ── Styling constants ─────────────────────────────────────────────────────────
NAVY   = "1F3864"
WHITE  = "FFFFFF"
GREY   = "D9D9D9"
LIGHT  = "EEF2F7"
GREEN  = "E2EFDA"
RED    = "FFDDC1"
ACCENT = "2E75B6"

def _thin_border():
    s = Side(style="thin", color="BFBFBF")
    return Border(left=s, right=s, top=s, bottom=s)

def _style_header_row(ws, row_idx: int, col_count: int):
    """Navy background, white bold text, centred."""
    for col in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=col)
        cell.font      = Font(bold=True, color=WHITE, name="Calibri", size=10)
        cell.fill      = PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border    = _thin_border()

def _style_data_rows(ws, start_row: int, end_row: int, col_count: int):
    """Alternating row shading + border on all data cells."""
    for r in range(start_row, end_row + 1):
        fill_color = LIGHT if r % 2 == 0 else WHITE
        for c in range(1, col_count + 1):
            cell = ws.cell(row=r, column=c)
            cell.fill      = PatternFill("solid", fgColor=fill_color)
            cell.border    = _thin_border()
            cell.font      = Font(name="Calibri", size=9)
            cell.alignment = Alignment(vertical="center")

def _autofit_columns(ws, min_w: int = 8, max_w: int = 30):
    for col in ws.columns:
        width = max(
            (len(str(cell.value)) for cell in col if cell.value is not None),
            default=min_w,
        )
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(
            max(width + 2, min_w), max_w
        )

def _freeze_header(ws):
    ws.freeze_panes = "A2"

def _format_pct_columns(ws, col_indices, start_row, end_row):
    """Apply percentage number format to specific columns."""
    for c in col_indices:
        for r in range(start_row, end_row + 1):
            ws.cell(row=r, column=c).number_format = "0.00%"

def _format_currency_columns(ws, col_indices, start_row, end_row):
    for c in col_indices:
        for r in range(start_row, end_row + 1):
            ws.cell(row=r, column=c).number_format = '#,##0.00'

def _apply_delta_coloring(ws, col_idx, start_row, end_row):
    """Green if delta > 0, red if < 0."""
    for r in range(start_row, end_row + 1):
        cell = ws.cell(row=r, column=col_idx)
        try:
            val = float(cell.value)
            cell.fill = PatternFill("solid", fgColor=GREEN if val >= 0 else RED)
        except (TypeError, ValueError):
            pass

# ── Metrics helper ────────────────────────────────────────────────────────────
def _metrics(model, X, y):
    preds = model.predict(X)
    return round(r2_score(y, preds), 4), round(mean_absolute_error(y, preds), 4)

# ── Main pipeline ─────────────────────────────────────────────────────────────
def run_production_pipeline():
    execution_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{execution_time}] Pipeline started.")

    # 1. Load ─────────────────────────────────────────────────────────────────
    df = pd.read_excel(config.TRAINING_DATA_PATH, sheet_name="Sheet1")
    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns.")

    # 2. Validate ─────────────────────────────────────────────────────────────
    required_cols = {
        "Year", "Quarter", "Dealer Name", "Dealer ID",
        "Product Line", "Total List Value", "Actual Gross Margin %",
    } | set(config.FEATURES)

    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise KeyError(f"Missing required columns: {', '.join(missing)}")

    # 3. Temporal split ───────────────────────────────────────────────────────
    df_hist = df[df["Year"] < 2026].copy()
    if df_hist.empty:
        raise ValueError("No historical rows (Year < 2026) found for training.")

    X_all  = df_hist[config.FEATURES]
    y_all  = df_hist["Actual Gross Margin %"]          # train on actuals
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=0.20, random_state=42
    )

    # 4. Preprocessing ────────────────────────────────────────────────────────
    scaler       = StandardScaler()
    X_tr_sc      = scaler.fit_transform(X_tr)
    X_te_sc      = scaler.transform(X_te)

    # 5. Train ────────────────────────────────────────────────────────────────
    print("  Training LinearRegression baseline…")
    baseline = LinearRegression().fit(X_tr_sc, y_tr)

    print("  Training XGBRegressor primary model…")
    primary = XGBRegressor(**config.XGB_PARAMS).fit(X_tr_sc, y_tr)

    # 6. Persist artifacts ────────────────────────────────────────────────────
    joblib.dump(primary, config.MODEL_PIPELINE_PATH)
    joblib.dump(scaler,  config.PREPROCESSOR_PATH)
    print(f"  Artifacts saved → {config.ARTIFACTS_DIR}/")

    # 7. Inference on full dataset ────────────────────────────────────────────
    X_full_sc = scaler.transform(df[config.FEATURES])
    df[config.TARGET]                  = primary.predict(X_full_sc).round(4)
    df["Predicted Invoice Price"]      = (
        df["Total List Value"] * (1.0 - df[config.TARGET])
    ).round(2)
    df["Predicted COGS"]               = (
        df["Predicted Invoice Price"] * (1.0 - df[config.TARGET])
    ).round(2)
    df["Delta Margin"]                 = (
        df[config.TARGET] - df["Actual Gross Margin %"]
    ).round(4)

    # 8. Sheet 2 – Dealer-Quarter Summary ─────────────────────────────────────
    dealer_q = df.groupby(
        ["Dealer ID", "Dealer Name", "Quarter", "Year"], as_index=False
    ).agg({
        config.TARGET:              "mean",
        "Predicted Invoice Price":  "sum",
        "Predicted COGS":           "sum",
        "Delta Margin":             "mean",
    })
    dealer_q[config.TARGET]    = dealer_q[config.TARGET].round(4)
    dealer_q["Delta Margin"]   = dealer_q["Delta Margin"].round(4)

    # 9. Sheet 3 – Model Audit ────────────────────────────────────────────────
    meta_df = pd.DataFrame({
        "Section":         ["Metadata", "Metadata"],
        "Metric":          ["Last Trained Time", "Model Version"],
        "Linear_Baseline": [execution_time, "v1.0"],
        "XGBoost_Primary": [execution_time, "v1.0"],
    })

    perf_df = pd.DataFrame({
        "Section": ["Model Performance"] * 4,
        "Metric":  ["R2_Train", "MAE_Train", "R2_Test", "MAE_Test"],
        "Linear_Baseline": [
            *_metrics(baseline, X_tr_sc, y_tr),
            *_metrics(baseline, X_te_sc, y_te),
        ],
        "XGBoost_Primary": [
            *_metrics(primary, X_tr_sc, y_tr),
            *_metrics(primary, X_te_sc, y_te),
        ],
    })

    imp_df = pd.DataFrame({
        "Section":         ["Feature Importance"] * len(config.FEATURES),
        "Metric":          config.FEATURES,
        "XGBoost_Primary": primary.feature_importances_.round(4),
    })

    # Feature impact via XGBoost gain importance (no SHAP version conflicts)
    gain_scores = primary.get_booster().get_score(importance_type="gain")
    gain_vals   = np.array([gain_scores.get(f"f{i}", 0.0) for i in range(len(config.FEATURES))])
    total_gain  = gain_vals.sum() or 1.0
    shap_df = pd.DataFrame({
        "Section":         ["Feature Impact (Gain)"] * len(config.FEATURES),
        "Metric":          config.FEATURES,
        "XGBoost_Primary": (gain_vals / total_gain).round(4),
    })

    audit_df = pd.concat([meta_df, perf_df, imp_df, shap_df], ignore_index=True)

    # 10. Sheet 4 – Q3 2026 Forecast ──────────────────────────────────────────
    latest = (
        df.sort_values(["Year", "Quarter"])
          .groupby("Dealer Name", as_index=False)
          .last()
          .copy()
    )
    latest[["Year", "Quarter"]] = [2026, 3]

    latest_sc      = scaler.transform(latest[config.FEATURES])
    q3_preds       = primary.predict(latest_sc).round(4)

    q3_forecast = latest[
        ["Dealer ID", "Dealer Name", "Product Line", "Year", "Quarter"]
    ].copy()
    q3_forecast[config.TARGET] = q3_preds

    # Driver columns: rank features by normalised gain importance per row
    # (gain weight * feature value deviation from mean — no SHAP needed)
    feat_weights = np.array([gain_scores.get(f"f{i}", 0.0) for i in range(len(config.FEATURES))])
    X_latest_raw = latest[config.FEATURES].values
    X_mean       = df[config.FEATURES].mean().values
    impact_matrix = feat_weights * (X_latest_raw - X_mean)   # shape (n_dealers, n_features)

    for rank in range(1, 6):
        order = np.argsort(np.abs(impact_matrix), axis=1)
        q3_forecast[f"Driver_{rank}"] = [
            config.FEATURES[order[i, -rank]] for i in range(len(latest))
        ]
        q3_forecast[f"Impact_{rank}"] = [
            round(impact_matrix[i, order[i, -rank]], 4)
            for i in range(len(latest))
        ]

    # 11. Write Excel (structure unchanged, formatting improved) ──────────────
    with pd.ExcelWriter(config.OUTPUT_NEW_PATH, engine="openpyxl") as writer:
        df.to_excel(writer,           sheet_name="Full_Predictions",       index=False)
        dealer_q.to_excel(writer,     sheet_name="Dealer_Quarter_Summary", index=False)
        audit_df.to_excel(writer,     sheet_name="Model_Audit",            index=False)
        q3_forecast.to_excel(writer,  sheet_name="Q3_Predictions",         index=False)

    # 12. Post-process formatting ──────────────────────────────────────────────
    wb = load_workbook(config.OUTPUT_NEW_PATH)

    for sheet_name in wb.sheetnames:
        ws         = wb[sheet_name]
        n_cols     = ws.max_column
        n_rows     = ws.max_row

        _style_header_row(ws, 1, n_cols)
        _style_data_rows(ws,  2, n_rows, n_cols)
        _autofit_columns(ws)
        _freeze_header(ws)
        ws.sheet_view.showGridLines = False

        # Per-sheet specific formatting
        headers = [ws.cell(1, c).value for c in range(1, n_cols + 1)]

        def col_of(name):
            try: return headers.index(name) + 1
            except ValueError: return None

        if sheet_name == "Full_Predictions":
            for col_name in [config.TARGET, "Actual Gross Margin %",
                             "Delta Margin", "Avg Discount Rate",
                             "List Price Adherence", "High-Margin Mix Share",
                             "Volume Growth"]:
                c = col_of(col_name)
                if c: _format_pct_columns(ws, [c], 2, n_rows)
            for col_name in ["Total List Value", "Predicted Invoice Price",
                             "Predicted COGS"]:
                c = col_of(col_name)
                if c: _format_currency_columns(ws, [c], 2, n_rows)
            dc = col_of("Delta Margin")
            if dc: _apply_delta_coloring(ws, dc, 2, n_rows)

        elif sheet_name == "Dealer_Quarter_Summary":
            for col_name in [config.TARGET, "Delta Margin"]:
                c = col_of(col_name)
                if c: _format_pct_columns(ws, [c], 2, n_rows)
            for col_name in ["Predicted Invoice Price", "Predicted COGS"]:
                c = col_of(col_name)
                if c: _format_currency_columns(ws, [c], 2, n_rows)
            dc = col_of("Delta Margin")
            if dc: _apply_delta_coloring(ws, dc, 2, n_rows)

        elif sheet_name == "Model_Audit":
            # Shade section dividers in a mid-blue
            section_col = col_of("Section")
            prev_section = None
            shade = False
            for r in range(2, n_rows + 1):
                sec = ws.cell(r, section_col).value if section_col else None
                if sec != prev_section:
                    shade = not shade
                    prev_section = sec
                if shade:
                    for c in range(1, n_cols + 1):
                        ws.cell(r, c).fill = PatternFill("solid", fgColor="DCE6F1")

        elif sheet_name == "Q3_Predictions":
            c = col_of(config.TARGET)
            if c: _format_pct_columns(ws, [c], 2, n_rows)
            # Colour impact columns: positive = green, negative = red
            for rank in range(1, 6):
                ic = col_of(f"Impact_{rank}")
                if ic: _apply_delta_coloring(ws, ic, 2, n_rows)

    wb.save(config.OUTPUT_NEW_PATH)
    print(f"  Report saved → {config.OUTPUT_NEW_PATH}")
    print("Pipeline complete.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_production_pipeline()