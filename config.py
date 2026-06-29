import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR              = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR         = os.path.join(BASE_DIR, "artifacts")
TRAINING_DATA_PATH    = os.path.join(BASE_DIR, "ml_training_data_final.xlsx")
MODEL_PIPELINE_PATH   = os.path.join(ARTIFACTS_DIR, "xgb_model.pkl")
PREPROCESSOR_PATH     = os.path.join(ARTIFACTS_DIR, "preprocessor.pkl")
OUTPUT_NEW_PATH       = os.path.join(BASE_DIR, "gm_predictions_output.xlsx")

os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ── Data Schema ───────────────────────────────────────────────────────────────
TARGET   = "Predicted Gross Margin PCT"

FEATURES = [
    "Discount Rate %",
    "List Price Adherence",
    "High-Value Product Mix %",
    "Cost of Goods Sold",
    "Seasonality Index"
]

# ── XGBoost Hyperparameters ───────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     300,
    "max_depth":        4,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "random_state":     42,
    "n_jobs":           -1,
}
