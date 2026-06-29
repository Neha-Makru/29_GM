"""
inference.py – Score new data using saved model artifacts
──────────────────────────────────────────────────────────
Usage:
    python inference.py --input new_data.xlsx --output scored_output.xlsx

It does NOT retrain – it loads the pre-built artifacts from artifacts/.
"""

import argparse
import os
import joblib
import pandas as pd
import numpy as np

import config


def load_artifacts():
    """Load the saved model and preprocessor. Raises if artifacts are missing."""
    for path, label in [
        (config.MODEL_PIPELINE_PATH, "model"),
        (config.PREPROCESSOR_PATH,   "preprocessor"),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Artifact not found: {path}\n"
                "Run model.py first to train and save the artifacts."
            )
    model  = joblib.load(config.MODEL_PIPELINE_PATH)
    scaler = joblib.load(config.PREPROCESSOR_PATH)
    return model, scaler


def score(input_path: str, output_path: str):
    model, scaler = load_artifacts()
    print(f"Artifacts loaded from {config.ARTIFACTS_DIR}/")

    df = pd.read_excel(input_path, sheet_name="Sheet1")
    print(f"Loaded {len(df):,} rows from {input_path}")

    # Validate features exist
    missing = [f for f in config.FEATURES if f not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns in input: {', '.join(missing)}")

    # Scale + predict
    X_sc = scaler.transform(df[config.FEATURES])
    df[config.TARGET] = model.predict(X_sc).round(4)

    # Optional business columns if Total List Value is present
    if "Total List Value" in df.columns:
        df["Predicted Invoice Price"] = (
            df["Total List Value"] * (1.0 - df[config.TARGET])
        ).round(2)
        df["Predicted COGS"] = (
            df["Predicted Invoice Price"] * (1.0 - df[config.TARGET])
        ).round(2)

    # Driver columns via gain importance (avoids SHAP/XGBoost version conflicts)
    gain_scores  = model.get_booster().get_score(importance_type="gain")
    feat_weights = np.array([gain_scores.get(f"f{i}", 0.0) for i in range(len(config.FEATURES))])
    X_raw        = df[config.FEATURES].values
    X_mean       = X_raw.mean(axis=0)
    impact_matrix = feat_weights * (X_raw - X_mean)
    for rank in range(1, 4):
        order = np.argsort(np.abs(impact_matrix), axis=1)
        df[f"Driver_{rank}"] = [
            config.FEATURES[order[i, -rank]] for i in range(len(df))
        ]
        df[f"Impact_{rank}"] = [
            round(impact_matrix[i, order[i, -rank]], 4)
            for i in range(len(df))
        ]

    df.to_excel(output_path, index=False)
    print(f"Scored output saved → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score new data with the saved GM model.")
    parser.add_argument("--input",  required=True, help="Path to new data .xlsx (Sheet1)")
    parser.add_argument("--output", default="scored_output.xlsx", help="Path for output .xlsx")
    args = parser.parse_args()
    score(args.input, args.output)