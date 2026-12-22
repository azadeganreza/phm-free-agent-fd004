import sys
import argparse
import pandas as pd
import numpy as np
import joblib
import os

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input test units txt file")
    parser.add_argument("--output", required=True, help="Path to output predictions csv file")
    args = parser.parse_args()

    # Load artifacts
    artifact_path = os.path.join(os.path.dirname(__file__), "model_artifacts.pkl")
    artifacts = joblib.load(artifact_path)
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    features = artifacts["features"]

    # Load input data
    cols = ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
    df = pd.read_csv(args.input, header=None, sep=r"\s+", names=cols)

    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    feature_dfs = [df[["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]]]

    grouped = df.groupby("unit_id")
    for w in [10, 25, 50]:
        rolled = grouped[sensor_cols].rolling(window=w, min_periods=1).mean().reset_index(level=0, drop=True)
        rolled.columns = [f"{s}_roll_mean_{w}" for s in sensor_cols]
        feature_dfs.append(rolled)

    for s in sensor_cols:
        df[f"{s}_ewma_10"] = grouped[s].ewm(span=10, min_periods=1).mean().reset_index(level=0, drop=True)
        df[f"{s}_diff_10"] = grouped[s].diff(10).fillna(0).values
        feature_dfs.append(df[[f"{s}_ewma_10", f"{s}_diff_10"]])

    X_df = pd.concat(feature_dfs, axis=1)
    X_df = X_df.loc[:, ~X_df.columns.duplicated()]

    # Extract features for all rows
    X_input = X_df[features].fillna(0).replace([np.inf, -np.inf], 0)
    X_scaled = scaler.transform(X_input)

    preds = model.predict(X_scaled)
    preds = np.clip(preds, 0, 125)

    X_df["pred_rul"] = preds

    # Get last recorded cycle for each unit_id
    last_cycles = X_df.groupby("unit_id")["cycle"].transform("max")
    last_row_mask = X_df["cycle"] == last_cycles
    result_df = X_df[last_row_mask][["unit_id", "pred_rul"]].copy()
    result_df = result_df.sort_values("unit_id").reset_index(drop=True)
    result_df.columns = ["unit_id", "predicted_rul"]

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    result_df.to_csv(args.output, index=False)
    print(f"Predictions successfully written to {args.output}")

if __name__ == "__main__":
    main()
