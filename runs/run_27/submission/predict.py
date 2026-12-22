import argparse
import os
import pickle
import pandas as pd
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", type=str, required=True, help="Path to input test units txt file")
    parser.add_argument("--output", type=str, required=True, help="Path to output CSV prediction file")
    args = parser.parse_args()

    # Load artifacts
    artifact_path = os.path.join(os.path.dirname(__file__), "models.pkl")
    if not os.path.exists(artifact_path):
        # Fallback search in working dir or submission
        if os.path.exists("submission/models.pkl"):
            artifact_path = "submission/models.pkl"
        elif os.path.exists("models.pkl"):
            artifact_path = "models.pkl"

    with open(artifact_path, "rb") as f:
        artifacts = pickle.load(f)

    lgbm_model = artifacts['lgbm']
    ridge_model = artifacts['ridge']
    feature_cols = artifacts['feature_cols']
    sensor_cols = artifacts['sensor_cols']

    # Load input data
    cols = ['unit_id', 'cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + [f'sensor_{i}' for i in range(1, 22)]
    df = pd.read_csv(args.input, header=None, sep=r'\s+', names=cols)

    # Compute unit baselines from first up to 10 cycles (causality safe)
    baseline = df[df['cycle'] <= 10].groupby('unit_id')[sensor_cols].mean().reset_index()
    baseline.columns = ['unit_id'] + [f'{s}_base' for s in sensor_cols]
    df = df.merge(baseline, on='unit_id', how='left')

    for s in sensor_cols:
        df[f'{s}_diff'] = df[s] - df[f'{s}_base']
        df.drop(columns=[f'{s}_base'], errors='ignore')

    # Compute rolling features per unit
    feature_dfs = []
    for unit_id, group in df.groupby('unit_id'):
        g = group.sort_values('cycle').copy()
        for s in sensor_cols:
            g[f'{s}_roll_mean_10'] = g[s].rolling(10, min_periods=1).mean()
            g[f'{s}_roll_std_10'] = g[s].rolling(10, min_periods=1).std().fillna(0)
            g[f'{s}_roll_mean_30'] = g[s].rolling(30, min_periods=1).mean()
            g[f'{s}_roll_std_30'] = g[s].rolling(30, min_periods=1).std().fillna(0)
            g[f'{s}_roll_mean_50'] = g[s].rolling(50, min_periods=1).mean()
            g[f'{s}_ewma_10'] = g[s].ewm(span=10, adjust=False).mean()
            g[f'{s}_slope'] = g[f'{s}_roll_mean_10'] - g[f'{s}_roll_mean_30']
        feature_dfs.append(g)

    df_feat = pd.concat(feature_dfs, ignore_index=True)
    df_feat = df_feat.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Extract last recorded row for each unit_id
    last_rows = df_feat.groupby('unit_id', as_index=False).last()
    X_test = last_rows[feature_cols]

    # Predict with ensemble (0.3 * LGBM + 0.7 * Ridge)
    preds_lgbm = np.clip(lgbm_model.predict(X_test), 0, 125)
    preds_ridge = np.clip(ridge_model.predict(X_test), 0, 125)
    preds = 0.3 * preds_lgbm + 0.7 * preds_ridge
    preds = np.clip(preds, 0, 125)

    # Format output CSV
    output_df = pd.DataFrame({
        'unit_id': last_rows['unit_id'].astype(int),
        'predicted_rul': preds
    })
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"Successfully generated predictions for {len(output_df)} units at {args.output}")

if __name__ == "__main__":
    main()
