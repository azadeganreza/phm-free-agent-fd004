import argparse
import os
import joblib
import pandas as pd
import numpy as np

def extract_features_for_inference(df):
    sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
    feature_dfs = []
    for uid, group in df.groupby('unit_id'):
        g = group.sort_values('cycle').copy()
        feat_dict = {}
        for sc in sensor_cols:
            s = g[sc]
            feat_dict[f'{sc}_last'] = s
            feat_dict[f'{sc}_mean'] = s.expanding().mean()
            feat_dict[f'{sc}_std'] = s.expanding().std().fillna(0)
            feat_dict[f'{sc}_roll10_mean'] = s.rolling(10, min_periods=1).mean()
            feat_dict[f'{sc}_roll10_std'] = s.rolling(10, min_periods=1).std().fillna(0)
            feat_dict[f'{sc}_roll30_mean'] = s.rolling(30, min_periods=1).mean()
            feat_dict[f'{sc}_roll30_std'] = s.rolling(30, min_periods=1).std().fillna(0)
        fd = pd.DataFrame(feat_dict, index=g.index)
        fd['unit_id'] = g['unit_id']
        fd['cycle'] = g['cycle']
        feature_dfs.append(fd)
    return pd.concat(feature_dfs, axis=0).reset_index(drop=True)

def main():
    parser = argparse.ArgumentParser(description="Predict Remaining Useful Life (RUL)")
    parser.add_argument("--input", required=True, help="Path to input txt file")
    parser.add_argument("--output", required=True, help="Path to output csv file")
    args = parser.parse_args()

    # Load artifacts
    model_path = os.path.join(os.path.dirname(__file__), "model_artifacts.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifacts not found at {model_path}")

    model, feature_cols = joblib.load(model_path)

    # Read input data
    # Format: space-separated text, 26 columns, no header
    df = pd.read_csv(args.input, sep=r"\s+", header=None)
    cols = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3'] + [f'sensor_{i}' for i in range(1, 22)]
    df.columns = cols

    # Extract features
    feat_df = extract_features_for_inference(df)

    # Keep only the last recorded cycle for each unit
    last_cycles = feat_df.sort_values(['unit_id', 'cycle']).groupby('unit_id').last().reset_index()

    X_test = last_cycles[feature_cols].fillna(0)
    preds = model.predict(X_test)

    # Clip predictions to valid [0, 125] RUL range
    preds_clipped = np.clip(preds, 0.0, 125.0)

    # Format output
    output_df = pd.DataFrame({
        'unit_id': last_cycles['unit_id'].astype(int),
        'predicted_rul': preds_clipped
    })

    # Sort by unit_id ascending
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)

    # Save to CSV
    output_df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
