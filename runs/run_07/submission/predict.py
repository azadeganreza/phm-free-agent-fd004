import argparse
import pandas as pd
import numpy as np
import joblib
import os

def main():
    parser = argparse.ArgumentParser(description="Predict RUL for turbine units")
    parser.add_argument("--input", required=True, help="Path to input test units txt")
    parser.add_argument("--output", required=True, help="Path to output predictions csv")
    args = parser.parse_args()

    # Load test data
    df = pd.read_csv(args.input, header=None, sep=r"\s+")
    col_names = ['unit_id', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
    df.columns = col_names

    sensor_cols = [f's{i}' for i in range(1, 22)]

    # Compute features per unit (using the exact same feature engineering pipeline)
    features = []
    for unit_id, group in df.groupby('unit_id'):
        g = group.copy().reset_index(drop=True)
        feat_dict = {}
        for s in sensor_cols:
            s_series = g[s]
            feat_dict[f'{s}_roll_mean_5'] = s_series.rolling(5, min_periods=1).mean()
            feat_dict[f'{s}_roll_std_5'] = s_series.rolling(5, min_periods=1).std().fillna(0)
            feat_dict[f'{s}_roll_mean_15'] = s_series.rolling(15, min_periods=1).mean()
            feat_dict[f'{s}_roll_std_15'] = s_series.rolling(15, min_periods=1).std().fillna(0)
            feat_dict[f'{s}_roll_mean_50'] = s_series.rolling(50, min_periods=1).mean()
            feat_dict[f'{s}_roll_std_50'] = s_series.rolling(50, min_periods=1).std().fillna(0)
            feat_dict[f'{s}_diff_init'] = s_series - s_series.iloc[0]
        feat_df = pd.DataFrame(feat_dict)
        g_feat = pd.concat([g, feat_df], axis=1)
        features.append(g_feat)

    df_feat = pd.concat(features, axis=0, ignore_index=True)

    # Extract the last observed cycle for each test unit
    last_cycles = df_feat.groupby('unit_id').tail(1).copy()

    # Load model and feature columns
    model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    cols_path = os.path.join(os.path.dirname(__file__), "feature_cols.joblib")

    model = joblib.load(model_path)
    feature_cols = joblib.load(cols_path)

    X_test = last_cycles[feature_cols]
    preds = model.predict(X_test)
    preds = np.clip(preds, 0.0, 125.0)

    # Create output dataframe
    output_df = pd.DataFrame({
        'unit_id': last_cycles['unit_id'].values,
        'predicted_rul': preds
    })
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)

    # Save to CSV
    output_df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
