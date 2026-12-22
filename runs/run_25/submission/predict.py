import argparse
import pandas as pd
import numpy as np
import joblib
import os

def generate_features(df):
    sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
    feature_dfs = []
    for unit_id, group in df.groupby('unit_id'):
        g = group.copy()
        g['cycle_norm'] = g['cycle'] / g['cycle'].max()
        
        for s in sensor_cols:
            g[f'{s}_roll_mean_5'] = g[s].rolling(5, min_periods=1).mean()
            g[f'{s}_roll_std_5'] = g[s].rolling(5, min_periods=1).std().fillna(0)
            g[f'{s}_roll_mean_20'] = g[s].rolling(20, min_periods=1).mean()
            g[f'{s}_roll_std_20'] = g[s].rolling(20, min_periods=1).std().fillna(0)
            g[f'{s}_roll_mean_50'] = g[s].rolling(50, min_periods=1).mean()
            g[f'{s}_ewma_10'] = g[s].ewm(span=10, min_periods=1).mean()
            g[f'{s}_diff_1'] = g[s].diff(1).fillna(0)
            g[f'{s}_diff_5'] = g[s].diff(5).fillna(0)
            
        feature_dfs.append(g)
    return pd.concat(feature_dfs).sort_values(['unit_id', 'cycle']).reset_index(drop=True)

def main():
    parser = argparse.ArgumentParser(description="Predict RUL for turbine units.")
    parser.add_argument('--input', type=str, required=True, help='Path to input space-separated txt file')
    parser.add_argument('--output', type=str, required=True, help='Path to output csv file')
    args = parser.parse_args()

    cols = ['unit_id', 'cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + [f'sensor_{i}' for i in range(1, 22)]
    df = pd.read_csv(args.input, sep=r'\s+', header=None, names=cols)

    # Generate features
    df_feat = generate_features(df)

    # Load artifact
    artifact_path = os.path.join(os.path.dirname(__file__), 'lgbm_model.pkl')
    artifact = joblib.load(artifact_path)
    model = artifact['model']
    feature_cols = artifact['feature_cols']

    # Extract the last recorded cycle for each unit
    last_rows = df_feat.groupby('unit_id').tail(1).copy()
    X_test = last_rows[feature_cols]

    preds = model.predict(X_test)
    preds = np.clip(preds, 0, 125)

    output_df = pd.DataFrame({
        'unit_id': last_rows['unit_id'].values,
        'predicted_rul': preds
    }).sort_values('unit_id').reset_index(drop=True)

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"Predictions successfully saved to {args.output}")

if __name__ == '__main__':
    main()
