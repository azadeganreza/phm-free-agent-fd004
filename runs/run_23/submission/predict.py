import argparse
import os
import numpy as np
import pandas as pd
import joblib

def main():
    parser = argparse.ArgumentParser(description="Predict Remaining Useful Life (RUL)")
    parser.add_argument("--input", type=str, required=True, help="Path to input txt file")
    parser.add_argument("--output", type=str, required=True, help="Path to output csv file")
    args = parser.parse_args()

    # Load model artifacts
    artifact_path = os.path.join(os.path.dirname(__file__), "model_artifacts.pkl")
    model, feature_cols = joblib.load(artifact_path)

    # Load input data
    cols = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3'] + [f'sensor_{i}' for i in range(1, 22)]
    df = pd.read_csv(args.input, sep=r'\s+', header=None, names=cols)

    # Feature engineering for evaluation units (computed strictly up to each unit's last recorded cycle)
    features_list = []
    sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
    
    for uid, group in df.groupby('unit_id'):
        g = group.copy()
        base_vals = g.iloc[0][sensor_cols]
        
        for sc in sensor_cols:
            g[f'{sc}_base_diff'] = g[sc] - base_vals[sc]
            
        for w in [5, 15, 30, 50]:
            rolling = g[sensor_cols].rolling(window=w, min_periods=1)
            mean_df = rolling.mean().add_suffix(f'_roll_mean_{w}')
            std_df = rolling.std().fillna(0).add_suffix(f'_roll_std_{w}')
            g = pd.concat([g, mean_df, std_df], axis=1)
            
        for span in [5, 15, 30]:
            ema_df = g[sensor_cols].ewm(span=span, min_periods=1).mean().add_suffix(f'_ema_{span}')
            g = pd.concat([g, ema_df], axis=1)
        
        expanding = g[sensor_cols].expanding(min_periods=1)
        exp_mean = expanding.mean().add_suffix('_exp_mean')
        exp_std = expanding.std().fillna(0).add_suffix('_exp_std')
        g = pd.concat([g, exp_mean, exp_std], axis=1)
        
        g['abs_cycle'] = g['cycle']
        features_list.append(g)
        
    df_feat = pd.concat(features_list, axis=0).reset_index(drop=True)

    # Extract the last row for each unit_id
    last_df = df_feat.groupby('unit_id').last().reset_index()
    X_test = last_df[feature_cols]

    # Predict RUL and clip to [0, 125] capped RUL range
    preds = model.predict(X_test)
    preds = np.clip(preds, 0.0, 125.0)

    # Format output CSV: unit_id,predicted_rul
    output_df = pd.DataFrame({
        'unit_id': last_df['unit_id'].astype(int),
        'predicted_rul': preds
    })
    output_df = output_df.sort_values('unit_id')

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"Predictions saved successfully to {args.output}")

if __name__ == "__main__":
    main()
