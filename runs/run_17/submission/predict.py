import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib

def prepare_features(df):
    sensor_cols = list(range(5, 26))
    feature_dfs = []
    
    for unit_id, group in df.groupby(0):
        g = group.sort_values(1).copy()
        
        feats = g[[0, 1, 2, 3, 4]].copy()
        feats.columns = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3']
        
        sensor_data = g[sensor_cols]
        sensor_data.columns = [f's_{i}' for i in range(1, 22)]
        
        for col in sensor_data.columns:
            feats[col] = sensor_data[col].values
            
        exp_mean = sensor_data.expanding().mean()
        exp_std = sensor_data.expanding().std().fillna(0)
        exp_mean.columns = [f'{c}_exp_mean' for c in sensor_data.columns]
        exp_std.columns = [f'{c}_exp_std' for c in sensor_data.columns]
        
        feats = pd.concat([feats, exp_mean, exp_std], axis=1)
        
        for w in [5, 10, 20, 50]:
            roll_mean = sensor_data.rolling(w, min_periods=1).mean()
            roll_std = sensor_data.rolling(w, min_periods=1).std().fillna(0)
            roll_mean.columns = [f'{c}_roll_{w}_mean' for c in sensor_data.columns]
            roll_std.columns = [f'{c}_roll_{w}_std' for c in sensor_data.columns]
            feats = pd.concat([feats, roll_mean, roll_std], axis=1)
            
        init_vals = sensor_data.iloc[0].values
        for idx, col in enumerate(sensor_data.columns):
            feats[f'{col}_diff_init'] = sensor_data[col].values - init_vals[idx]
            
        feature_dfs.append(feats)
        
    return pd.concat(feature_dfs, ignore_index=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Path to input txt file')
    parser.add_argument('--output', required=True, help='Path to output csv file')
    args = parser.parse_args()

    # Load input data
    df = pd.read_csv(args.input, header=None, sep=r'\s+')
    
    # Extract features causally
    X_df = prepare_features(df)
    
    # Load model and feature columns
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model = joblib.load(os.path.join(script_dir, 'model.joblib'))
    feature_cols = joblib.load(os.path.join(script_dir, 'feature_cols.joblib'))
    
    # For each unique unit_id, get its last recorded cycle row
    last_rows = X_df.groupby('unit_id').last().reset_index()
    
    X_pred = last_rows[feature_cols]
    preds = model.predict(X_pred)
    preds = np.clip(preds, 0, 125)
    
    output_df = pd.DataFrame({
        'unit_id': last_rows['unit_id'].astype(int),
        'predicted_rul': preds
    })
    
    # Sort by unit_id ascending
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    output_df.to_csv(args.output, index=False)

if __name__ == '__main__':
    main()
