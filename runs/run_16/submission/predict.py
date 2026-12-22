import argparse
import os
import numpy as np
import pandas as pd
import joblib

def parse_args():
    parser = argparse.ArgumentParser(description="RUL Predictor")
    parser.add_argument("--input", type=str, required=True, help="Path to input test units file")
    parser.add_argument("--output", type=str, required=True, help="Path to output predictions CSV")
    return parser.parse_args()

def extract_features(df):
    col_unit = 0
    col_cycle = 1
    sensor_cols = list(range(5, 26))
    
    dfs = []
    for uid, group in df.groupby(col_unit):
        g = group.copy()
        g = g.sort_values(col_cycle)
        g['cycle'] = g[col_cycle]
        
        for i in [2, 3, 4]:
            g[f'op_{i}'] = g[i]
            
        for s in sensor_cols:
            val = g[s]
            g[f's_{s}'] = val
            base = val.iloc[:5].mean()
            g[f's_{s}_diff_base'] = val - base
            g[f's_{s}_roll_mean_10'] = val.rolling(window=10, min_periods=1).mean()
            g[f's_{s}_roll_std_10'] = val.rolling(window=10, min_periods=1).std().fillna(0)
            g[f's_{s}_roll_mean_30'] = val.rolling(window=30, min_periods=1).mean()
            g[f's_{s}_roll_std_30'] = val.rolling(window=30, min_periods=1).std().fillna(0)
            
        dfs.append(g)
        
    res = pd.concat(dfs, ignore_index=True)
    return res

def main():
    args = parse_args()
    
    # Load input data
    df = pd.read_csv(args.input, sep=r'\s+', header=None)
    
    # Extract features
    feat_df = extract_features(df)
    
    # Select last recorded cycle for each unit_id
    last_indices = feat_df.groupby(0)[1].idxmax().values
    last_df = feat_df.loc[last_indices].copy()
    
    # Load model and features
    model_path = os.path.join(os.path.dirname(__file__), 'model.joblib')
    features_path = os.path.join(os.path.dirname(__file__), 'features.joblib')
    
    model = joblib.load(model_path)
    feature_cols = joblib.load(features_path)
    
    # Ensure all feature columns exist (fill missing with 0 if any)
    for col in feature_cols:
        if col not in last_df.columns:
            last_df[col] = 0.0
            
    X_test = last_df[feature_cols]
    preds = model.predict(X_test)
    preds_clipped = np.clip(preds, 0.0, 125.0)
    
    output_df = pd.DataFrame({
        'unit_id': last_df[0].astype(int),
        'predicted_rul': preds_clipped
    })
    
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)
    output_df.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")

if __name__ == '__main__':
    main()
