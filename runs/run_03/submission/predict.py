import argparse
import os
import numpy as np
import pandas as pd
import joblib

def extract_features(df):
    col_names = ['unit_id', 'cycle', 'op1', 'op2', 'op3'] + [f'sensor_{i}' for i in range(1, 22)]
    df = df.copy()
    df.columns = col_names
    
    sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
    feature_dfs = []
    
    for unit_id, group in df.groupby('unit_id'):
        g = group.copy().sort_values('cycle')
        
        feats = pd.DataFrame()
        feats['unit_id'] = g['unit_id']
        feats['cycle'] = g['cycle']
        
        for op in ['op1', 'op2', 'op3']:
            feats[op] = g[op]
            
        for s in sensor_cols:
            feats[s] = g[s]
            first_val = g[s].iloc[0]
            feats[f'{s}_diff_first'] = g[s] - first_val
            
            vals = g[s]
            feats[f'{s}_roll_mean_5'] = vals.rolling(5, min_periods=1).mean()
            feats[f'{s}_roll_std_5'] = vals.rolling(5, min_periods=1).std().fillna(0)
            feats[f'{s}_roll_mean_15'] = vals.rolling(15, min_periods=1).mean()
            feats[f'{s}_roll_std_15'] = vals.rolling(15, min_periods=1).std().fillna(0)
            feats[f'{s}_ewma_10'] = vals.ewm(span=10, min_periods=1).mean()
            
        feature_dfs.append(feats)
        
    all_feats = pd.concat(feature_dfs, ignore_index=True)
    return all_feats

def main():
    parser = argparse.ArgumentParser(description="Predict RUL for test units")
    parser.add_argument("--input", required=True, help="Path to input test data txt file")
    parser.add_argument("--output", required=True, help="Path to output predictions CSV file")
    args = parser.parse_args()
    
    # Load model artifacts
    artifacts_path = os.path.join(os.path.dirname(__file__), 'model_artifacts.pkl')
    if not os.path.exists(artifacts_path):
        # Fallback if run from workspace root
        artifacts_path = 'submission/model_artifacts.pkl'
        
    artifacts = joblib.load(artifacts_path)
    model = artifacts['model']
    feature_cols = artifacts['feature_cols']
    
    # Read test input
    test_df = pd.read_csv(args.input, sep=r'\s+', header=None)
    
    # Extract features
    features_df = extract_features(test_df)
    
    # Keep only the last recorded cycle for each unit_id
    last_cycles = features_df.groupby('unit_id').tail(1).copy()
    
    X_test = last_cycles[feature_cols]
    
    # Predict RUL
    preds = model.predict(X_test)
    preds_clipped = np.clip(preds, 0.0, 125.0)
    
    out_df = pd.DataFrame({
        'unit_id': last_cycles['unit_id'].values,
        'predicted_rul': preds_clipped
    })
    
    out_df = out_df.sort_values('unit_id').reset_index(drop=True)
    
    # Ensure output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        
    out_df.to_csv(args.output, index=False)

if __name__ == '__main__':
    main()
