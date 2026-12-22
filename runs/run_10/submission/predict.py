import argparse
import os
import numpy as np
import pandas as pd
import joblib

def load_data(filepath):
    df = pd.read_csv(filepath, sep=r"\s+", header=None)
    col_names = ['unit_id', 'cycle', 'op1', 'op2', 'op3'] + [f'sensor_{i}' for i in range(1, 22)]
    df.columns = col_names
    return df

def extract_features(df):
    feature_dfs = []
    sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
    
    for unit_id, group in df.groupby('unit_id'):
        g = group.copy()
        max_cycle = g['cycle'].max()
        g['cycle_norm'] = g['cycle'] / max_cycle
        
        feat_dict = {}
        feat_dict['unit_id'] = g['unit_id']
        feat_dict['cycle'] = g['cycle']
        feat_dict['op1'] = g['op1']
        feat_dict['op2'] = g['op2']
        feat_dict['op3'] = g['op3']
        feat_dict['cycle_norm'] = g['cycle_norm']
        
        for s in sensor_cols:
            feat_dict[s] = g[s]
            feat_dict[f'{s}_roll_mean_10'] = g[s].rolling(10, min_periods=1).mean()
            feat_dict[f'{s}_roll_std_10'] = g[s].rolling(10, min_periods=1).std().fillna(0)
            feat_dict[f'{s}_roll_mean_30'] = g[s].rolling(30, min_periods=1).mean()
            feat_dict[f'{s}_roll_std_30'] = g[s].rolling(30, min_periods=1).std().fillna(0)
            feat_dict[f'{s}_diff_1'] = g[s].diff(1).fillna(0)
            feat_dict[f'{s}_diff_5'] = g[s].diff(5).fillna(0)
            
        gf = pd.DataFrame(feat_dict)
        feature_dfs.append(gf)
        
    res = pd.concat(feature_dfs, ignore_index=True)
    return res

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Path to input txt file')
    parser.add_argument('--output', required=True, help='Path to output csv file')
    args = parser.parse_args()
    
    # Load model artifacts
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'lgb_models.pkl')
    
    artifacts = joblib.load(model_path)
    models = artifacts['models']
    feature_cols = artifacts['feature_cols']
    
    # Load input data
    df = load_data(args.input)
    
    # Extract features
    features_df = extract_features(df)
    
    # Get last recorded cycle for each unit
    last_cycles = features_df.groupby('unit_id').last().reset_index()
    X_test = last_cycles[feature_cols]
    
    # Predict using ensemble of fold models
    preds = np.zeros(len(X_test))
    for model in models:
        preds += model.predict(X_test) / len(models)
        
    # Clip predictions to [0, 125] capped RUL range
    preds = np.clip(preds, 0.0, 125.0)
    
    # Format output
    output_df = pd.DataFrame({
        'unit_id': last_cycles['unit_id'].astype(int),
        'predicted_rul': preds
    })
    
    # Sort by unit_id ascending
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)
    
    # Save to output CSV
    output_df.to_csv(args.output, index=False)

if __name__ == '__main__':
    main()
