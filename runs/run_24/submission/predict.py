import argparse
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import os
import joblib

def load_data(filepath):
    cols = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3'] + [f's_{i}' for i in range(1, 22)]
    df = pd.read_csv(filepath, sep=r'\s+', header=None)
    df.columns = cols
    return df

def extract_features(df):
    sensor_cols = [f's_{i}' for i in range(1, 22)]
    constant_sensors = [col for col in sensor_cols if df[col].std() < 1e-5] if 'true_rul' in df.columns else [] # during train
    use_sensors = [col for col in sensor_cols if col not in ['s_16', 's_10', 's_15'] or col not in constant_sensors]
    
    # Actually use all non-constant sensors based on train stats (none were constant in dev_units)
    use_sensors = sensor_cols
    
    feature_dfs = [df[['unit_id', 'cycle', 'op_1', 'op_2', 'op_3']]]
    
    for col in use_sensors:
        rm_15 = df.groupby('unit_id')[col].transform(lambda x: x.rolling(15, min_periods=1).mean())
        rs_15 = df.groupby('unit_id')[col].transform(lambda x: x.rolling(15, min_periods=1).std()).fillna(0)
        rm_30 = df.groupby('unit_id')[col].transform(lambda x: x.rolling(30, min_periods=1).mean())
        
        feat_df = pd.DataFrame({
            f'{col}_rm15': rm_15,
            f'{col}_rs15': rs_15,
            f'{col}_rm30': rm_30,
            f'{col}_diff15': df[col] - rm_15
        })
        feature_dfs.append(feat_df)
        
    X_df = pd.concat(feature_dfs, axis=1)
    features = [c for c in X_df.columns if c not in ['unit_id', 'cycle']]
    return X_df, features

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Path to input test units txt file')
    parser.add_argument('--output', required=True, help='Path to output predictions csv')
    args = parser.parse_args()

    print(f"Loading input data from {args.input}...")
    df = load_data(args.input)
    
    # Extract features
    X_df, features = extract_features(df)
    
    # Load models
    model_dir = os.path.dirname(__file__)
    xgb_models = joblib.load(os.path.join(model_dir, 'xgb_models.pkl'))
    lgb_models = joblib.load(os.path.join(model_dir, 'lgb_models.pkl'))
    
    X_test = X_df[features]
    
    # Predict for each unit at its last recorded cycle
    # Find last row per unit_id
    last_indices = df.groupby('unit_id')['cycle'].idxmax().values
    X_test_last = X_test.loc[last_indices].reset_index(drop=True)
    unit_ids = df.loc[last_indices, 'unit_id'].values
    
    # Predict with XGB ensemble
    xgb_preds = np.zeros(len(X_test_last))
    for model in xgb_models:
        preds = model.predict(X_test_last)
        xgb_preds += np.clip(preds, 0, 125) / len(xgb_models)
        
    # Predict with LGB ensemble
    lgb_preds = np.zeros(len(X_test_last))
    for model in lgb_models:
        preds = model.predict(X_test_last)
        lgb_preds += np.clip(preds, 0, 125) / len(lgb_models)
        
    # Blend 50/50
    final_preds = 0.5 * xgb_preds + 0.5 * lgb_preds
    final_preds = np.clip(final_preds, 0, 125)
    
    out_df = pd.DataFrame({
        'unit_id': unit_ids,
        'predicted_rul': final_preds
    })
    
    out_df = out_df.sort_values('unit_id').reset_index(drop=True)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")

if __name__ == '__main__':
    main()
