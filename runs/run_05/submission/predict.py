#!/usr/bin/env python
import argparse
import os
import joblib
import numpy as np
import pandas as pd

def extract_features(group):
    group = group.sort_values('cycle').reset_index(drop=True)
    last = group.iloc[-1]
    first = group.iloc[0]
    uid = int(last['unit_id'])
    
    res = {
        'unit_id': uid,
        'cycle': last['cycle']
    }
    
    sensor_cols = ['op_1', 'op_2', 'op_3'] + [f's_{i}' for i in range(1, 22)]
    
    for col in sensor_cols:
        res[f'{col}_last'] = last[col]
        res[f'{col}_mean'] = group[col].mean()
        res[f'{col}_std'] = group[col].std() if len(group) > 1 else 0.0
        res[f'{col}_min'] = group[col].min()
        res[f'{col}_max'] = group[col].max()
        res[f'{col}_diff_first'] = last[col] - first[col]
        
        tail5 = group[col].tail(5)
        res[f'{col}_tail5_mean'] = tail5.mean()
        
        tail20 = group[col].tail(20)
        res[f'{col}_tail20_mean'] = tail20.mean()
        res[f'{col}_tail20_std'] = tail20.std() if len(tail20) > 1 else 0.0
        
        tail10 = group[col].tail(10)
        res[f'{col}_tail10_mean'] = tail10.mean()
        if len(tail10) > 1:
            x = np.arange(len(tail10))
            y = tail10.values
            slope = np.polyfit(x, y, 1)[0]
        else:
            slope = 0.0
        res[f'{col}_tail10_slope'] = slope
        
    return pd.Series(res)

def main():
    parser = argparse.ArgumentParser(description="Predict RUL for industrial turbine units")
    parser.add_argument("--input", required=True, help="Path to input text file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()

    # Load input data
    df = pd.read_csv(args.input, sep=r'\s+', header=None)
    cols = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3'] + [f's_{i}' for i in range(1, 22)]
    df.columns = cols
    df['unit_id'] = df['unit_id'].astype(int)

    # Extract features per unit
    records = []
    for uid, group in df.groupby('unit_id'):
        records.append(extract_features(group))
    
    test_df = pd.DataFrame(records)

    # Load model artifact
    model_path = os.path.join(os.path.dirname(__file__), 'lgb_model.pkl')
    artifact = joblib.load(model_path)
    model = artifact['model']
    feature_cols = artifact['feature_cols']

    # Ensure all feature columns exist
    for col in feature_cols:
        if col not in test_df.columns:
            test_df[col] = 0.0

    X_test = test_df[feature_cols]
    preds = model.predict(X_test)
    preds = np.clip(preds, 0.0, 125.0)

    output_df = pd.DataFrame({
        'unit_id': test_df['unit_id'].astype(int),
        'predicted_rul': preds
    })

    # Sort by unit_id ascending
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)

    # Save to output CSV
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    output_df.to_csv(args.output, index=False)
    print(f"Predictions successfully written to {args.output}")

if __name__ == '__main__':
    main()
