import os
import argparse
import joblib
import pandas as pd
import numpy as np

def feature_engineering(df):
    sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
    df = df.copy()
    feature_list = ['cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + sensor_cols
    df = df.sort_values(['unit_id', 'cycle']).reset_index(drop=True)
    grouped = df.groupby('unit_id')
    
    for s in sensor_cols:
        df[f'{s}_roll_mean_5'] = grouped[s].transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f'{s}_roll_std_5'] = grouped[s].transform(lambda x: x.rolling(5, min_periods=1).std()).fillna(0)
        df[f'{s}_roll_mean_15'] = grouped[s].transform(lambda x: x.rolling(15, min_periods=1).mean())
        df[f'{s}_roll_std_15'] = grouped[s].transform(lambda x: x.rolling(15, min_periods=1).std()).fillna(0)
        df[f'{s}_roll_min_15'] = grouped[s].transform(lambda x: x.rolling(15, min_periods=1).min())
        df[f'{s}_roll_max_15'] = grouped[s].transform(lambda x: x.rolling(15, min_periods=1).max())
        df[f'{s}_cum_mean'] = grouped[s].transform(lambda x: x.expanding().mean())
        df[f'{s}_diff'] = grouped[s].transform(lambda x: x.diff().fillna(0))
        
        feature_list.extend([
            f'{s}_roll_mean_5', f'{s}_roll_std_5', 
            f'{s}_roll_mean_15', f'{s}_roll_std_15', 
            f'{s}_roll_min_15', f'{s}_roll_max_15',
            f'{s}_cum_mean', f'{s}_diff'
        ])
        
    return df, feature_list

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input test units txt")
    parser.add_argument("--output", required=True, help="Path to output prediction csv")
    args = parser.parse_args()
    
    cols = ['unit_id', 'cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + [f'sensor_{i}' for i in range(1, 22)]
    
    print(f"Loading test input from {args.input}...")
    test_df = pd.read_csv(args.input, sep=r'\s+', header=None)
    test_df.columns = cols
    
    test_df, feature_list = feature_engineering(test_df)
    
    # Extract last recorded cycle for each test unit
    last_cycles = test_df.groupby('unit_id').tail(1).copy()
    X_test = last_cycles[feature_list]
    
    print("Loading saved model and scaler...")
    artifact_path = os.path.join(os.path.dirname(__file__), 'model.joblib')
    data_art = joblib.load(artifact_path)
    mlp = data_art['model']
    scaler = data_art['scaler']
    
    # Use .to_numpy() to avoid feature names mismatch warning/error in sklearn
    X_test_scaled = scaler.transform(X_test.to_numpy())
    preds = mlp.predict(X_test_scaled)
    preds_clipped = np.clip(preds, 0, 125)
    
    output_df = pd.DataFrame({
        'unit_id': last_cycles['unit_id'].astype(int),
        'predicted_rul': preds_clipped
    })
    
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"Saved predictions successfully to {args.output}")

if __name__ == '__main__':
    main()
