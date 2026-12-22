import argparse
import os
import numpy as np
import pandas as pd
import lightgbm as lgb

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", type=str, required=True, help="Path to input test units txt file")
    parser.add_argument("--output", type=str, required=True, help="Path to output predictions CSV file")
    args = parser.parse_args()

    cols = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3'] + [f's_{i}' for i in range(1, 22)]
    df = pd.read_csv(args.input, sep=r'\s+', header=None, names=cols)

    sensor_cols = [f's_{i}' for i in range(1, 22)]
    op_cols = ['op_1', 'op_2', 'op_3']
    
    for col in sensor_cols + op_cols:
        df[f'{col}_roll_mean_5'] = df.groupby('unit_id')[col].transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f'{col}_roll_std_5'] = df.groupby('unit_id')[col].transform(lambda x: x.rolling(5, min_periods=1).std()).fillna(0)
        df[f'{col}_roll_mean_15'] = df.groupby('unit_id')[col].transform(lambda x: x.rolling(15, min_periods=1).mean())

    last_df = df.groupby('unit_id').tail(1).copy()
    feature_cols = [c for c in last_df.columns if c not in ['unit_id', 'cycle']]
    X_test = last_df[feature_cols]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'model_lgb.txt')
    model = lgb.Booster(model_file=model_path)

    preds = model.predict(X_test)
    preds = np.clip(preds, 0, 125)

    out_df = pd.DataFrame({
        'unit_id': last_df['unit_id'].astype(int).values,
        'predicted_rul': preds
    }).sort_values('unit_id').reset_index(drop=True)

    out_df.to_csv(args.output, index=False)

if __name__ == '__main__':
    main()
