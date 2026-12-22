import argparse
import os
import sys
import numpy as np
import pandas as pd
import joblib

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", type=str, required=True, help="Path to input test units file")
    parser.add_argument("--output", type=str, required=True, help="Path to output predictions CSV")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    # Load test input data
    test_df = pd.read_csv(args.input, header=None, sep=r"\s+")
    
    # Ensure column names are strings matching training features
    test_df.columns = [str(c) for c in test_df.columns]
    
    # Compute rolling features per unit
    sensor_cols = [str(c) for c in range(2, 26)]
    for col in sensor_cols:
        test_df[f'{col}_roll5'] = test_df.groupby('0')[col].transform(lambda x: x.rolling(5, min_periods=1).mean())
        test_df[f'{col}_std5'] = test_df.groupby('0')[col].transform(lambda x: x.rolling(5, min_periods=1).std()).fillna(0)

    # Get last recorded cycle for each unique unit_id ('0')
    last_cycles = test_df.groupby('0').last().reset_index()

    feature_cols = [c for c in test_df.columns if c not in ['0', '1', 'max_cycle', 'y_true']]
    X_test = last_cycles[feature_cols]

    # Load model from submission directory
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    
    model = joblib.load(model_path)
    preds = model.predict(X_test)
    preds = np.clip(preds, 0.0, 125.0)

    # Format output CSV
    out_df = pd.DataFrame({
        "unit_id": last_cycles['0'].astype(int),
        "predicted_rul": preds
    })
    out_df = out_df.sort_values("unit_id").reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out_df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
