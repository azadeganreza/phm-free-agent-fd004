import argparse
import os
import sys
import joblib
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input txt file")
    parser.add_argument("--output", required=True, help="Path to output csv file")
    args = parser.parse_args()

    # Load model
    model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    model = joblib.load(model_path)

    # Load input test data
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found at {args.input}")
    
    df = pd.read_csv(args.input, sep=r'\s+', header=None)
    for c in df.columns:
        df[c] = df[c].astype(float)

    unit_col = 0
    cycle_col = 1
    sensor_cols = list(range(5, 26))

    # Compute expanding and rolling features per unit
    features = [cycle_col]
    for s in sensor_cols:
        df[f'exp_mean_{s}'] = df.groupby(unit_col)[s].transform(lambda x: x.expanding().mean())
        df[f'exp_std_{s}'] = df.groupby(unit_col)[s].transform(lambda x: x.expanding().std().fillna(0))
        df[f'roll_mean_{s}'] = df.groupby(unit_col)[s].transform(lambda x: x.rolling(5, min_periods=1).mean())
        features.extend([f'exp_mean_{s}', f'exp_std_{s}', f'roll_mean_{s}'])

    str_features = [str(f) for f in features]
    df_str = df.copy()
    df_str.columns = [str(c) for c in df_str.columns]

    X_test = df_str[str_features]

    # Predict RUL for all rows
    preds = model.predict(X_test)
    df['pred_rul'] = np.clip(preds, 0.0, 125.0)

    # Extract last recorded cycle for each unique unit
    last_rows = df.groupby(unit_col).last().reset_index()

    output_df = pd.DataFrame({
        "unit_id": last_rows[unit_col].astype(int),
        "predicted_rul": last_rows['pred_rul'].astype(float)
    }).sort_values("unit_id", ascending=True).reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"Predictions successfully written to {args.output}")

if __name__ == "__main__":
    main()

