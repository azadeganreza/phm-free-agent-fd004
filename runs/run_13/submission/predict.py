import argparse
import os
import sys
import numpy as np
import pandas as pd
import joblib

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input test units text file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    # Load test data
    df = pd.read_csv(args.input, sep=r"\s+", header=None)

    # Required feature columns corresponding to [2, 3, 4] + list(range(5, 26))
    feature_cols = [2, 3, 4] + list(range(5, 26))

    # For each unit_id, get the last recorded cycle row
    last_rows = df.groupby(0).last().reset_index()

    X_test = last_rows[feature_cols]

    # Load model
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    
    model = joblib.load(model_path)

    # Predict RUL and clip to [0, 125]
    preds = model.predict(X_test)
    preds = np.clip(preds, 0.0, 125.0)

    # Format output dataframe
    output_df = pd.DataFrame({
        "unit_id": last_rows[0].astype(int),
        "predicted_rul": preds
    })

    # Ensure sorted by unit_id ascending
    output_df = output_df.sort_values("unit_id", ascending=True).reset_index(drop=True)

    # Save output CSV
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    output_df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
